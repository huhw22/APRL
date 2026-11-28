#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "gpu_fields.h"
#include "longitudinal_shape.h"
#include "runtime_util.h"
#include "source_coupling.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
using namespace aprl;

// Two independent ranks each exercise the single-grid source update, including
// a particle crossing a wall corner and clipped Yee nodes at the outer faces.
void checkLocalElectricSource(bool wide) {
  if (setenv("APRL_USE_GPU","1",1)!=0) throw std::runtime_error("Cannot select GPU");
  const EBGridGeometry g(wide?37:13,wide?34:15,wide?27:11,1.,1.,1.,1./SI::c,EBMaxwellSolver::CowanZ);
  for (bool device:{false,true}) {
    EBFieldGrid field(g),reference(g);
    gpu::MagneticCPMLTerm terms[6]={};
    gpu::MagneticCPMLMemory magnetic;
    gpu::ElectricCPMLResponse response;
    const std::size_t sides[]={2,2};
    if (device) {
      const gpu::MagneticHostBox patch={{0,0,0},{5,5,5}};
      const auto token=gpu::prepareCowanVacuumCurl(field,EBElectricHaloView(),terms,&magnetic,&patch,true);
      std::vector<double> corrections;
      if (!response.prepare(field,token,terms,corrections,sides) || !response.onDevice(field) ||
          !gpu::installCowanVacuumCurl(field,token)) throw std::runtime_error("Missing resident electric pair");
    }
    const int low[]={-1,0,-1},high[]={wide?34:3,wide?31:4,wide?24:5};
    gpu::CurrentCellBounds cells; cells.include(low,high);
    YeeComponent* current[]={&field.jx(),&field.jy(),&field.jz()};
    YeeComponent* expected[]={&reference.ex(),&reference.ey(),&reference.ez()};
    for (int a=0;a<3;++a) {
      auto& j=*current[a];
      for (std::size_t z=0;z<j.nz();++z) for (std::size_t y=0;y<j.ny();++y)
        for (std::size_t x=0;x<j.nx();++x) {
          const bool beam=x<=std::size_t(high[0]+1+(a!=0)) && y<=std::size_t(high[1]+(a!=1))
                          && z<=std::size_t(high[2]+1+(a!=2));
          const bool wall=a==2 && x>=2 && x<=g.nx-2 && y>=2 && y<=g.ny-2 &&
                          (x==2 || x==g.nx-2 || y==2 || y==g.ny-2);
          j(x,y,z)=(beam ? .25*(1+x+y+z) : 0.)+(wall ? -.1875*(2+x+z) : 0.);
        }
    }
    for (double scale:{-.375,.375,-.375}) {
      if (scale>0.) (*current[2])(2,2,1)+=.25;
      std::size_t visited=0;
      if (gpu::applyLocalCurrent(field,cells,true,2,2,scale,visited)!=device ||
          !visited || (wide && visited<=65536) || visited>=field.ex().size()+field.ey().size()+field.ez().size())
        throw std::runtime_error("Local source visited unexpected field layout");
      for (int a=0;a<3;++a) {
        auto& e=*expected[a]; const auto& j=*current[a];
        for (std::size_t z=0;z<e.nz();++z) for (std::size_t y=0;y<e.ny();++y)
          for (std::size_t x=0;x<e.nx();++x)
            if ((a==0 || (x>0 && x<g.nx)) && (a==1 || (y>0 && y<g.ny)) &&
                (a==2 || (z>0 && z<g.nz)) && j(x,y,z)!=0.) e(x,y,z)+=scale*j(x,y,z);
      }
    }
    const YeeComponent* got[]={&field.ex(),&field.ey(),&field.ez()};
    for (int a=0;a<3;++a) for (int z=0;z<5;++z) for (int y=0;y<5;++y) for (int x=0;x<5;++x)
      if ((*got[a])(x,y,z)!=(*expected[a])(x,y,z))
        throw std::runtime_error("Host particle patch missing local electric source");
    gpu::materializeCowanMagnetic(field);
    gpu::clearLocalCurrent(field,cells,true,2,2);
    for (int a=0;a<3;++a)
      if (std::memcmp(got[a]->data(),expected[a]->data(),got[a]->size()*sizeof(double)) ||
          std::any_of(current[a]->data(),current[a]->data()+current[a]->size(),[](double v){return v!=0.;}))
        throw std::runtime_error("Local current clear or overlapping electric source differs from full grid");
  }
}

struct Result {
  std::vector<long double> values;
  int wideRejections=0;
  unsigned long long deviceTrials=0;
};

// Bracket a contiguous device-only span with normal queued particles. The
// native oracle uses the same measured endpoints, including tied plane cuts.
void checkOrbitBatch(EBFieldGrid& actual,EBFieldGrid& reference,const FieldVector<Double>& origin,
                     const std::vector<RelativisticParticleSI>& particles) {
  const auto& g=actual.geometry();
  gpu::TrialOrbits orbits;
  std::vector<gpu::TrialSeed> seeds(particles.size());
  std::vector<gpu::GatherChord> chords(seeds.size());
  std::vector<gpu::GatherFields> fields(seeds.size());
  std::vector<FieldVector<Double>> ends(seeds.size());
  for (std::size_t n=0;n<seeds.size();++n) {
    const auto& p=particles[n];
    seeds[n].mass=p.mass;
    seeds[n].charge=p.charge;
    chords[n].slot=n;
    for (unsigned d=0;d<3;++d) {
      seeds[n].x[d]=p.position[d]; seeds[n].u[d]=p.properVelocity[d];
      chords[n].start[d]=chords[n].middle[d]=(p.position[d]-origin[d])/g.dx;
    }
  }
  const gpu::GatherBox box={{3,3,3},{15,15,15}};
  const YeeComponent old[]={actual.ex(),actual.ey(),actual.ez()};
  if (!orbits.begin(seeds) ||
      !gpu::gatherBinomialXZ(actual,old,box,chords.data(),fields.data(),seeds.size(),&orbits))
    throw std::runtime_error("Could not prepare orbit batch comparison");
  orbits.advance(0.,g.dt,1,SI::c,seeds.size(),{},[&](std::size_t first,std::size_t n,const gpu::TrialState* tile) {
    for (std::size_t j=0;j<n;++j) for (unsigned d=0;d<3;++d) ends[first+j][d]=tile[j].x[d];
  });
  longitudinal_shape::Current device(actual,MPI_COMM_WORLD,longitudinal_shape::Shape::LinearBinomial3,3,true,true);
  longitudinal_shape::Current cpu(reference,MPI_COMM_WORLD,longitudinal_shape::Shape::LinearBinomial3,3,true);
  for (std::size_t i=0;i<particles.size();++i)
    cpu.deposit(origin,particles[i].position,ends[i],particles[i].charge);
  const int low[]={5,5,5},high[]={12,12,12};
  device.deposit(origin,particles.front().position,ends.front(),particles.front().charge);
  if (!device.depositResidentBatch(orbits.resident(),origin,low,high,1,seeds.size()-2))
    throw std::runtime_error("Device-only interior span was not applied");
  device.deposit(origin,particles.back().position,ends.back(),particles.back().charge);
  cpu.complete(); device.complete();
  for (unsigned a=0;a<3;++a) {
    const auto& ref=cpu.component(a);
    if (std::memcmp(ref.data(),device.component(a).data(),ref.size()*sizeof(double)))
      throw std::runtime_error("Ordered device-only span disagrees with native face current");
  }
}

// Compare the current from the actual device orbit with the native CPU integral
// of those same endpoints. Mixed batches must preserve the order of additions.
void checkResidentCurrent(const std::string& directory, int rank) {
  if (setenv("APRL_USE_GPU","1",1)!=0) throw std::runtime_error("Cannot select GPU backend");
  const double h=std::ldexp(1.,-20), dt=.375*h/SI::c;
  EBGridGeometry geometry(18,18,18,h,h,h,dt);
  EBFieldGrid actual(geometry), reference(geometry);
  FieldVector<Double> origin(0.);
  origin[2]=rank*geometry.nz*h;
  std::vector<RelativisticParticleSI> seeds(1025);
  for (std::size_t i=0;i<seeds.size();++i) {
    auto& p=seeds[i];
    p.id=10000*rank+i+1;
    p.mass=SI::electronMass;
    const double sign=i%2 ? -1. : 1.;
    p.charge=(i%3 ? -1. : 1.)*SI::elementaryCharge;
    for (unsigned d=0;d<3;++d) {
      const double offset=(i%5 ? 0. : d/64.);
      // Two compact clouds make the combined patch select the sparse path.
      const double plane=(i%4<2 ? 6. : 12.);
      p.position[d]=origin[d]+(plane-sign*(.0625+offset))*h;
      p.properVelocity[d]=.8*sign;
    }
  }
  ConservativeSourceCoupling coupling(MPI_COMM_WORLD,directory,false,false,true,true,false,true);
  longitudinal_shape::Current cpu(reference,MPI_COMM_WORLD,longitudinal_shape::Shape::LinearBinomial3,3,true);
  for (unsigned a=0;a<3;++a) {
    auto& field=cpu.component(a);
    for (std::size_t n=0;n<field.size();++n) field.data()[n]=n%3 ? 17.25 : -0.;
  }
  actual.jx()=reference.jx(); actual.jy()=reference.jy(); actual.jz()=reference.jz();
  BoostFrameTransform frame;
  frame.setFromGamma(1.,SI::c,0.);
  SIFieldSourceSet sources;
  coupling.begin(actual,origin,seeds);
  coupling.beginTrial();
  coupling.exchangeCandidate();
  coupling.prepareDeviceStarts(seeds,sources,frame,0.,dt,1);
  coupling.prepareInitialGather(seeds,dt);
  coupling.prepareTrialOrbits();
  std::size_t hits=0, tied=0, distinct=0;
  for (std::size_t i=0;i<seeds.size();++i) {
    const auto& before=seeds[i];
    auto after=before;
    coupling.push(after,sources,frame,0.,dt,1,nullptr,nullptr,nullptr);
    // Several clipped or changed endpoints are interleaved with device orbits.
    const bool changed=i%127==0;
    if (changed) after.position[0]=std::nextafter(after.position[0],before.position[0]);
    const bool queued=coupling.depositDeviceTrial(i,before,after);
    if (queued==changed) throw std::runtime_error("Wrong resident orbit selection");
    if (queued) ++hits;
    else coupling.longitudinalCurrent()->deposit(origin,before.position,after.position,before.charge);
    cpu.deposit(origin,before.position,after.position,before.charge);
    double start[3],delta[3],cuts[64];
    const auto count=longitudinal_shape::orbitCuts(geometry,origin,before.position,after.position,start,delta,cuts);
    if (count==5) {
      if (cuts[1]==cuts[2] || cuts[2]==cuts[3]) ++tied;
      else ++distinct;
    }
  }
  const auto readsBefore=gpu::resourceUsage().downloads;
  coupling.completeCurrent();
  const auto patchReads=gpu::resourceUsage().downloads-readsBefore;
  cpu.complete();
  if (!hits || !tied || !distinct || !coupling.longitudinalCurrent()->residentSegments())
    throw std::runtime_error("Missing device current or diagonal crossing coverage");
  const char* budget=std::getenv("APRL_GPU_MEMORY_LIMIT_MIB");
  if (budget && std::string(budget)=="4" && patchReads<=1)
    throw std::runtime_error("Four MiB test did not split the mixed deposit");
  for (unsigned a=0;a<3;++a) {
    const auto& expected=cpu.component(a);
    const auto& observed=coupling.longitudinalCurrent()->component(a);
    if (std::memcmp(expected.data(),observed.data(),expected.size()*sizeof(double)))
      throw std::runtime_error("Mixed resident/host deposits changed an ordered face current");
  }
  if (!rank) std::cout<<"Ordered trial current, rank 0: resident orbits="<<hits
                      <<" coincident crossings="<<tied<<" distinct crossings="<<distinct
                      <<" current patch readbacks="<<patchReads<<'\n';
  // The 4 MiB fixture already occupies sort buffers with the split batch above.
  // Its production fallback is exercised separately under the same budget.
  if (!budget || std::string(budget)!="4") checkOrbitBatch(actual,reference,origin,seeds);
}

// Compare clipped currents but full-orbit convergence and replay. One
// particle in the middle of the input order reaches the artificial side.
std::vector<long double> certifiedTrial(bool device,bool side,bool fallback,
                        const std::string& directory,int rank,bool endpointsOnly=false,bool changeCurrent=false) {
  if (setenv("APRL_USE_GPU",device?"1":"0",1)!=0) throw std::runtime_error("Cannot select GPU backend");
  const double h=std::ldexp(1.,-20),dt=.375*h/SI::c;
  EBGridGeometry g(18,18,18,h,h,h,dt);
  EBFieldGrid field(g);
  FieldVector<Double> origin(0.);
  origin[2]=rank*g.nz*h;
  FieldVector<Double> lower(origin),upper(origin);
  for (unsigned d=0;d<3;++d) { lower[d]+=3*h;upper[d]+=15*h; }
  if (side) upper[0]=12*h;
  for (std::size_t i=0;i<field.ex().size();++i) field.ex().data()[i]=1.e7*(1.+(i%13)/32.);
  for (std::size_t i=0;i<field.by().size();++i) field.by().data()[i]=.006*(1.+(i%7)/16.);
  std::vector<RelativisticParticleSI> particles(257);
  constexpr std::size_t crossing=143;
  for (std::size_t i=0;i<particles.size();++i) {
    auto& p=particles[i];
    p.id=rank*particles.size()+i+1; p.weight=1.;p.mass=SI::electronMass;
    p.charge=i%3 ? -SI::elementaryCharge : SI::elementaryCharge;
    for (int d=0;d<3;++d) {
      p.position[d]=origin[d]+(7.+((d+1)*i%23)/16.)*h;
      p.properVelocity[d]=.7-.15*d;
    }
    if (side && i==crossing) p.position[0]=(12.-1./32.)*h;
  }
  SIFieldSourceSet sources; BoostFrameTransform frame;frame.setFromGamma(1.,SI::c,0.);
  ConservativeSourceCoupling coupling(MPI_COMM_WORLD,directory,false,false,true,true,false,true);
  const unsigned steps=endpointsOnly?1u:3u;
  coupling.begin(field,origin,particles);
  std::vector<long double> result;
  for (unsigned turn=0;turn<2;++turn) {
    field.clearCurrent();
    coupling.beginTrial();coupling.exchangeCandidate();
    if (!turn) {
      coupling.prepareDeviceStarts(particles,sources,frame,0.,dt,steps);
      coupling.prepareInitialGather(particles,dt);
    }
    std::size_t returned=0;
    const auto clip=[&](std::size_t row,const RelativisticParticleSI& end) {
      const auto& p=particles[row];
      if (!side || row!=crossing || !(p.position[0]<upper[0] && end.position[0]>upper[0]))
        throw std::runtime_error("Unexpected sparse physical boundary candidate");
      const double t=(upper[0]-p.position[0])/(end.position[0]-p.position[0]);
      FieldVector<Double> clipped(p.position);
      for (int d=0;d<3;++d) clipped[d]+=t*(end.position[d]-p.position[d]);
      coupling.longitudinalCurrent()->deposit(origin,p.position,clipped,p.charge);
      ++returned;
    };
    const bool fast=device && !(turn && fallback);
    if (fast) {
      if (!coupling.tryInteriorTrial(lower,upper,clip)) throw std::runtime_error("Rank-local certification failed");
    } else {
      coupling.prepareTrialOrbits();
      for (std::size_t i=0;i<particles.size();++i) {
        auto p=particles[i];coupling.push(p,sources,frame,0.,dt,steps,nullptr,nullptr,nullptr);
        if (p.position[0]>upper[0]) clip(i,p);
        else coupling.longitudinalCurrent()->deposit(origin,particles[i].position,p.position,p.charge);
      }
    }
    if (returned!=std::size_t(side)) throw std::runtime_error("Sparse boundary row was lost");
    coupling.completeCurrent();
    for (unsigned d=0;d<3;++d) {
      const auto& j=coupling.longitudinalCurrent()->component(d);
      result.insert(result.end(),j.data(),j.data()+j.size());
    }
    field.ex()(8,8,8)+=3.e5;
    coupling.exchangeCandidate();
    auto residual=coupling.localResidual();
    result.insert(result.end(),residual.begin(),residual.end());
  }
  const auto beforeReplay=gpu::resourceUsage().downloadBytes;
  coupling.setReplay(true,endpointsOnly);
  if (device && endpointsOnly && !fallback &&
      gpu::resourceUsage().downloadBytes-beforeReplay!=particles.size()*sizeof(gpu::TrialState))
    throw std::runtime_error("Unobserved replay read more than the committed endpoints");
  field.clearCurrent();
  if (changeCurrent) field.jz()(8,8,8)=-0.;
  auto committed=particles;
  const bool applied=coupling.tryCommitInterior(committed,sources,frame,0.,dt,steps);
  if (applied!=(device && endpointsOnly && !side && !fallback && !changeCurrent))
    throw std::runtime_error("Unexpected reuse of converged grid current");
  for (std::size_t i=0;i<committed.size();++i) {
    auto& p=committed[i];
    BorisWork work;
    if (!applied) {
      coupling.push(p,sources,frame,0.,dt,steps,nullptr,endpointsOnly?nullptr:&work,nullptr);
      if (endpointsOnly && !side) coupling.longitudinalCurrent()->deposit(origin,particles[i].position,p.position,p.charge);
    }
    for (int d=0;d<3;++d) {result.push_back(p.position[d]);result.push_back(p.properVelocity[d]);}
    result.push_back(work.gridWork);result.push_back(work.totalDeltaK);
  }
  if (endpointsOnly && !side) {
    coupling.completeCurrent();
    for (unsigned d=0;d<3;++d) {
      const auto& current=coupling.longitudinalCurrent()->component(d);
      result.insert(result.end(),current.data(),current.data()+current.size());
    }
  }
  return result;
}

Result run(bool device,bool compact,bool replaceFirst,unsigned sourceType,unsigned steps,const std::string& directory,int rank) {
  if (setenv("APRL_USE_GPU",device?"1":"0",1)!=0) throw std::runtime_error("Cannot select backend");
  const double h=2e-6, dt=.375*h/SI::c;
  EBGridGeometry g(18,17,16,h,h,h,dt);
  EBFieldGrid f(g);
  FieldVector<Double> origin;
  origin[2]=rank*g.nz*h;
  YeeComponent* fields[6]={&f.ex(),&f.ey(),&f.ez(),&f.bx(),&f.by(),&f.bz()};
  for (int a=0;a<6;++a) {
    auto& field=*fields[a];
    for (std::size_t k=0;k<field.nz();++k) for (std::size_t j=0;j<field.ny();++j)
      for (std::size_t i=0;i<field.nx();++i) {
        const double phase=.37*i-.22*j+.31*(rank*g.nz+k)+.17*a;
        field(i,j,k)=(a<3?1e8:1e8/SI::c)*std::sin(phase);
      }
  }
  std::vector<RelativisticParticleSI> seed(193);
  for (std::size_t n=0;n<seed.size();++n) {
    auto& p=seed[n];
    p.id=1000*rank+n+1;
    p.sourceId=p.id; p.weight=1.; p.mass=SI::electronMass; p.charge=-SI::elementaryCharge;
    p.frozen=(n==1);
    for (int d=0;d<3;++d) {
      p.position[d]=origin[d]+h*(5.+(n*(d+1)%37)/8.);
      p.properVelocity[d]=.16*(d+1)-.11*(n%3);
    }
  }
  // These two samples use a remote collar and a true exterior face.
  seed[3].position[2]=origin[2]+(rank==0?15.75:.25)*h;
  seed[5].position[0]=.125*h;
  seed[4].properVelocity[2]=5.;
  seed[6].position[2]=origin[2]+4.75*h; seed[6].properVelocity[2]=.7;
  seed[7].position[2]=origin[2]+6.75*h; seed[7].properVelocity[2]=.7;
  ConservativeSourceCoupling c(MPI_COMM_WORLD,directory,false,false,true,compact,false,true);
  BoostFrameTransform frame; frame.setFromGamma(sourceType ? 2. : 1.,SI::c,0.);
  SIFieldSourceSet sources;
  if (sourceType) {
    SIMagneticElement magnet;
    magnet.type=sourceType==1 ? SIMagnetType::UniformDipole : SIMagnetType::Quadrupole;
    magnet.quadrupoleGradient=1.e4;
    magnet.center[2]=frame.labZFromBoxZT(origin[2]+5*h,0.);
    magnet.length=frame.gamma()*2*h; magnet.peakMagneticField=.08; magnet.polarizationAngle=.31;
    sources.addPrescribedLabMagnet(magnet);
  }
  c.begin(f,origin,seed);
  c.beginTrial(); c.exchangeCandidate();
  c.prepareDeviceStarts(seed,sources,frame,0.,dt,steps);
  const auto before=gpu::launchCount();
  c.prepareInitialGather(seed,dt);
  if ((gpu::launchCount()>before)!=device) throw std::runtime_error("Initial gather dispatch mismatch");
  if (replaceFirst) {
    for (std::size_t n=0;n<f.ex().size();++n) f.ex().data()[n]+=.7e8;
    c.exchangeCandidate();
  }
  auto released=seed;
  // Exercise a nonmatching half step, a held release, a changed initial
  // momentum, and an incoming release ID with no prefetched slot.
  released[1].frozen=false; released[1].position[2]+=.17*h;
  released[2].properVelocity[0]+=.19;
  auto incoming=released[3]; incoming.id+=8000;
  released.push_back(incoming);
  Result result;
  const auto save=[&](const RelativisticParticleSI& p) {
    for (unsigned d=0;d<3;++d) {
      result.values.push_back(p.position[d]); result.values.push_back(p.properVelocity[d]);
    }
  };
  for (unsigned trial=0;trial<2;++trial) {
    if (trial) {c.beginTrial(); c.exchangeCandidate();}
    c.prepareTrialOrbits();
    for (std::size_t n=0;n<released.size();++n) {
      auto p=released[n];
      const double duration=n==4 ? 5*dt : (n<=1 || n+1==released.size() ? .5*dt : dt);
      if (compact && n==4 && trial) continue;
      try {
        c.push(p,sources,frame,0.,duration,steps,nullptr,nullptr,nullptr);
        if (compact && n==4) throw std::runtime_error("Compact mode accepted the wide chord");
      } catch (const std::out_of_range&) {
        if (!compact || n!=4) throw;
        ++result.wideRejections;
        continue;
      }
      save(p);
    }
    // Compact rejection intentionally aborts this trial before residual
    // evaluation, matching production's error propagation on a failed push.
    result.deviceTrials=c.deviceTrialPushes();
    if (compact) return result;
    const auto residual=c.localResidual();
    result.values.insert(result.values.end(),residual.begin(),residual.end());
  }
  c.setReplay(true);
  for (std::size_t n=0;n<released.size();++n) {
    auto p=released[n]; BorisWork work;
    const double duration=n==4 ? 5*dt : (n<=1 || n+1==released.size() ? .5*dt : dt);
    c.push(p,sources,frame,0.,duration,steps,nullptr,&work,nullptr);
    save(p);
    result.values.push_back(work.gridWork); result.values.push_back(work.prescribedWork);
    result.values.push_back(work.totalDeltaK); result.values.push_back(work.roundoffResidual);
  }
  return result;
}
}

int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);
  int rank,size; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
  try {
    if (size!=2 || argc!=2) throw std::runtime_error("Expected two ranks and a scratch directory");
    aprl::createDirectories(argv[1],MPI_COMM_WORLD);
    aprl::gpu::configureForRank(rank);
    checkResidentCurrent(argv[1],rank);
    const auto budget=std::getenv("APRL_GPU_MEMORY_LIMIT_MIB");
    if (!budget || std::string(budget)!="4") {
      checkLocalElectricSource(false);
      checkLocalElectricSource(true);
      for (bool side:{false,true}) {
        const auto reference=certifiedTrial(false,side,false,argv[1],rank);
        for (bool fallback:{false,true})
          if (reference!=certifiedTrial(true,side,fallback,argv[1],rank))
            throw std::runtime_error("Certified interior trajectory, clipped current, residual or replay differs");
      }
      if (certifiedTrial(false,true,false,argv[1],rank,true)!=certifiedTrial(true,true,false,argv[1],rank,true))
        throw std::runtime_error("Endpoint-only committed particle states differ from CPU");
      for (bool changed:{false,true})
        if (certifiedTrial(false,false,false,argv[1],rank,true,changed)!=
            certifiedTrial(true,false,false,argv[1],rank,true,changed))
          throw std::runtime_error("Reusing converged current changed the committed orbit or current");
      if (!rank) std::cout<<"Certified dense and sparse-side current, residual and replay agree with CPU\n";
    }
    long long tested=0,exact=0,rejected=0,deviceTrials=0;
    for (unsigned mode=0;mode<6;++mode) {
      const bool compact=(mode==2),replaceFirst=(mode==1);
      const unsigned sourceType=mode<3 ? 0 : (mode==5 ? 2 : 1);
      const unsigned steps=mode==3 ? 1 : 3;
      auto cpu=run(false,compact,replaceFirst,sourceType,steps,argv[1],rank);
      auto device=run(true,compact,replaceFirst,sourceType,steps,argv[1],rank);
      if (cpu.deviceTrials!=0 || (device.deviceTrials>0)!=(mode!=5))
        throw std::runtime_error("Unexpected conservative GPU orbit dispatch");
      deviceTrials+=device.deviceTrials;
      if (cpu.wideRejections!=int(compact) || device.wideRejections!=int(compact) ||
          cpu.values.size()!=device.values.size()) throw std::runtime_error("CPU/GPU path counts differ");
      rejected+=device.wideRejections;
      for (std::size_t i=0;i<cpu.values.size();++i) {
        const long double a=cpu.values[i],b=device.values[i];
        if (a==b) ++exact;
        if (!(std::abs(a-b)<=2e-12L*std::max(std::abs(a),std::abs(b))))
          throw std::runtime_error("Predictor, residual or replay differs on rank "+std::to_string(rank));
        ++tested;
      }
    }
    const long long local[4]={exact,tested,rejected,deviceTrials}; long long total[4]={};
    MPI_Reduce(local,total,4,MPI_LONG_LONG_INT,MPI_SUM,0,MPI_COMM_WORLD);
    if (!rank) std::cout<<"Two-rank predictor/replay exact values="<<total[0]<<"/"<<total[1]
                        <<" compact wide chord rejections="<<total[2]<<" GPU trial pushes="<<total[3]<<'\n';
  } catch (const std::exception& error) {
    std::cerr<<"Rank "<<rank<<": "<<error.what()<<'\n';
    MPI_Abort(MPI_COMM_WORLD,1);
    return 1;
  }
  MPI_Finalize();
}
