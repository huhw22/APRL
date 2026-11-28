#include "gpu_runtime.h"
#include "runtime_util.h"
#include "source_coupling.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace aprl;

struct Result {
  std::vector<long double> values;
  int wideRejections=0;
  unsigned long long deviceTrials=0;
};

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
