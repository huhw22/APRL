#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "conservative_particle_step.h"
#include "binomial_xz_segment.h"
#include "eb_field.h"

#include <algorithm>
#include <new>
#include <vector>

namespace aprl { namespace gpu {
namespace {

struct GatherGrid {
  int nx, ny; // full native geometry for the deposition-adjoint stencil
  int first[3];
  std::size_t width, height, volume;
  const double* fields;

  APRL_SHAPE_HOST_DEVICE std::size_t index(int axis, int i, int j, int k) const {
    return axis*volume +
        ((static_cast<std::size_t>(k-first[2])*height+(j-first[1]))*width+(i-first[0]));
  }
};

struct ElectricSample {
  const GatherGrid& grid;
  double* field;
  APRL_SHAPE_HOST_DEVICE void operator()(unsigned axis, int i, int j, int k, double weight) const {
    field[axis] += .5*weight*grid.fields[grid.index(axis,i,j,k)];
  }
};

struct ChordFrame { double origin[3], spacing[3]; };

__device__ GatherChord chordFromOrbit(const ResidentOrbits& orbits,std::size_t row,
                                      const ChordFrame& frame) {
  GatherChord chord;
  chord.slot=orbits.chords[row].slot;
  const auto& first=orbits.seeds[chord.slot];
  const auto& last=orbits.states[(row+1)*orbits.steps-1];
  for (unsigned d=0;d<3;++d) {
    chord.start[d]=(first.x[d]-frame.origin[d])/frame.spacing[d];
    chord.delta[d]=(last.x[d]-first.x[d])/frame.spacing[d];
    chord.middle[d]=((first.x[d]+last.x[d])*.5-frame.origin[d])/frame.spacing[d];
  }
  return chord;
}

template<bool Resident>
__global__ void gatherParticles(GatherGrid grid, const GatherChord* chords,
                                GatherFields* output, std::size_t count,
                                ResidentOrbits orbits,ChordFrame frame) {
  for (std::size_t n=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       n<count; n+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const GatherChord q=Resident ? chordFromOrbit(orbits,n,frame) : chords[n];
    double cuts[5]={0.,1.};
    int used=2;
    for (int d=0;d<3;++d) {
      const double start=q.start[d], finish=start+q.delta[d];
      const int plane=static_cast<int>(floor(fmin(start,finish)))+1;
      if (plane < fmax(start,finish)) {
        const double cut=(plane-start)/q.delta[d];
        int p=used++;
        while (p>0 && cut<cuts[p-1]) { cuts[p]=cuts[p-1]; --p; }
        cuts[p]=cut;
      }
    }
    GatherFields value={};
    ElectricSample sample={grid,value.electric};
    for (int p=1;p<used;++p)
      if (cuts[p]>cuts[p-1])
        longitudinal_shape::binomialXZSegment(grid,q.start,q.delta,cuts[p-1],cuts[p],sample);

    for (int a=0;a<3;++a) {
      int cell[3];
      double fraction[3];
      for (int d=0;d<3;++d) {
        const double pos=q.middle[d]-(d==a ? 0. : .5);
        cell[d]=static_cast<int>(floor(pos));
        fraction[d]=pos-cell[d];
      }
      double wx[4],wz[4];
      transverse_source_shape::nodeWeights(fraction[0],wx);
      transverse_source_shape::nodeWeights(fraction[2],wz);
      const double wy[2]={1.-fraction[1],fraction[1]};
      for (int k=0;k<4;++k) for (int j=0;j<2;++j) {
        double row=0.;
        for (int i=0;i<4;++i)
          row+=wx[i]*grid.fields[grid.index(3+a,cell[0]-1+i,cell[1]+j,cell[2]-1+k)];
        value.magnetic[a]+=wz[k]*wy[j]*row;
      }
    }
    output[n]=value;
  }
}

__global__ void advanceOrbits(const GatherChord* chords,const GatherFields* fields,
                              const TrialSeed* seeds,std::size_t seedCount,TrialState* output,
                              std::size_t count,unsigned steps,double time,double h,double lightSpeed,
                              conservative_orbit::TrialDipole dipole) {
  for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;
       i+=std::size_t(gridDim.x)*blockDim.x) {
    const auto slot=chords[i].slot;
    if (slot>=seedCount || seeds[slot].mass==0.) continue;
    const TrialSeed& seed=seeds[slot];
    double x[3],u[3],e[3],b[3];
    for (int d=0;d<3;++d) {
      x[d]=seed.x[d]; u[d]=seed.u[d];
      e[d]=fields[i].electric[d]+seed.externalE[d];
      b[d]=fields[i].magnetic[d]+seed.externalB[d];
    }
    for (unsigned n=0;n<steps;++n) {
      auto& out=output[i*steps+n];
      const double before[3]={u[0],u[1],u[2]};
      const double g0=conservative_orbit::gamma(before);
      if (dipole.active) {
        const bool inside=dipole.inField(x[2],u[2],g0,h,lightSpeed,time+(n+.5)*h);
        for (int d=0;d<3;++d) {
          e[d]=fields[i].electric[d]+(inside ? dipole.e[d] : 0.);
          b[d]=fields[i].magnetic[d]+(inside ? dipole.b[d] : 0.);
        }
      }
      if (conservative_orbit::momentum(u,e,b,seed.charge,seed.mass,h,g0,lightSpeed)<0) {
        // Defer an exceptional trajectory to its real CPU push, where the
        // normal error semantics apply. Some speculative seeds may be unused.
        output[i*steps].x[0]=NAN;
        break;
      }
      const double factor=h*lightSpeed/(g0+conservative_orbit::gamma(u));
      for (int d=0;d<3;++d) {
        x[d]+=factor*(before[d]+u[d]);
        out.x[d]=x[d]; out.u[d]=u[d];
      }
    }
  }
}

template<class T>
bool reserveOptional(Buffer<T>& buffer,std::size_t size) {
  try { buffer.resize(size); }
  catch (const std::bad_alloc&) { return false; }
  catch (const std::length_error&) { return false; }
  return true;
}

struct Workspace {
  Buffer<GatherChord> chords;
  Buffer<GatherFields> results;
  Buffer<double> deviceFields;
  std::vector<double> hostFields;
};
}

struct TrialOrbits::Storage {
  Workspace gather;
  Buffer<TrialSeed> seeds;
  Buffer<TrialState> output;
  std::vector<TrialState> hostTile;
  std::size_t seedCount=0, gathered=0;
  ResidentOrbits resident{};
};

TrialOrbits::TrialOrbits():storage_(new Storage) {}
TrialOrbits::~TrialOrbits()=default;
ResidentOrbits TrialOrbits::resident() const { return storage_->resident; }

bool TrialOrbits::canSeed(std::size_t count) const {
  const std::size_t held=storage_->seeds.capacity();
  return count && (count<=held || count-held<=availableDeviceBytes()/sizeof(TrialSeed));
}

bool TrialOrbits::begin(const std::vector<TrialSeed>& seeds) {
  auto& s=*storage_;
  s.resident={};
  s.seedCount=s.gathered=0;
  if (seeds.empty() || !reserveOptional(s.seeds,seeds.size())) return false;
  s.seeds.upload(seeds.data(),seeds.size());
  s.seedCount=seeds.size();
  return true;
}

bool TrialOrbits::advance(double time,double dt,unsigned steps,double lightSpeed,std::size_t count,
                          const conservative_orbit::TrialDipole& dipole,
                          const std::function<void(std::size_t,std::size_t,const TrialState*)>& consume) {
  auto& s=*storage_;
  s.resident={};
  if (!steps || !count || count!=s.gathered || !s.seedCount) return false;
  // The host needs the native substep endpoints for boundary decisions and
  // its extended-precision ledger. Transfer them in bounded tiles even on a
  // larger GPU or with an unusually large number of particles/substeps.
  constexpr std::size_t tileStates=(16*1024*1024)/sizeof(TrialState);
  if (count>std::numeric_limits<std::size_t>::max()/steps) return false;
  const std::size_t total=count*steps;
  std::size_t capacity=std::min(total,std::max<std::size_t>(tileStates,steps));
  if (capacity>s.output.capacity()) {
    const auto freeStates=availableDeviceBytes()/sizeof(TrialState);
    capacity=s.output.capacity()+std::min(capacity-s.output.capacity(),freeStates);
  }
  const std::size_t tile=capacity/steps;
  if (!tile) return false;
  if (!reserveOptional(s.output,tile*steps)) return false;
  s.hostTile.resize(tile*steps);
  for (std::size_t first=0;first<count;first+=tile) {
    const std::size_t n=std::min(tile,count-first);
    const unsigned blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(n-1)/128));
    advanceOrbits<<<blocks,128>>>(s.gather.chords.data()+first,s.gather.results.data()+first,
        s.seeds.data(),s.seedCount,s.output.data(),n,steps,time,dt/steps,lightSpeed,dipole);
    checkLaunch("conservative trial particle orbits");
    s.output.download(s.hostTile.data(),n*steps);
    consume(first,n,s.hostTile.data());
  }
  // A tiled output reuses the same allocation and cannot back later deposits.
  if (tile>=count) s.resident={s.seeds.data(),s.output.data(),s.gather.chords.data(),count,steps};
  return true;
}

bool gatherBinomialXZ(const EBFieldGrid& fields, const YeeComponent* oldElectric,
                      const GatherBox& box,const GatherChord* chords,
                      GatherFields* result,std::size_t count,TrialOrbits* cache,const double* residentOrigin) {
  const ResidentOrbits orbits=cache ? cache->storage_->resident : ResidentOrbits{};
  if (cache) { cache->storage_->gathered=0; cache->storage_->resident={}; }
  if (!count || (residentOrigin ? orbits.count!=count : !chords)) return false;
  GatherGrid grid={};
  grid.nx=static_cast<int>(fields.geometry().nx);
  grid.ny=static_cast<int>(fields.geometry().ny);
  std::copy(box.first,box.first+3,grid.first);
  grid.width=box.last[0]-box.first[0]+1;
  grid.height=box.last[1]-box.first[1]+1;
  // The box is a subset of each allocated Yee component. Avoid packing a
  // large empty volume for widely separated particles. Compare by division
  // to keep the memory guard valid even for very large particle counts.
  grid.volume=grid.width*grid.height*(box.last[2]-box.first[2]+1);
  if (grid.volume/count>64 || grid.volume>std::numeric_limits<std::size_t>::max()/6)
    return false;

  static thread_local Workspace standalone;
  Workspace& storage=cache ? cache->storage_->gather : standalone;
  std::size_t extra=0;
  const auto room=[&](std::size_t requested,std::size_t capacity,std::size_t element) {
    if (requested<=capacity) return true;
    const auto growth=requested-capacity;
    if (growth>(std::numeric_limits<std::size_t>::max()-extra)/element) return false;
    extra+=growth*element;
    return true;
  };
  if (!room(6*grid.volume,storage.deviceFields.capacity(),sizeof(double)) ||
      !room(count,storage.chords.capacity(),sizeof(GatherChord)) ||
      !room(count,storage.results.capacity(),sizeof(GatherFields)) ||
      (extra && extra>availableDeviceBytes())) return false;
  if (!reserveOptional(storage.deviceFields,6*grid.volume) ||
      !reserveOptional(storage.chords,count) || !reserveOptional(storage.results,count)) return false;
  const YeeComponent* native[6]={&fields.ex(),&fields.ey(),&fields.ez(),
                                 &fields.bx(),&fields.by(),&fields.bz()};
  storage.hostFields.resize(6*grid.volume);
  for (int a=0;a<6;++a) {
    const auto& f=*native[a];
    for (int k=box.first[2];k<=box.last[2];++k)
      for (int j=box.first[1];j<=box.last[1];++j) {
        const auto offset=(static_cast<std::size_t>(k)*f.ny()+j)*f.nx()+box.first[0];
        double* row=storage.hostFields.data()+grid.index(a,box.first[0],j,k);
        if (a<3) {
          const double* e=f.data()+offset;
          const double* old=oldElectric[a].data()+offset;
          for (std::size_t i=0;i<grid.width;++i) row[i]=e[i]+old[i];
        } else {
          std::copy_n(f.data()+offset,grid.width,row);
        }
      }
  }
  storage.deviceFields.upload(storage.hostFields.data(),storage.hostFields.size());
  grid.fields=storage.deviceFields.data();
  const unsigned int threads=128;
  const unsigned int blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
  ChordFrame frame={};
  if (residentOrigin) {
    std::copy_n(residentOrigin,3,frame.origin);
    const auto& g=fields.geometry();
    frame.spacing[0]=g.dx; frame.spacing[1]=g.dy; frame.spacing[2]=g.dz;
    gatherParticles<true><<<blocks,threads>>>(grid,nullptr,storage.results.data(),count,orbits,frame);
  } else {
    storage.chords.upload(chords,count);
    gatherParticles<false><<<blocks,threads>>>(grid,storage.chords.data(),storage.results.data(),count,orbits,frame);
  }
  checkLaunch("binomial particle residual gather");
  storage.results.download(result,count);
  if (cache) cache->storage_->gathered=count;
  return true;
}
}}
