#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "gpu_fields.h"
#include "residual_extended.h"
#include "conservative_particle_step.h"
#include "binomial_xz_segment.h"
#include "eb_field.h"
#include "forward_planar_orbit.h"

#include <algorithm>
#include <new>
#include <vector>

namespace aprl { namespace gpu {
namespace {

struct GatherGrid {
  int nx, ny; // full native geometry for the deposition-adjoint stencil
  int first[3];
  std::size_t width, height, volume;
  const double* fields; // packed E sum when a native device pair is unavailable
  struct ElectricLattice { const double *candidate,*old; std::size_t width,height; } electric[3];
  struct MagneticLattice {
    const double* values;
    std::size_t width,height;
    int first[3];
    __device__ const double* row(int x,int y,int z) const {
      return values+((std::size_t(z-first[2])*height+(y-first[1]))*width+(x-first[0]));
    }
  } magnetic[3],previousMagnetic[3];

  APRL_SHAPE_HOST_DEVICE std::size_t index(int axis, int i, int j, int k) const {
    return axis*volume +
        ((static_cast<std::size_t>(k-first[2])*height+(j-first[1]))*width+(i-first[0]));
  }
};

struct ElectricSample {
  const GatherGrid& grid;
  double* field;
  APRL_SHAPE_HOST_DEVICE void operator()(unsigned axis, int i, int j, int k, double weight) const {
    const auto& e=grid.electric[axis];
    if (e.candidate) {
      const auto at=(std::size_t(k)*e.height+j)*e.width+i;
      field[axis]+=.5*weight*(e.candidate[at]+e.old[at]);
    } else field[axis]+=.5*weight*grid.fields[grid.index(axis,i,j,k)];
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
        const auto* values=grid.magnetic[a].row(cell[0]-1,cell[1]+j,cell[2]-1+k);
        const auto& previous=grid.previousMagnetic[a];
        if (previous.values) {
          const auto* old=previous.row(cell[0]-1,cell[1]+j,cell[2]-1+k);
          for (int i=0;i<4;++i) row+=wx[i]*(.5*(old[i]+values[i]));
        } else {
          for (int i=0;i<4;++i) row+=wx[i]*values[i];
        }
        value.magnetic[a]+=wz[k]*wy[j]*row;
      }
    }
    output[n]=value;
  }
}

__global__ void advanceOrbits(const GatherChord* chords,const GatherFields* fields,
                              const TrialSeed* seeds,std::size_t seedCount,TrialState* output,
                              std::size_t count,unsigned steps,double time,double h,double lightSpeed,
                              conservative_orbit::TrialDipole dipole,
                              prescribed_orbit::BoostedPlanarUndulator planar) {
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
      if (planar.enabled()) {
        double extE[3],extB[3];
        planar.samplePredictedMidpoint(x,before,g0,time+(n+.5)*h,h,lightSpeed,extE,extB);
        for (int d=0;d<3;++d) {
          e[d]=fields[i].electric[d]+extE[d];
          b[d]=fields[i].magnetic[d]+extB[d];
        }
      } else if (dipole.active) {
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

__global__ void packOrbitEndpoints(ResidentOrbits orbits,TrialState* packed) {
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;row<orbits.count;
       row+=std::size_t(gridDim.x)*blockDim.x)
    packed[row]=orbits.states[(row+1)*orbits.steps-1];
}

__device__ double deltaGamma(const double* start,const double* end) {
  double squareDifference=0.;
  for (unsigned d=0;d<3;++d)
    squareDifference+=(end[d]-start[d])*(end[d]+start[d]);
  return squareDifference/
      (conservative_orbit::gamma(start)+conservative_orbit::gamma(end));
}

__device__ bool finiteVector(const double* v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

__device__ bool workMatchedForwardPlanar(const TrialSeed& seed,const GatherFields& field,
    const prescribed_orbit::BoostedPlanarUndulator& planar,double time,double dt,double c,
    TrialState& state,double& externalChange) {
  const auto& e=field.electric;
  const auto& b=field.magnetic;
  const double restEnergy=seed.mass*c*c;
  if (!(restEnergy>0. && std::isfinite(restEnergy) && std::isfinite(seed.charge)
        && finiteVector(seed.x) && finiteVector(seed.u) && finiteVector(e) && finiteVector(b))) return false;
  TrialState trial;
  bool gridForce=false;
  for (unsigned d=0;d<3;++d) {
    trial.x[d]=seed.x[d];
    trial.u[d]=seed.u[d];
    gridForce|=e[d]!=0. || b[d]!=0.;
  }
  const double initialGamma=conservative_orbit::gamma(seed.u);
  if (gridForce && conservative_orbit::momentum(
        trial.u,e,b,seed.charge,seed.mass,.5*dt,initialGamma,c)<0) return false;
  if (!finiteVector(trial.u)) return false;
  const double beforeMap[3]={trial.u[0],trial.u[1],trial.u[2]};
  if (!forward_planar_orbit::advance(planar,trial.x,trial.u,time,dt,seed.charge,seed.mass,c)
      || !finiteVector(trial.x) || !finiteVector(trial.u)) return false;
  const double mapChange=deltaGamma(beforeMap,trial.u);
  if (!std::isfinite(mapChange)) return false;
  if (!gridForce) {
    state=trial;
    externalChange=mapChange;
    return true;
  }
  if (conservative_orbit::momentum(
        trial.u,e,b,seed.charge,seed.mass,.5*dt,conservative_orbit::gamma(trial.u),c)<0) return false;
  if (!finiteVector(trial.u)) return false;

  double gridWork=0.;
  for (unsigned d=0;d<3;++d)
    gridWork+=(seed.charge*e[d])*(trial.x[d]-seed.x[d]);
  const double required=gridWork/restEnergy+mapChange;
  const double rawGamma=conservative_orbit::gamma(trial.u);
  const double correction=required-deltaGamma(seed.u,trial.u);
  const double tolerance=8.*DBL_EPSILON*fmax(rawGamma,initialGamma);
  if (!(std::isfinite(correction) && std::isfinite(tolerance))) return false;
  if (fabs(correction)>tolerance) {
    const double momentum2=conservative_orbit::dot(trial.u,trial.u);
    const double kinetic=momentum2/(1.+rawGamma);
    const double targetKinetic=kinetic+correction;
    if (!(momentum2>0. && targetKinetic>=0. && std::isfinite(targetKinetic))) return false;
    const double momentum=sqrt(momentum2);
    const double targetMomentum=sqrt(targetKinetic*(2.+targetKinetic));
    const double impulse=fabs(seed.charge)*dt*sqrt(conservative_orbit::dot(e,e))/(seed.mass*c);
    const double adjustment=fabs(correction)*(2.+targetKinetic+kinetic)/(targetMomentum+momentum);
    if (!(std::isfinite(impulse) && std::isfinite(targetMomentum) && adjustment<=impulse)) return false;
    const double scale=targetMomentum/momentum;
    for (auto& component : trial.u) component*=scale;
    if (!finiteVector(trial.u) || !(fabs(deltaGamma(seed.u,trial.u)-required)<=tolerance)) return false;
  }
  state=trial;
  externalChange=mapChange;
  return true;
}

__global__ void advanceForwardPlanarMidpointOrbits(const GatherChord* chords,const GatherFields* fields,
    const TrialSeed* seeds,std::size_t seedCount,TrialState* output,double* externalChange,
    std::size_t count,double time,double dt,double lightSpeed,
    prescribed_orbit::BoostedPlanarUndulator planar) {
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;
       row+=std::size_t(gridDim.x)*blockDim.x) {
    const auto slot=chords[row].slot;
    if (slot>=seedCount || !workMatchedForwardPlanar(seeds[slot],fields[row],planar,time,dt,lightSpeed,
                                                   output[row],externalChange[row])) {
      output[row]=TrialState{};
      output[row].x[0]=NAN;
      externalChange[row]=0.;
    }
  }
}

__device__ void borisKick(double (&u)[3],const double (&e)[3],const double (&magnetic)[3],
                          double charge,double mass,double dt,double lightSpeed) {
  const double electricKick=charge*dt/(2.*mass*lightSpeed);
  double minus[3],rotation[3],prime[3],s[3];
  for (unsigned d=0;d<3;++d) minus[d]=u[d]+electricKick*e[d];
  const double rotationScale=charge*dt/(2.*mass*conservative_orbit::gamma(minus));
  for (unsigned d=0;d<3;++d) rotation[d]=rotationScale*magnetic[d];
  const double sScale=2./(1.+conservative_orbit::dot(rotation,rotation));
  for (unsigned d=0;d<3;++d) {
    const auto i=(d+1)%3,j=(d+2)%3;
    prime[d]=rotation[j]*minus[i]-rotation[i]*minus[j];
    prime[d]+=minus[d];
    s[d]=rotation[d]*sScale;
  }
  for (unsigned d=0;d<3;++d) {
    const auto i=(d+1)%3,j=(d+2)%3;
    u[d]=prime[i]*s[j]-prime[j]*s[i];
    u[d]+=minus[d];
    u[d]+=electricKick*e[d];
  }
}

__global__ void advanceLeapfrogOrbits(const GatherChord* chords,const GatherFields* fields,
                                     const TrialSeed* seeds,std::size_t seedCount,TrialState* output,
                                     std::size_t count,double dt,double lightSpeed) {
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;
       row+=std::size_t(gridDim.x)*blockDim.x) {
    auto& end=output[row];
    const auto slot=chords[row].slot;
    if (slot>=seedCount || !(seeds[slot].mass>0.)) {
      end.x[0]=NAN;
      continue;
    }
    const auto& seed=seeds[slot];
    double u[3],e[3],b[3];
    for (unsigned d=0;d<3;++d) {
      u[d]=seed.u[d];
      e[d]=fields[row].electric[d]+seed.externalE[d];
      b[d]=fields[row].magnetic[d]+seed.externalB[d];
    }
    if (seed.fresh) borisKick(u,e,b,-seed.charge,seed.mass,.5*dt,lightSpeed);
    borisKick(u,e,b,seed.charge,seed.mass,dt,lightSpeed);
    const double distance=lightSpeed*dt/conservative_orbit::gamma(u);
    bool finite=true;
    for (unsigned d=0;d<3;++d) {
      end.u[d]=u[d];
      end.x[d]=seed.x[d]+distance*u[d];
      finite=finite && isfinite(end.x[d]) && isfinite(end.u[d]);
    }
    if (!finite) end.x[0]=NAN;
  }
}

__device__ void drift(double (&x)[3],const double (&u)[3],double dt,double lightSpeed) {
  const double distance=lightSpeed*dt/conservative_orbit::gamma(u);
  for (unsigned d=0;d<3;++d) x[d]+=distance*u[d];
}

__device__ void advanceExternalBoris(double (&x)[3],double (&u)[3],const TrialSeed& seed,
    double time,double h,unsigned steps,double lightSpeed,
    const prescribed_orbit::BoostedPlanarUndulator& undulator) {
  for (unsigned j=0;j<steps;++j) {
    drift(x,u,.5*h,lightSpeed);
    double electric[3],magnetic[3];
    undulator.sampleBox(x,time+(j+.5)*h,electric,magnetic);
    borisKick(u,electric,magnetic,seed.charge,seed.mass,h,lightSpeed);
    drift(x,u,.5*h,lightSpeed);
  }
}

__device__ void storeSplitEndpoint(TrialState& end,const double (&x)[3],const double (&u)[3]) {
  bool finite=true;
  for (unsigned d=0;d<3;++d) {
    end.x[d]=x[d];
    end.u[d]=u[d];
    finite=finite && isfinite(end.x[d]) && isfinite(end.u[d]);
  }
  if (!finite) end.x[0]=NAN;
}

template<bool Hybrid,bool Queue>
__global__ void advanceSplitLeapfrogOrbits(
    const GatherChord* chords,const GatherFields* fields,const TrialSeed* seeds,
    std::size_t seedCount,TrialState* output,std::size_t count,double time,double dt,
    unsigned steps,double lightSpeed,prescribed_orbit::BoostedPlanarUndulator undulator,
    unsigned fringeSteps,unsigned* rejected) {
  const double h=dt/steps;
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;
       row+=std::size_t(gridDim.x)*blockDim.x) {
    auto& end=output[row];
    const auto slot=chords[row].slot;
    if (slot>=seedCount || !(seeds[slot].mass>0.)) {
      end.x[0]=NAN;
      continue;
    }
    const auto& seed=seeds[slot];
    const auto& grid=fields[row];
    double x[3],u[3];
    for (unsigned d=0;d<3;++d) {
      x[d]=seed.x[d];
      u[d]=seed.u[d];
    }
    if (seed.previousSelfHalf>0.)
      borisKick(u,grid.electric,grid.magnetic,seed.charge,seed.mass,seed.previousSelfHalf,lightSpeed);
    borisKick(u,grid.electric,grid.magnetic,seed.charge,seed.mass,.5*dt,lightSpeed);
    if (!Hybrid || !forward_planar_orbit::advance(undulator,x,u,time,dt,
                                                  seed.charge,seed.mass,lightSpeed)) {
      const bool fringe=Hybrid &&
          forward_planar_orbit::touchesFringe(undulator,x[2],time,dt,lightSpeed);
      if (Queue) {
        // Stage the state after the self kicks in the original endpoint row.
        // Two counters share one index array, filling from opposite ends.
        end={{x[0],x[1],x[2]},{u[0],u[1],u[2]}};
        const unsigned offset=atomicAdd(rejected+(fringe ? 1 : 0),1u);
        auto* rows=rejected+2;
        rows[fringe ? count-1-offset : offset]=static_cast<unsigned>(row);
        continue;
      } else {
        advanceExternalBoris(x,u,seed,time,fringe ? dt/fringeSteps : h,
                             fringe ? fringeSteps : steps,lightSpeed,undulator);
      }
    }
    storeSplitEndpoint(end,x,u);
  }
}

__global__ void advanceSplitLeapfrogRejected(
    const GatherChord* chords,const TrialSeed* seeds,TrialState* output,
    std::size_t count,double time,double dt,unsigned steps,unsigned fringeSteps,double lightSpeed,
    prescribed_orbit::BoostedPlanarUndulator undulator,const unsigned* rejected) {
  const std::size_t ordinaryRows=rejected[0],fringeRows=rejected[1];
  const std::size_t ordinaryBlocks=(ordinaryRows+blockDim.x-1)/blockDim.x;
  const std::size_t fringeBlocks=(fringeRows+blockDim.x-1)/blockDim.x;
  const auto* rows=rejected+2;
  for (std::size_t block=blockIdx.x;block<ordinaryBlocks+fringeBlocks;block+=gridDim.x) {
    // Keep the two numerical substep counts in different thread blocks.
    const bool fringe=block>=ordinaryBlocks;
    const std::size_t localBlock=fringe ? block-ordinaryBlocks : block;
    const std::size_t i=localBlock*blockDim.x+threadIdx.x;
    if (i>=(fringe ? fringeRows : ordinaryRows)) continue;
    const auto row=rows[fringe ? count-1-i : i];
    const auto& seed=seeds[chords[row].slot];
    auto state=output[row];
    const unsigned substeps=fringe ? fringeSteps : steps;
    advanceExternalBoris(state.x,state.u,seed,time,dt/substeps,substeps,lightSpeed,undulator);
    storeSplitEndpoint(output[row],state.x,state.u);
  }
}

// Each thread evaluates work on one actual orbit. Keep the native x/y/z
// accumulation and each individual substep term until the ordered rank sum.
struct ParticleResidual {
  double force;
  residual_extended::Number defect, nextWork;
};

__global__ void particleResiduals(ResidentOrbits orbits, const GatherFields* used,
                                  const GatherFields* next, double dt, double lightSpeed,
                                  ParticleResidual* particles, residual_extended::Number* substeps) {
  for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<orbits.count;
       i+=std::size_t(gridDim.x)*blockDim.x) {
    const auto& seed=orbits.seeds[orbits.chords[i].slot];
    const auto* states=orbits.states+i*orbits.steps;
    const auto& end=states[orbits.steps-1];
    double de[3],db[3];
    bool finite=true;
    for (int d=0;d<3;++d) {
      de[d]=next[i].electric[d]-used[i].electric[d];
      db[d]=next[i].magnetic[d]-used[i].magnetic[d];
      finite=finite && isfinite(de[d]) && isfinite(db[d]);
    }
    auto& r=particles[i];
    r.force=finite ? fabs(seed.charge/seed.mass)*dt/lightSpeed*(
        sqrt(de[0]*de[0]+de[1]*de[1]+de[2]*de[2])+
        lightSpeed*sqrt(db[0]*db[0]+db[1]*db[1]+db[2]*db[2])) : NAN;
    r.defect=residual_extended::chargeWork(seed.charge,de,seed.x,end.x);
    r.nextWork=residual_extended::chargeWork(seed.charge,next[i].electric,seed.x,end.x);
    const double* begin=seed.x;
    for (unsigned n=0;n<orbits.steps;++n) {
      substeps[i*orbits.steps+n]=residual_extended::chargeWork(seed.charge,used[i].electric,begin,states[n].x);
      begin=states[n].x;
    }
  }
}

constexpr unsigned residualChunk=64;
struct ResidualChunk {
  double force,roughDefect,roughScale;
  int defectExponent,scaleExponent;
  residual_extended::Increments defect,scale;
};

// Rough sums only select a likely exponent for each chunk. Each map is
// independently checked against the actual incoming sum before it is used.
__global__ void summarizeChunks(const ParticleResidual* rows,const residual_extended::Number* work,
                                std::size_t count,unsigned steps,ResidualChunk* chunks) {
  const unsigned lane=threadIdx.x;
  const std::size_t i=std::size_t(blockIdx.x)*residualChunk+lane;
  __shared__ double maximum[residualChunk],defect[residualChunk],scale[residualChunk];
  maximum[lane]=defect[lane]=scale[lane]=0.;
  if (i<count) {
    maximum[lane]=isfinite(rows[i].force) ? rows[i].force : INFINITY;
    defect[lane]=residual_extended::positiveDouble(rows[i].defect);
    double value=residual_extended::positiveDouble(rows[i].nextWork);
    for (unsigned n=0;n<steps;++n) value+=residual_extended::positiveDouble(work[i*steps+n]);
    scale[lane]=value;
  }
  for (unsigned offset=residualChunk/2;offset;offset/=2) {
    __syncthreads();
    if (lane<offset) {
      maximum[lane]=fmax(maximum[lane],maximum[lane+offset]);
      defect[lane]+=defect[lane+offset]; scale[lane]+=scale[lane+offset];
    }
  }
  if (!lane) {
    chunks[blockIdx.x].force=maximum[0];
    chunks[blockIdx.x].roughDefect=defect[0];
    chunks[blockIdx.x].roughScale=scale[0];
  }
}

__global__ void predictChunkExponents(ResidualChunk* chunks,unsigned count) {
  double defect=0.,scale=0.;
  for (unsigned j=0;j<count;++j) {
    auto& c=chunks[j];
    c.defectExponent=residual_extended::normalExponent(defect);
    c.scaleExponent=residual_extended::normalExponent(scale);
    defect+=c.roughDefect; scale+=c.roughScale;
  }
}

__global__ void orderedChunkMaps(const ParticleResidual* rows,const residual_extended::Number* work,
                                 std::size_t count,unsigned steps,ResidualChunk* chunks) {
  using namespace residual_extended;
  const unsigned lane=threadIdx.x;
  const std::size_t i=std::size_t(blockIdx.x)*residualChunk+lane;
  const int de=chunks[blockIdx.x].defectExponent,se=chunks[blockIdx.x].scaleExponent;
  __shared__ Increments defect[residualChunk],scale[residualChunk];
  Increments d={},s={};
  if (i<count) {
    d=atExponent(rows[i].defect,de);
    for (unsigned n=0;n<steps;++n) s=compose(s,atExponent(work[i*steps+n],se));
    s=compose(s,atExponent(rows[i].nextWork,se));
  }
  defect[lane]=d; scale[lane]=s;
  for (unsigned width=1;width<residualChunk;width*=2) {
    __syncthreads();
    const unsigned base=2*lane*width;
    if (base<residualChunk) {
      defect[base]=compose(defect[base],defect[base+width]);
      scale[base]=compose(scale[base],scale[base+width]);
    }
  }
  if (!lane) { chunks[blockIdx.x].defect=defect[0]; chunks[blockIdx.x].scale=scale[0]; }
}

__global__ void finishOrderedResidual(const ParticleResidual* rows,const residual_extended::Number* work,
                                      std::size_t count,unsigned steps,const ResidualChunk* chunks,
                                      unsigned chunkCount,double* local) {
  using namespace residual_extended;
  double force=0.,defect=0.,scale=0.;
  for (unsigned j=0;j<chunkCount;++j) {
    const auto& c=chunks[j];
    force=fmax(force,c.force);
    // Even a rounded zero estimate can hide a collection of subnormal terms.
    // Fall back for that binade as well, except for exact identity maps.
    const bool dDone=applyInBinade(defect,c.defectExponent,c.defect) ||
        (!defect && !c.defect.even && !c.defect.odd && !c.roughDefect);
    const bool sDone=applyInBinade(scale,c.scaleExponent,c.scale) ||
        (!scale && !c.scale.even && !c.scale.odd && !c.roughScale);
    if (!dDone || !sDone) {
      const auto begin=std::size_t(j)*residualChunk;
      for (std::size_t i=begin;i<count && i<begin+residualChunk;++i) {
        if (!dDone) defect=accumulateAbsolute(defect,rows[i].defect);
        if (!sDone) {
          for (unsigned n=0;n<steps;++n) scale=accumulateAbsolute(scale,work[i*steps+n]);
          scale=accumulateAbsolute(scale,rows[i].nextWork);
        }
      }
    }
  }
  local[0]=force; local[1]=defect; local[2]=scale; local[3]=static_cast<double>(count);
}

template<class T>
bool reserveOptional(Buffer<T>& buffer,std::size_t size) {
  try { buffer.resize(size); }
  catch (const std::bad_alloc&) { return false; }
  catch (const std::length_error&) { return false; }
  return true;
}

__global__ void checkInterior(ResidentOrbits orbits,TrialDomain domain,TrialBounds* total) {
  // Reduce the per-particle extents in shared memory before touching the
  // single host-visible certificate. A rejected row invalidates the batch.
  __shared__ TrialBounds block;
  if (!threadIdx.x) {
    block.rejected=0; block.boundaryCount=0;
    for (int d=0;d<3;++d) {
      block.gather.first[d]=block.deposit.first[d]=domain.cells[d];
      block.gather.last[d]=block.deposit.last[d]=-1;
    }
  }
  __syncthreads();
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
       row<orbits.count;row+=std::size_t(blockDim.x)*gridDim.x) {
    const auto& seed=orbits.seeds[row];
    // Identity also proves every slot participates once in particle order.
    if (orbits.chords[row].slot!=row || !(seed.mass>0.) || !isfinite(seed.charge) ||
        !isfinite(orbits.states[row*orbits.steps].x[0])) {
      atomicExch(&block.rejected,1); continue;
    }
    const auto& end=orbits.states[(row+1)*orbits.steps-1];
    bool boundary=false;
    for (int d=0;d<3;++d) {
      const double a=seed.x[d], b=end.x[d], h=domain.spacing[d];
      const double x=(a-domain.origin[d])/h, v=(b-a)/h;
      const double mid=((a+b)*.5-domain.origin[d])/h;
      const double lo=fmin(x,x+v),hi=fmax(x,x+v);
      const double gl=floor(fmin(lo,mid-.5))-(d==1?0:1);
      const double gh=floor(fmax(hi,mid))+(d==1?1:2);
      if (!(fabs(v)<=1. &&
            lo>=1. && hi<double(domain.cells[d])-2. && isfinite(mid) &&
            gl>=0. && gh<double(domain.cells[d]) && isfinite(end.u[d]))) {
        atomicExch(&block.rejected,1); break;
      }
      if (!(a>domain.lower[d] && a<domain.upper[d] && b>domain.lower[d] && b<domain.upper[d]))
        boundary=true;
      atomicMin(&block.gather.first[d],int(gl)); atomicMax(&block.gather.last[d],int(gh));
      atomicMin(&block.deposit.first[d],int(floor(lo))); atomicMax(&block.deposit.last[d],int(floor(hi)));
    }
    if (boundary) atomicAdd(&block.boundaryCount,1u);
  }
  __syncthreads();
  if (threadIdx.x<3) {
    const auto d=threadIdx.x;
    atomicMin(&total->gather.first[d],block.gather.first[d]);
    atomicMax(&total->gather.last[d],block.gather.last[d]);
    atomicMin(&total->deposit.first[d],block.deposit.first[d]);
    atomicMax(&total->deposit.last[d],block.deposit.last[d]);
  }
  if (!threadIdx.x && block.rejected) atomicExch(&total->rejected,1);
  if (!threadIdx.x && block.boundaryCount) atomicAdd(&total->boundaryCount,block.boundaryCount);
}

__global__ void packBoundaryRows(ResidentOrbits orbits,TrialDomain domain,
                                 BoundaryOrbit* exceptions,unsigned* cursor) {
  for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
       row<orbits.count;row+=std::size_t(blockDim.x)*gridDim.x) {
    const auto& seed=orbits.seeds[row];
    const auto& end=orbits.states[(row+1)*orbits.steps-1];
    for (int d=0;d<3;++d) {
      if (seed.x[d]>domain.lower[d] && seed.x[d]<domain.upper[d] &&
          end.x[d]>domain.lower[d] && end.x[d]<domain.upper[d]) continue;
      exceptions[atomicAdd(cursor,1u)]={row,end};
      break;
    }
  }
}

struct Workspace {
  Buffer<GatherChord> chords;
  Buffer<GatherFields> results,alternate;
  bool alternateIsCurrent=false;
  Buffer<GatherFields>& current() { return alternateIsCurrent ? alternate : results; }
  Buffer<GatherFields>& other() { return alternateIsCurrent ? results : alternate; }
  Buffer<double> deviceFields;
  std::vector<double> hostFields;
};
}

struct TrialOrbits::Storage {
  Workspace gather;
  Buffer<ParticleResidual> residualParticles;
  Buffer<ResidualChunk> residualChunks;
  Buffer<residual_extended::Number> residualWork;
  Buffer<double> reduced;
  Buffer<TrialSeed> seeds;
  Buffer<TrialState> output;
  Buffer<double> planarExternalChange;
  Buffer<unsigned> splitRejected;
  Buffer<TrialState> endpoints;
  Buffer<TrialBounds> bounds;
  Buffer<BoundaryOrbit> boundaryRows;
  Buffer<unsigned> boundaryCursor;
  std::vector<TrialState> hostTile;
  std::vector<double> hostPlanarExternalChange;
  std::size_t seedCount=0, gathered=0;
  ResidentOrbits resident{};
};

TrialOrbits::TrialOrbits():storage_(new Storage) {}
TrialOrbits::~TrialOrbits()=default;
ResidentOrbits TrialOrbits::resident() const { return storage_->resident; }

void TrialOrbits::downloadFields(GatherFields* out,std::size_t count,bool previous) const {
  auto& gather=storage_->gather;
  (previous ? gather.other() : gather.current()).download(out,count);
}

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
                          const std::function<void(std::size_t,std::size_t,const TrialState*)>& consume,
                          bool keepOnDevice) {
  return advancePrescribed(time,dt,steps,lightSpeed,count,dipole,{},consume,keepOnDevice);
}

bool TrialOrbits::advancePrescribed(double time,double dt,unsigned steps,double lightSpeed,std::size_t count,
                           const conservative_orbit::TrialDipole& dipole,
                           const prescribed_orbit::BoostedPlanarUndulator& planar,
                           const std::function<void(std::size_t,std::size_t,const TrialState*)>& consume,
                           bool keepOnDevice) {
  auto& s=*storage_;
  s.resident={};
  if (!steps || !count || count!=s.gathered || !s.seedCount) return false;
  // The host needs the native substep endpoints for boundary decisions and
  // its extended-precision ledger. Transfer them in bounded tiles even on a
  // larger GPU or with an unusually large number of particles/substeps.
  constexpr std::size_t tileStates=(16*1024*1024)/sizeof(TrialState);
  if (count>std::numeric_limits<std::size_t>::max()/steps) return false;
  const std::size_t total=count*steps;
  const auto tileLimit=std::max<std::size_t>(tileStates,steps);
  // The old replay is tuned for a single kick. The planar midpoint path
  // retains every candidate substep when the array budget permits, even
  // when its physical exceptions have to be read back in capped tiles.
  std::size_t capacity=planar.enabled() ? total : std::min(total,tileLimit);
  if (capacity>s.output.capacity()) {
    const auto freeStates=availableDeviceBytes()/sizeof(TrialState);
    capacity=s.output.capacity()+std::min(capacity-s.output.capacity(),freeStates);
  }
  const bool retained=capacity>=total;
  const std::size_t tile=(keepOnDevice ? capacity : std::min(capacity,tileLimit))/steps;
  if (!tile || (keepOnDevice && tile<count)) return false;
  if (!reserveOptional(s.output,retained ? total : tile*steps)) return false;
  if (!keepOnDevice) s.hostTile.resize(tile*steps);
  for (std::size_t first=0;first<count;first+=tile) {
    const std::size_t n=std::min(tile,count-first);
    auto* output=s.output.data()+(retained ? first*steps : 0);
    const unsigned blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(n-1)/128));
    advanceOrbits<<<blocks,128>>>(s.gather.chords.data()+first,s.gather.current().data()+first,
        s.seeds.data(),s.seedCount,output,n,steps,time,dt/steps,lightSpeed,dipole,planar);
    checkLaunch("conservative trial particle orbits");
    if (!keepOnDevice) {
      check(toHost(s.hostTile.data(),output,n*steps*sizeof(TrialState)),"read trial orbit tile");
      consume(first,n,s.hostTile.data());
    }
  }
  // A tiled output reuses the same allocation and cannot back later deposits.
  if (retained) s.resident={s.seeds.data(),s.output.data(),s.gather.chords.data(),count,steps};
  return true;
}

bool TrialOrbits::advanceForwardPlanarMidpoint(double time,double dt,double lightSpeed,
    std::size_t count,const prescribed_orbit::BoostedPlanarUndulator& planar,
    const std::function<void(std::size_t,std::size_t,const TrialState*,const double*)>& consume) {
  auto& s=*storage_;
  s.resident={};
  if (!(dt>0. && std::isfinite(dt) && std::isfinite(time) && planar.enabled()) ||
      !count || count!=s.gathered || !s.seedCount || !consume) return false;
  constexpr auto bytesPerRow=sizeof(TrialState)+sizeof(double);
  constexpr std::size_t tileRows=(16*1024*1024)/bytesPerRow;
  const auto reserved=std::min(s.output.capacity(),s.planarExternalChange.capacity());
  const auto tile=std::min({count,tileRows,reserved+availableDeviceBytes()/bytesPerRow});
  if (!tile || !reserveOptional(s.output,tile) || !reserveOptional(s.planarExternalChange,tile))
    return false;
  s.hostTile.resize(tile);
  s.hostPlanarExternalChange.resize(tile);
  for (std::size_t first=0;first<count;first+=tile) {
    const auto rows=std::min(tile,count-first);
    constexpr unsigned threads=128;
    const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(rows-1)/threads));
    advanceForwardPlanarMidpointOrbits<<<blocks,threads>>>(s.gather.chords.data()+first,
        s.gather.current().data()+first,s.seeds.data(),s.seedCount,s.output.data(),
        s.planarExternalChange.data(),rows,time,dt,lightSpeed,planar);
    checkLaunch("work-matched forward planar midpoint orbits");
    s.output.download(s.hostTile.data(),rows);
    s.planarExternalChange.download(s.hostPlanarExternalChange.data(),rows);
    consume(first,rows,s.hostTile.data(),s.hostPlanarExternalChange.data());
  }
  return true;
}

bool TrialOrbits::advanceLeapfrog(double dt,double lightSpeed,std::size_t count) {
  auto& s=*storage_;
  s.resident={};
  if (!(dt>0.) || !count || count!=s.gathered || !s.seedCount ||
      !reserveOptional(s.output,count)) return false;
  constexpr unsigned threads=128;
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
  advanceLeapfrogOrbits<<<blocks,threads>>>(s.gather.chords.data(),s.gather.current().data(),
      s.seeds.data(),s.seedCount,s.output.data(),count,dt,lightSpeed);
  checkLaunch("explicit leapfrog particle orbits");
  s.resident={s.seeds.data(),s.output.data(),s.gather.chords.data(),count,1};
  return true;
}

bool TrialOrbits::advanceSplitLeapfrog(double time,double dt,unsigned steps,double lightSpeed,
                                       std::size_t count,
                                       const prescribed_orbit::BoostedPlanarUndulator& undulator,
                                       unsigned fringeSteps) {
  auto& s=*storage_;
  s.resident={};
  if (!(dt>0.) || !steps || !count || count!=s.gathered || !s.seedCount ||
      (fringeSteps && !undulator.enabled()) ||
      !reserveOptional(s.output,count)) return false;
  constexpr unsigned threads=128;
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
  const auto* chords=s.gather.chords.data();
  const auto* fields=s.gather.current().data();
  const auto* seeds=s.seeds.data();
  auto* output=s.output.data();
  if (!fringeSteps) {
    advanceSplitLeapfrogOrbits<false,false><<<blocks,threads>>>(chords,fields,seeds,s.seedCount,
        output,count,time,dt,steps,lightSpeed,undulator,0,nullptr);
    checkLaunch("split leapfrog with prescribed undulator substeps");
  } else if (count<=std::numeric_limits<unsigned>::max() &&
             reserveOptional(s.splitRejected,count+2)) {
    auto* rejected=s.splitRejected.data();
#if defined(__HIPCC__)
    check(hipMemsetAsync(rejected,0,2*sizeof(unsigned)), "clear split orbit rejection counts");
#else
    check(cudaMemsetAsync(rejected,0,2*sizeof(unsigned)), "clear split orbit rejection counts");
#endif
    advanceSplitLeapfrogOrbits<true,true><<<blocks,threads>>>(chords,fields,seeds,s.seedCount,
        output,count,time,dt,steps,lightSpeed,undulator,fringeSteps,rejected);
    checkLaunch("split leapfrog with forward undulator map");
    // Bound the launch overhead with sparse or empty queues. The grid-stride
    // loop consumes both full queues even when most of the map calls reject.
    advanceSplitLeapfrogRejected<<<std::min(blocks,256u),threads>>>(chords,seeds,output,
        count,time,dt,steps,fringeSteps,lightSpeed,undulator,rejected);
    checkLaunch("split leapfrog numerical fallback orbits");
  } else {
    advanceSplitLeapfrogOrbits<true,false><<<blocks,threads>>>(chords,fields,seeds,s.seedCount,
        output,count,time,dt,steps,lightSpeed,undulator,fringeSteps,nullptr);
    checkLaunch("split leapfrog hybrid without optional rejection buffer");
  }
  s.resident={s.seeds.data(),s.output.data(),s.gather.chords.data(),count,1};
  return true;
}

bool TrialOrbits::certifyInterior(const TrialDomain& domain,TrialBounds& bounds,std::vector<BoundaryOrbit>& rows) {
  auto& s=*storage_;
  rows.clear();
  if (!s.resident.count || s.resident.count>std::numeric_limits<unsigned>::max() || !reserveOptional(s.bounds,1)) return false;
  bounds={};
  for (int d=0;d<3;++d) {
    bounds.deposit.first[d]=bounds.gather.first[d]=domain.cells[d];
    bounds.deposit.last[d]=bounds.gather.last[d]=-1;
  }
  s.bounds.upload(&bounds,1);
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(s.resident.count-1)/128));
  checkInterior<<<blocks,128>>>(s.resident,domain,s.bounds.data());
  checkLaunch("certify interior particle trajectories and gather support");
  s.bounds.download(&bounds,1);
  if (bounds.rejected) return false;
  if (bounds.boundaryCount) {
    if (!reserveOptional(s.boundaryRows,bounds.boundaryCount) || !reserveOptional(s.boundaryCursor,1)) return false;
    const unsigned zero=0; s.boundaryCursor.upload(&zero,1);
    packBoundaryRows<<<blocks,128>>>(s.resident,domain,s.boundaryRows.data(),s.boundaryCursor.data());
    checkLaunch("pack physical boundary particle endpoints");
    rows.resize(bounds.boundaryCount);
    s.boundaryRows.download(rows.data(),rows.size());
    std::sort(rows.begin(),rows.end(),[](const BoundaryOrbit& a,const BoundaryOrbit& b){ return a.row<b.row; });
  }
  return true;
}

void TrialOrbits::downloadStates(std::vector<TrialState>& states) const {
  const auto& s=*storage_;
  if (!s.resident.count) throw std::logic_error("Missing resident trial for replay");
  states.resize(s.resident.count*s.resident.steps);
  s.output.download(states.data(),states.size());
}

void TrialOrbits::downloadEndpoints(std::vector<TrialState>& states) {
  auto& s=*storage_;
  const auto count=s.resident.count;
  const auto steps=s.resident.steps;
  if (!count) throw std::logic_error("Missing resident trial for endpoint replay");
  if (steps==1) {
    downloadStates(states);
    return;
  }
  states.resize(count);
  const auto held=s.endpoints.capacity();
  if ((count<=held || count-held<=availableDeviceBytes()/sizeof(TrialState)) &&
      reserveOptional(s.endpoints,count)) {
    constexpr unsigned threads=128;
    const auto blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
    packOrbitEndpoints<<<blocks,threads>>>(s.resident,s.endpoints.data());
    checkLaunch("pack accepted midpoint endpoints");
    s.endpoints.download(states.data(),count);
    return;
  }
  const auto tile=std::max<std::size_t>(1,65536/steps);
  s.hostTile.resize(tile*steps);
  for (std::size_t first=0;first<count;first+=tile) {
    const auto n=std::min(tile,count-first);
    downloadRows(first,n,s.hostTile.data());
    for (std::size_t i=0;i<n;++i) states[first+i]=s.hostTile[(i+1)*steps-1];
  }
}

void TrialOrbits::downloadRows(std::size_t first,std::size_t count,TrialState* result) const {
  const auto& s=*storage_;
  if (first>s.resident.count || count>s.resident.count-first) throw std::out_of_range("Invalid trial readback range");
  if (count) check(toHost(result,s.output.data()+first*s.resident.steps,
                          count*s.resident.steps*sizeof(TrialState)),"read limited-memory orbit fallback");
}

bool gatherBinomialXZ(const EBFieldGrid& fields, const YeeComponent* oldElectric,
                      const GatherBox& box,const GatherChord* chords,
                      GatherFields* result,std::size_t count,TrialOrbits* cache,const double* residentOrigin,ResidualReduction* reduction) {
  const ResidentOrbits orbits=cache ? cache->storage_->resident : ResidentOrbits{};
  if (cache && !reduction) { cache->storage_->gathered=0; cache->storage_->resident={}; }
  if (!count || (!cache && !result) || (residentOrigin ? orbits.count!=count : !chords)) return false;
  if (reduction && (!cache || !residentOrigin || !orbits.steps)) return false;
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
  auto& target=reduction ? storage.other() : storage.current();
  const double* deviceB[3]={};
  const double* previousB[3]={};
  MagneticHostBox previousBoxes[3]={};
  bool centeredDeviceB=!oldElectric && residentCowanLeapfrogMagnetic(fields,previousB,previousBoxes);
  if (centeredDeviceB)
    for (const auto& support:previousBoxes) for (unsigned d=0;d<3;++d)
      if (box.first[d]<0 || static_cast<std::size_t>(box.first[d])<support.first[d] ||
          static_cast<std::size_t>(box.last[d])>=support.end[d]) centeredDeviceB=false;
  const bool residentB=(oldElectric || centeredDeviceB) && residentCowanMagnetic(fields,deviceB);
  double* deviceE[3]={};
  const double* oldDeviceE[3]={};
  const bool residentE=(oldElectric || centeredDeviceB) && residentCowanElectric(fields,deviceE,oldDeviceE);
  const int firstPacked=residentE ? 3 : 0;
  const int endPacked=residentB ? 3 : 6;
  const int packedComponents=endPacked-firstPacked;
  const std::size_t packedValues=packedComponents*grid.volume;
  const auto chunkCount=1+(count-1)/residualChunk;
  std::size_t extra=0;
  const auto room=[&](std::size_t requested,std::size_t capacity,std::size_t element) {
    if (requested<=capacity) return true;
    const auto growth=requested-capacity;
    if (growth>(std::numeric_limits<std::size_t>::max()-extra)/element) return false;
    extra+=growth*element;
    return true;
  };
  if (reduction) {
    auto& s=*cache->storage_;
    if (!room(count,s.residualParticles.capacity(),sizeof(ParticleResidual)) ||
        !room(count*orbits.steps,s.residualWork.capacity(),sizeof(residual_extended::Number)) ||
        !room(chunkCount,s.residualChunks.capacity(),sizeof(ResidualChunk)) ||
        !room(4,s.reduced.capacity(),sizeof(double))) return false;
  }
  if (!room(packedValues,storage.deviceFields.capacity(),sizeof(double)) ||
      !room(count,storage.chords.capacity(),sizeof(GatherChord)) ||
      !room(count,target.capacity(),sizeof(GatherFields)) ||
      (extra && extra>availableDeviceBytes())) return false;
  if (!reserveOptional(storage.deviceFields,packedValues) ||
      !reserveOptional(storage.chords,count) || !reserveOptional(target,count)) return false;
  if (reduction) {
    auto& s=*cache->storage_;
    if (!reserveOptional(s.residualParticles,count) || !reserveOptional(s.residualWork,count*orbits.steps) ||
        !reserveOptional(s.residualChunks,chunkCount) || !reserveOptional(s.reduced,4)) return false;
  }
  const YeeComponent* native[6]={&fields.ex(),&fields.ey(),&fields.ez(),
                                 &fields.bx(),&fields.by(),&fields.bz()};
  storage.hostFields.resize(packedValues);
  for (int a=firstPacked;a<endPacked;++a) {
    const auto& f=*native[a];
    for (int k=box.first[2];k<=box.last[2];++k)
      for (int j=box.first[1];j<=box.last[1];++j) {
        const auto offset=(static_cast<std::size_t>(k)*f.ny()+j)*f.nx()+box.first[0];
        double* row=storage.hostFields.data()+grid.index(a-firstPacked,box.first[0],j,k);
        if (a<3) {
          const double* e=f.data()+offset;
          const double* old=oldElectric ? oldElectric[a].data()+offset : e;
          for (std::size_t i=0;i<grid.width;++i) row[i]=e[i]+old[i];
        } else {
          std::copy_n(f.data()+offset,grid.width,row);
        }
      }
  }
  storage.deviceFields.upload(storage.hostFields.data(),storage.hostFields.size());
  grid.fields=storage.deviceFields.data();
  for (int a=0;a<3;++a) {
    auto& b=grid.magnetic[a];
    if (residentE) grid.electric[a]={oldElectric ? deviceE[a] : oldDeviceE[a],
                                     oldDeviceE[a],native[a]->nx(),native[a]->ny()};
    b.values=residentB ? deviceB[a] : grid.fields+(a+3-firstPacked)*grid.volume;
    b.width=residentB ? native[a+3]->nx() : grid.width;
    b.height=residentB ? native[a+3]->ny() : grid.height;
    if (!residentB) std::copy_n(box.first,3,b.first);
    if (centeredDeviceB) {
      const auto& support=previousBoxes[a];
      auto& old=grid.previousMagnetic[a];
      old.values=previousB[a];
      old.width=support.end[0]-support.first[0];
      old.height=support.end[1]-support.first[1];
      for (unsigned d=0;d<3;++d) old.first[d]=static_cast<int>(support.first[d]);
    }
  }
  const unsigned int threads=128;
  const unsigned int blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
  ChordFrame frame={};
  if (residentOrigin) {
    std::copy_n(residentOrigin,3,frame.origin);
    const auto& g=fields.geometry();
    frame.spacing[0]=g.dx; frame.spacing[1]=g.dy; frame.spacing[2]=g.dz;
    gatherParticles<true><<<blocks,threads>>>(grid,nullptr,target.data(),count,orbits,frame);
  } else {
    storage.chords.upload(chords,count);
    gatherParticles<false><<<blocks,threads>>>(grid,storage.chords.data(),target.data(),count,orbits,frame);
  }
  checkLaunch("binomial particle residual gather");
  if (reduction) {
    auto& s=*cache->storage_;
    particleResiduals<<<blocks,threads>>>(orbits,storage.current().data(),target.data(),
        reduction->dt,reduction->lightSpeed,s.residualParticles.data(),s.residualWork.data());
    checkLaunch("per-particle conservative residual");
    const auto chunks=static_cast<unsigned>(chunkCount);
    summarizeChunks<<<chunks,residualChunk>>>(s.residualParticles.data(),s.residualWork.data(),count,
                                               orbits.steps,s.residualChunks.data());
    checkLaunch("conservative residual chunk estimates");
    predictChunkExponents<<<1,1>>>(s.residualChunks.data(),chunks);
    checkLaunch("conservative residual exponent estimates");
    orderedChunkMaps<<<chunks,residualChunk>>>(s.residualParticles.data(),s.residualWork.data(),count,
                                               orbits.steps,s.residualChunks.data());
    checkLaunch("ordered conservative residual chunks");
    finishOrderedResidual<<<1,1>>>(s.residualParticles.data(),s.residualWork.data(),count,orbits.steps,
                                   s.residualChunks.data(),chunks,s.reduced.data());
    checkLaunch("ordered conservative residual");
    s.reduced.download(reduction->local,4);
    for (double v:reduction->local) if (!std::isfinite(v)) return false;
    storage.alternateIsCurrent=!storage.alternateIsCurrent;
  } else if (result) target.download(result,count);
  if (cache) cache->storage_->gathered=count;
  return true;
}
}}
