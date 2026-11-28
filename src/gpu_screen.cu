#include "gpu_runtime.h"
#include "gpu_screen.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <new>
#include <vector>
#include <cfloat>

namespace aprl { namespace gpu {
namespace {
struct Weights {
  std::size_t first, past;
  double firstScale, interiorScale, lastScale;
  bool impulse;
};
struct Ray { double area[6]; Weights bins; };
struct Edge { unsigned ray; double delay0,delay1; };
struct Patch { unsigned ray; Weights bins; };

// The x86 reference rounds each arrival-clock operation to a 64-bit
// significand. Represent that number as a binary64 high part and an exact
// low part. Ambiguous rounding, cancellation or an extreme exponent takes
// the native host clock path. Physical field factors stay in binary64.
struct ClockPair { double hi,lo; };
__device__ ClockPair twoSum(double a,double b) {
  const double h=a+b, v=h-a;
  return {h,(a-(h-v))+(b-v)};
}
__device__ ClockPair clockRound(double a,double b,bool& safe) {
  const auto pair=twoSum(a,b);
  if (!(fabs(pair.hi)>1.e-250 && fabs(pair.hi)<1.e250)) {
    safe=false;
    return pair;
  }
  int exponent;
  const double fraction=frexp(pair.hi,&exponent);
  if (fabs(fraction)==.5 && pair.lo!=0. && signbit(pair.hi)!=signbit(pair.lo)) --exponent;
  const double unit=ldexp(1.,exponent-64);
  const double tail=pair.lo/unit, quantized=nearbyint(tail);
  if (fabs(fabs(tail-quantized)-.5)<1.e-9) safe=false;
  return twoSum(pair.hi,quantized*unit);
}
__device__ ClockPair clockAdd(ClockPair a,ClockPair b,bool& safe) {
  const auto sum=twoSum(a.hi,b.hi);
  return clockRound(sum.hi,(sum.lo+a.lo)+b.lo,safe);
}
__device__ ClockPair clockDivide(ClockPair a,ClockPair b,bool& safe) {
  const double q=a.hi/b.hi;
  const double residual=(fma(-q,b.hi,a.hi)+a.lo)-q*b.lo;
  return clockRound(q,residual/b.hi,safe);
}
__device__ bool multiBinWeights(const radiation::Source& s,double d0,double d1,double dt,
                                std::size_t first,std::size_t last,Weights& w) {
  bool safe=true;
  const ClockPair step={dt,0.};
  const auto l=clockDivide(clockAdd({s.base0,s.tail0},{d0,0.},safe),step,safe);
  const auto r=clockDivide(clockAdd({s.base1,s.tail1},{d1,0.},safe),step,safe);
  const auto width=clockAdd(r,{-l.hi,-l.lo},safe);
  const auto leftOverlap=clockAdd({static_cast<double>(first+1),0.},{-l.hi,-l.lo},safe);
  const auto rightOverlap=clockAdd(r,{-static_cast<double>(last),0.},safe);
  const auto left=clockDivide(leftOverlap,width,safe);
  const auto right=clockDivide(rightOverlap,width,safe);
  const double middle=last>first+1 ? clockDivide({1.,0.},width,safe).hi/dt : 0.;
  if (!safe) return false;
  w={first,last+1,left.hi/dt,middle,right.hi/dt,false};
  return true;
}
__global__ void evaluate(const radiation::Source* sources, unsigned count, std::size_t nx,
                         std::size_t pixelOffset,unsigned pixels,double x0,double y0,
                         double dx,double dy,double z,double dt,std::size_t nt,bool hostExtended,
                         Ray* rays, Edge* edges,unsigned* counters) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=pixels*count) return;
  const auto p=pixelOffset+i/count;
  const auto& s=sources[i%count];
  const double x=x0+(p%nx)*dx,y=y0+(p/nx)*dy;
  Ray& ray=rays[i];
  ray.bins={};
  if (!radiation::areaAt(s,x,y,z,ray.area)) { atomicOr(counters+1,1u); return; }

  const double d0=radiation::transverseDelay(s.x0,x,y,z);
  const double d1=radiation::transverseDelay(s.x1,x,y,z);
  const double a=s.base0+d0, b=s.base1+d1;
  // Only classify a finite, ordered interval strictly inside a single bin.
  // The guard covers rounding the original extended-precision base, the
  // addition, division and conversion of the two adjacent bin edges.
  const double guard=64.*2.2204460492503131e-16*
      (fabs(s.base0)+fabs(s.base1)+fabs(d0)+fabs(d1)+fabs(a)+fabs(b)+dt)
      +64.*2.2250738585072014e-308;
  if (b-a>guard) {
    if (b < -guard || a > nt*dt+guard) return;
    const double left=floor(a/dt);
    if (left>=0. && left<static_cast<double>(nt) && left<4503599627370495. &&
        a-left*dt>guard && (left+1.)*dt-b>guard) {
      const auto bin=static_cast<std::size_t>(left);
      ray.bins={bin,bin+1,1./dt,0.,0.,false};
      return;
    }
    const double right=floor(b/dt);
    if (hostExtended && left>=0. && right>left && right<static_cast<double>(nt) &&
        right<4503599627370495. && a-left*dt>guard && (left+1.)*dt-a>guard &&
        b-right*dt>guard && (right+1.)*dt-b>guard &&
        multiBinWeights(s,d0,d1,dt,static_cast<std::size_t>(left),
                        static_cast<std::size_t>(right),ray.bins)) return;
  }
  // CPU long double handles edge hits, multi-bin rays, vanishing widths and
  // near cancellation on exactly the same clock as the reference solver.
  const unsigned which=atomicAdd(counters,1u);
  edges[which]={i,d0,d1};
}
Weights exactBins(const radiation::Clock& clock,const Edge& edge,double dt,std::size_t nt) {
  const long double start=clock.base0+edge.delay0, end=clock.base1+edge.delay1;
  if (end<start) throw std::domain_error("Noncausal lab segment arrival at finite radiation screen");
  if (!std::isfinite(start) || !std::isfinite(end))
    throw std::domain_error("Nonfinite finite-screen arrival time");
  const long double left=start/dt,right=end/dt;
  if (right<0.L || left>=nt) return {};
  const auto first=static_cast<std::size_t>(std::max(0.L,left));
  if (right==left) return {first,first+1,0.,0.,0.,true};
  if (left>=0.L && right<=static_cast<long double>(first+1))
    return {first,first+1,1./dt,0.,0.,false};
  const auto past=static_cast<std::size_t>(std::min(static_cast<long double>(nt),std::ceil(right)));
  if (past<=first) return {};
  const long double width=right-left;
  const auto scale=[&](std::size_t bin) {
    const long double overlap=std::min(right,static_cast<long double>(bin+1))-
                              std::max(left,static_cast<long double>(bin));
    return static_cast<double>(overlap/width)/dt;
  };
  return {first,past,scale(first),static_cast<double>(1.L/width)/dt,scale(past-1),false};
}
__global__ void patchEdges(Ray* rays,const Patch* patches,unsigned count) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count) rays[patches[i].ray].bins=patches[i].bins;
}
// Track the occupied time range per pixel so work scales with the
// arriving signal even when the output has a long quiet interval.
constexpr unsigned binTile=32, rayTile=64;
struct Range { std::size_t first,past; };
__global__ void pixelRanges(const Ray* rays,unsigned count,Range* ranges,std::size_t nt) {
  __shared__ Range part[128];
  const unsigned lane=threadIdx.x,p=blockIdx.x;
  Range span={nt,0};
  for (unsigned s=lane;s<count;s+=blockDim.x) {
    const auto& w=rays[p*count+s].bins;
    if (w.past>w.first) {
      span.first=w.first<span.first ? w.first : span.first;
      span.past=w.past>span.past ? w.past : span.past;
    }
  }
  part[lane]=span;
  __syncthreads();
  for (unsigned stride=blockDim.x/2;stride;stride/=2) {
    if (lane<stride) {
      const auto& b=part[lane+stride];
      if (b.first<part[lane].first) part[lane].first=b.first;
      if (b.past>part[lane].past) part[lane].past=b.past;
    }
    __syncthreads();
  }
  if (!lane) ranges[p]=part[0];
}
// Six lanes own the field components at each time bin. The two bit masks
// list its hits in a tile of 64 consecutive sources in input order.
__global__ void accumulateBins(const Ray* rays,const Range* ranges,unsigned count,std::size_t nt,
                           double dt,double* field) {
  const unsigned p=blockIdx.x,lane=threadIdx.x;
  const Range range=ranges[p];
  const std::size_t start=(range.first/binTile+blockIdx.y)*binTile;
  if (start>=range.past) return;
  __shared__ Ray tile[rayTile];
  __shared__ unsigned hits[binTile][2];
  const unsigned bin=lane/6,component=lane%6;
  for (std::size_t b0=start;b0<range.past;b0+=static_cast<std::size_t>(gridDim.y)*binTile) {
    const bool owns=bin<binTile && b0+bin<nt;
    double sum=owns ? field[(p*nt+b0+bin)*6+component] : 0.;
    for (unsigned first=0;first<count;first+=rayTile) {
      if (lane<2*binTile) hits[lane/2][lane%2]=0;
      if (lane<rayTile && first+lane<count) tile[lane]=rays[p*count+first+lane];
      __syncthreads();
      if (lane<rayTile && first+lane<count) {
        const auto& w=tile[lane].bins;
        const std::size_t begin=w.first>b0 ? w.first : b0;
        const std::size_t end=w.past<b0+binTile ? w.past : b0+binTile;
        for (std::size_t b=begin;b<end;++b)
          atomicOr(&hits[b-b0][lane/32],1u<<(lane%32));
      }
      __syncthreads();
      if (owns) {
        for (unsigned half=0;half<2;++half) {
          unsigned mask=hits[bin][half];
          while (mask) {
            const Ray& r=tile[half*32+__ffs(mask)-1];
            const auto& w=r.bins;
            const double scale=b0+bin==w.first ? w.firstScale :
              (b0+bin+1==w.past ? w.lastScale : w.interiorScale);
            sum+=w.impulse ? r.area[component]/dt : r.area[component]*scale;
            mask&=mask-1;
          }
        }
      }
      __syncthreads();
    }
    if (owns) field[(p*nt+b0+bin)*6+component]=sum;
  }
}

}
struct ScreenAccumulator::Storage {
  Buffer<radiation::Source> sources;
  Buffer<Ray> rays;
  Buffer<Range> ranges;
  Buffer<Edge> edges;
  Buffer<Patch> patches;
  Buffer<unsigned> counters;
  Buffer<double> field;
  std::vector<Edge> hostEdges;
  std::vector<Patch> hostPatches;
  bool resident=false,hostStale=false;

  // Only count the growth of reusable buffers. Check the worst case where
  // every ray needs the extended-precision host clock.
  template<class T>
  static std::size_t extra(const Buffer<T>& buffer,std::size_t count) {
    return count>buffer.capacity() ? (count-buffer.capacity())*sizeof(T) : 0;
  }
  std::size_t extraBytes(std::size_t fieldValues,unsigned np,unsigned ns) const {
    const std::size_t n=static_cast<std::size_t>(np)*ns;
    return extra(field,fieldValues)+extra(ranges,np)+extra(rays,n)+extra(edges,n)+
           extra(patches,n)+extra(sources,ns)+extra(counters,2);
  }
};
ScreenAccumulator::ScreenAccumulator():storage_(new Storage) {}
ScreenAccumulator::~ScreenAccumulator()=default;

void ScreenAccumulator::download(std::vector<double>& field) {
  if (storage_->hostStale) {
    storage_->field.download(field.data(),field.size());
    storage_->hostStale=false;
  }
}

bool ScreenAccumulator::accumulate(const RadiationScreenSpec& spec,
    const std::vector<radiation::Source>& sources,const std::vector<radiation::Clock>& clocks,
    std::vector<double>& field) {
  if (sources.empty()) return true;
  auto& scratch=*storage_;
  constexpr unsigned maxPairs=262144,threads=128;
  const std::size_t pixels=spec.nx*spec.ny;
  const std::size_t pixelValues=spec.nt*6;
  // A staged field slab normally occupies at most 16 MiB or one whole
  // pixel. Keep the same geometry on the resident path to preserve ordering.
  unsigned slab=static_cast<unsigned>(std::min(pixels,std::min<std::size_t>(512,
                                      std::max<std::size_t>(1,2097152/pixelValues))));
  unsigned batch=static_cast<unsigned>(std::min<std::size_t>(sources.size(),maxPairs/slab));
  std::size_t headroom=0;
  if (scratch.extraBytes(field.size(),slab,batch)!=0) {
    // Leave headroom for the solver working set and library/driver allocations.
    headroom=availableDeviceBytes()/2;
  }
  const bool keepResident=scratch.resident || scratch.extraBytes(field.size(),slab,batch)<=headroom ||
    (slab==pixels && scratch.extraBytes(field.size(),1,1)<=headroom);
  while (scratch.extraBytes(keepResident ? field.size() : slab*pixelValues,slab,batch)>headroom) {
    if (batch>1) batch=(batch+1)/2;
    else if (slab>1) slab=(slab+1)/2;
    else return false;
  }
  const std::size_t maxRays=static_cast<std::size_t>(slab)*batch;
  // Reserve the maximum tile before applying its first ray. A concurrent
  // budget reservation can then safely hand the whole batch back to the CPU.
  try {
    scratch.rays.resize(maxRays);
    scratch.edges.resize(maxRays);
    scratch.patches.resize(maxRays);
    scratch.ranges.resize(slab);
    scratch.sources.resize(batch);
    scratch.counters.resize(2);
    scratch.field.resize(keepResident ? field.size() : slab*pixelValues);
  } catch (const std::length_error&) {
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
  if (keepResident && !scratch.resident) {
    scratch.field.upload(field.data(),field.size());
    scratch.resident=true;
  }
  for (std::size_t p0=0;p0<pixels;p0+=slab) {
    const unsigned np=static_cast<unsigned>(std::min<std::size_t>(slab,pixels-p0));
    const std::size_t values=np*pixelValues;
    double* host=field.data()+p0*pixelValues;
    if (!keepResident) scratch.field.upload(host,values);
    double* tileField=scratch.field.data()+(keepResident ? p0*pixelValues : 0);
    for (std::size_t s0=0;s0<sources.size();s0+=batch) {
      const unsigned ns=static_cast<unsigned>(std::min<std::size_t>(sources.size()-s0,batch));
      const unsigned n=ns*np;
      scratch.sources.upload(sources.data()+s0,ns);
      unsigned counters[2]={};
      scratch.counters.upload(counters,2);
      evaluate<<<(n+threads-1)/threads,threads>>>(scratch.sources.data(),ns,spec.nx,p0,np,
        spec.x0,spec.y0,spec.dx,spec.dy,spec.z,spec.timeStep,spec.nt,LDBL_MANT_DIG==64,scratch.rays.data(),
        scratch.edges.data(),scratch.counters.data());
      checkLaunch("evaluate finite radiation rays");
      scratch.counters.download(counters,2);
      if (counters[1]) throw std::domain_error("Finite radiation screen intersects a source midpoint");
      const unsigned edgeCount=counters[0];
      if (edgeCount) {
        scratch.hostEdges.resize(edgeCount);
        scratch.hostPatches.resize(edgeCount);
        scratch.edges.download(scratch.hostEdges.data(),edgeCount);
        for (unsigned j=0;j<edgeCount;++j) {
          const auto& edge=scratch.hostEdges[j];
          scratch.hostPatches[j]={edge.ray,exactBins(clocks[s0+edge.ray%ns],edge,spec.timeStep,spec.nt)};
        }
        scratch.patches.upload(scratch.hostPatches.data(),edgeCount);
        patchEdges<<<(edgeCount+threads-1)/threads,threads>>>(scratch.rays.data(),scratch.patches.data(),edgeCount);
        checkLaunch("apply finite radiation clock weights");
      }
      pixelRanges<<<np,threads>>>(scratch.rays.data(),ns,scratch.ranges.data(),spec.nt);
      checkLaunch("bound occupied arrival bins");
      const unsigned groups=static_cast<unsigned>(std::min<std::size_t>(256,(spec.nt+binTile-1)/binTile));
      accumulateBins<<<dim3(np,groups),6*binTile>>>(scratch.rays.data(),scratch.ranges.data(),
        ns,spec.nt,spec.timeStep,tileField);
      checkLaunch("sum finite radiation by pixel");
      scratch.hostStale=keepResident;
    }
    if (!keepResident) scratch.field.download(host,values);
  }
  return true;
}
} }
