#include "gpu_runtime.h"
#include "gpu_deposit.h"
#include "binomial_xz_segment.h"

#if defined(__HIPCC__)
#include <hipcub/device/device_radix_sort.hpp>
namespace radix = hipcub;
#else
#include <cub/device/device_radix_sort.cuh>
namespace radix = cub;
#endif

#include <algorithm>
#include <vector>

namespace aprl { namespace gpu {
namespace {

constexpr int facesPerSegment = 24 + 16 + 24;

struct Patch {
  int x, y, z, width, height, planes;
  unsigned offset;
};

struct DepositGrid {
  int nx, ny;
  Patch components[3];
  unsigned discard;
};

template<bool Dense>
struct Emit {
  const DepositGrid& grid;
  const double* scale;
  unsigned* keys;
  double* terms;
  int position;
  unsigned segment, count;

  APRL_SHAPE_HOST_DEVICE void operator()(unsigned a, long long i, long long j,
                                         long long k, double weight) {
    const Patch& p=grid.components[a];
    const long long x=i-p.x, y=j-p.y, z=k-p.z;
    unsigned key=grid.discard;
    if (scale[a]!=0. && x>=0 && x<p.width && y>=0 && y<p.height &&
        z>=0 && z<p.planes)
      key=p.offset+static_cast<unsigned>((z*p.height+y)*p.width+x);
    if (Dense) {
      if (key!=grid.discard) terms[static_cast<std::size_t>(key)*count+segment]=scale[a]*weight;
    } else {
      keys[position]=key;
      terms[position]=scale[a]*weight;
      ++position;
    }
  }
};

template<bool Dense>
__global__ void emitContributions(DepositGrid grid, const DepositSegment* segments,
                                  unsigned count, unsigned* keys, double* terms) {
  const unsigned s=blockDim.x*blockIdx.x+threadIdx.x;
  if (s>=count) return;
  const auto& segment=segments[s];
  Emit<Dense> emit={grid,segment.scale,keys,terms,static_cast<int>(s*facesPerSegment),s,count};
  longitudinal_shape::binomialXZSegment(grid,segment.start,segment.delta,
                                       segment.first,segment.last,emit);
}

__global__ void foldCurrent(const unsigned* keys,const double* terms,unsigned n,
                            unsigned discard,double* current) {
  const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i>=n) return;
  const unsigned key=keys[i];
  if (key==discard || (i && keys[i-1]==key)) return;
  double sum=current[key];
  unsigned j=i;
  do { sum+=terms[j++]; } while (j<n && keys[j]==key);
  current[key]=sum;
}

// With a dense, physically compact bunch it is cheaper to index terms by
// (native face, orbit order) directly. Each segment visits a given face once.
__global__ void clearDense(double* values,unsigned n) {
  for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
    values[i]=-0.; // x + (-0) preserves x, including the sign of either zero.
}

constexpr unsigned foldThreads=128;
__global__ void foldDense(const double* terms,unsigned count,double* current) {
  __shared__ double tile[foldThreads];
  const unsigned key=blockIdx.x;
  const unsigned lane=threadIdx.x;
  const double* row=terms+static_cast<std::size_t>(key)*count;
  double sum=0.;
  if (!lane) sum=current[key];
  for (unsigned begin=0;begin<count;begin+=foldThreads) {
    const unsigned left=count-begin;
    if (lane<left) tile[lane]=row[begin+lane];
    __syncthreads();
    if (!lane) {
      const unsigned length=left<foldThreads?left:foldThreads;
      for (unsigned i=0;i<length;++i) sum+=tile[i];
    }
    __syncthreads();
  }
  if (!lane) current[key]=sum;
}

struct Storage {
  Buffer<DepositSegment> segments;
  Buffer<unsigned> keys, sortedKeys;
  Buffer<double> terms, sortedTerms, devicePatch;
  Buffer<unsigned char> scratch;
  std::vector<double> hostPatch;
};

double* nativeRow(const DepositComponent& c,unsigned depth,int j,int k) {
  double* base=c.local;
  if (k<0) { base=c.lower; k+=static_cast<int>(depth); }
  else if (k>=c.nz) { base=c.upper; k-=c.nz; }
  return base+(static_cast<std::size_t>(k)*c.ny+j)*c.nx;
}

void transferRows(const DepositGrid& grid,const DepositComponent (&current)[3],
                  unsigned depth,double* packed,bool writeBack) {
  for (unsigned a=0;a<3;++a) {
    const Patch& p=grid.components[a];
    if (!p.width || !p.height || !p.planes) continue;
    double* row=packed+p.offset;
    for (int k=0;k<p.planes;++k) for (int j=0;j<p.height;++j) {
      double* native=nativeRow(current[a],depth,p.y+j,p.z+k)+p.x;
      if (writeBack) std::copy_n(row,p.width,native);
      else std::copy_n(native,p.width,row);
      row+=p.width;
    }
  }
}

void run(Storage& s,const DepositSegment* segments,std::size_t count,
         const DepositComponent (&current)[3],int nx,int ny,
         unsigned depth,bool lower,bool upper) {
  int minCell[3],maxCell[3];
  std::copy_n(segments[0].cell,3,minCell);
  std::copy_n(minCell,3,maxCell);
  for (std::size_t i=1;i<count;++i)
    for (int d=0;d<3;++d) {
      minCell[d]=std::min(minCell[d],segments[i].cell[d]);
      maxCell[d]=std::max(maxCell[d],segments[i].cell[d]);
    }

  DepositGrid grid={}; grid.nx=nx; grid.ny=ny;
  // Split widely separated particle clouds before allocating their bounding box.
  constexpr unsigned maximumPatch=4*1024*1024;
  for (int a=0;a<3;++a) {
    const auto& c=current[a];
    Patch& p=grid.components[a];
    p.x=std::max(0,minCell[0]-1);
    p.y=std::max(0,minCell[1]);
    p.z=std::max(lower?-static_cast<int>(depth):0,minCell[2]-1);
    p.width=std::max(0,std::min(c.nx,maxCell[0]+(a==0?2:3))-p.x);
    p.height=std::max(0,std::min(c.ny,maxCell[1]+(a==1?1:2))-p.y);
    p.planes=std::max(0,std::min(c.nz+(upper?static_cast<int>(depth):0),
                                  maxCell[2]+(a==2?2:3))-p.z);
    const std::size_t plane=static_cast<std::size_t>(p.width)*p.height;
    if (p.planes && plane>(maximumPatch-grid.discard)/static_cast<unsigned>(p.planes)) {
      const auto half=count/2;
      run(s,segments,half,current,nx,ny,depth,lower,upper);
      run(s,segments+half,count-half,current,nx,ny,depth,lower,upper);
      return;
    }
    p.offset=grid.discard;
    grid.discard+=static_cast<unsigned>(plane)*p.planes;
  }
  if (!grid.discard) return;

  s.hostPatch.resize(grid.discard);
  transferRows(grid,current,depth,s.hostPatch.data(),false);
  s.devicePatch.upload(s.hostPatch.data(),s.hostPatch.size());
  s.segments.upload(segments,count);
  const unsigned pairs=static_cast<unsigned>(count)*facesPerSegment;
  constexpr unsigned threads=128;
  const std::size_t denseTerms=static_cast<std::size_t>(grid.discard)*count;
  // Limit the dense table to 64 MiB. Longer or more diffuse patches use the
  // stable sparse sort, whose workspace scales only with segment count.
  if (grid.discard<=384 && denseTerms<=8*1024*1024 && count>=128) {
    s.terms.resize(denseTerms);
    clearDense<<<std::min<std::size_t>(2048,(denseTerms+threads-1)/threads),threads>>>(
        s.terms.data(),static_cast<unsigned>(denseTerms));
    checkLaunch("initialize dense shaped current terms");
    emitContributions<true><<<(count+threads-1)/threads,threads>>>(
        grid,s.segments.data(),count,nullptr,s.terms.data());
    checkLaunch("emit dense shaped current contributions");
    foldDense<<<grid.discard,foldThreads>>>(s.terms.data(),count,s.devicePatch.data());
    checkLaunch("sum dense shaped current contributions");
  } else {
    s.keys.resize(pairs); s.sortedKeys.resize(pairs);
    s.terms.resize(pairs); s.sortedTerms.resize(pairs);
    emitContributions<false><<<(count+threads-1)/threads,threads>>>(
        grid,s.segments.data(),count,s.keys.data(),s.terms.data());
    checkLaunch("emit shaped current contributions");

    // A stable radix sort retains particle, chord and subsegment order at each
    // face. Start each sequential sum with its original native current.
    unsigned bits=0;
    for (unsigned k=grid.discard;k;k>>=1) ++bits;
    std::size_t bytes=0;
    check(radix::DeviceRadixSort::SortPairs(nullptr,bytes,s.keys.data(),s.sortedKeys.data(),
          s.terms.data(),s.sortedTerms.data(),static_cast<int>(pairs),0,bits),
          "size shaped current sort");
    s.scratch.resize(bytes);
    check(radix::DeviceRadixSort::SortPairs(s.scratch.data(),bytes,s.keys.data(),s.sortedKeys.data(),
          s.terms.data(),s.sortedTerms.data(),static_cast<int>(pairs),0,bits),
          "sort shaped current by face");
    foldCurrent<<<(pairs+threads-1)/threads,threads>>>(s.sortedKeys.data(),s.sortedTerms.data(),
        pairs,grid.discard,s.devicePatch.data());
    checkLaunch("sum ordered shaped current contributions");
  }
  s.devicePatch.download(s.hostPatch.data(),s.hostPatch.size());
  transferRows(grid,current,depth,s.hostPatch.data(),true);
}

} // namespace

void depositBinomialXZ(const DepositSegment* segments,std::size_t count,
                       const DepositComponent (&current)[3],int nx,int ny,
                       unsigned depth,bool lower,bool upper) {
  static thread_local Storage storage;
  while (count) {
    const auto chunk=std::min(count,maximumDepositBatch);
    run(storage,segments,chunk,current,nx,ny,depth,lower,upper);
    segments+=chunk;
    count-=chunk;
  }
}
} }
