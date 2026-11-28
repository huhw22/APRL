#include "gpu_runtime.h"
#include "gpu_deposit.h"
#include "gpu_gather.h"
#include "binomial_xz_segment.h"

#if defined(__HIPCC__)
#include <hipcub/device/device_radix_sort.hpp>
namespace radix = hipcub;
#else
#include <cub/device/device_radix_sort.cuh>
namespace radix = cub;
#endif

#include <algorithm>
#include <cstring>
#include <vector>
#include <new>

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

// Interior chords cross at most one plane per axis. The host and device use
// identical normalizations, cut order, and scale as longitudinal_shape::orbitCuts.
APRL_SHAPE_HOST_DEVICE unsigned splitChord(const double* begin,const double* end,double charge,
    DepositGeometry geometry,DepositSegment& segment,double (&cuts)[5]) {
  cuts[0]=0.; cuts[1]=1.;
  unsigned ncuts=2;
  for (int d=0;d<3;++d) {
    const double distance=end[d]-begin[d];
    const double x=(begin[d]-geometry.origin[d])/geometry.spacing[d];
    const double v=distance/geometry.spacing[d];
    segment.start[d]=x; segment.delta[d]=v;
    segment.scale[d]=charge*distance/geometry.volumeTime;
    const double plane=floor(fmin(x,x+v))+1.;
    if (plane<fmax(x,x+v)) {
      const double cut=(plane-x)/v;
      unsigned n=ncuts++;
      while (n && cut<cuts[n-1]) { cuts[n]=cuts[n-1]; --n; }
      cuts[n]=cut;
    }
  }
  return ncuts-1;
}

APRL_SHAPE_HOST_DEVICE DepositSegment interval(DepositSegment segment,const double (&cuts)[5],
                                                unsigned ordinal) {
  segment.first=cuts[ordinal]; segment.last=cuts[ordinal+1];
  if (segment.last<=segment.first) {
    // Multiple planes intersected at the same fraction. Native deposition
    // skips this zero-width interval, including signed-zero contributions.
    for (int d=0;d<3;++d) segment.scale[d]=0.;
  }
  return segment;
}

APRL_SHAPE_HOST_DEVICE DepositSegment fromEndpoints(const double* begin,const double* end,double charge,
                                                     DepositGeometry geometry,unsigned ordinal) {
  DepositSegment segment{};
  double cuts[5];
  splitChord(begin,end,charge,geometry,segment,cuts);
  return interval(segment,cuts,ordinal);
}

constexpr unsigned orbitBlock=128;

// Keep each particle's subsegments consecutive, even for simultaneous plane
// crossings. Only the per-block segment counts are needed by the host tiler.
__global__ void indexOrbitSegments(ResidentOrbits orbits,DepositGeometry geometry,std::size_t first,
                                   unsigned rows,unsigned* offsets,unsigned* blockSizes) {
  __shared__ unsigned counts[orbitBlock];
  const unsigned lane=threadIdx.x;
  const unsigned i=blockIdx.x*orbitBlock+lane;
  unsigned n=0;
  if (i<rows) {
    const auto row=first+i;
    const auto& seed=orbits.seeds[orbits.chords[row].slot];
    const auto& end=orbits.states[(row+1)*orbits.steps-1];
    DepositSegment segment{};
    double cuts[5];
    n=splitChord(seed.x,end.x,seed.charge,geometry,segment,cuts);
  }
  counts[lane]=n;
  __syncthreads();
  if (!lane) {
    unsigned sum=0;
    for (unsigned k=0;k<orbitBlock;++k) {
      const unsigned next=sum+counts[k];
      counts[k]=sum;
      sum=next;
    }
    blockSizes[blockIdx.x]=sum;
  }
  __syncthreads();
  if (i<rows) offsets[i]=counts[lane];
}

__global__ void packOrbitSegments(ResidentOrbits orbits,DepositGeometry geometry,std::size_t first,
    unsigned rows,unsigned firstBlock,unsigned startSegment,const unsigned* offsets,
    const unsigned* blockOffsets,DepositSegment* segments) {
  const unsigned block=firstBlock+blockIdx.x;
  const unsigned i=block*orbitBlock+threadIdx.x;
  if (i>=rows) return;
  const auto row=first+i;
  const auto& seed=orbits.seeds[orbits.chords[row].slot];
  const auto& end=orbits.states[(row+1)*orbits.steps-1];
  DepositSegment segment{};
  double cuts[5];
  const auto count=splitChord(seed.x,end.x,seed.charge,geometry,segment,cuts);
  const auto start=blockOffsets[block]-startSegment+offsets[i];
  for (unsigned n=0;n<count;++n) segments[start+n]=interval(segment,cuts,n);
}

__global__ void restoreResidentSegments(ResidentOrbits orbits,DepositGeometry geometry,
    const unsigned* references,const DepositSegment* external,DepositSegment* segments,unsigned count) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  const unsigned key=references[i];
  if (key&nativeSegmentBit) {
    segments[i]=external[key^nativeSegmentBit];
  } else {
    const unsigned row=key/4;
    const auto& seed=orbits.seeds[orbits.chords[row].slot];
    const auto& last=orbits.states[(static_cast<std::size_t>(row)+1)*orbits.steps-1];
    segments[i]=fromEndpoints(seed.x,last.x,seed.charge,geometry,key%4);
  }
}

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
  Buffer<DepositSegment> segments, external;
  Buffer<unsigned> references, orbitOffsets, blockOffsets;
  std::vector<unsigned> hostReferences;
  Buffer<unsigned> keys, sortedKeys;
  Buffer<double> terms, sortedTerms, devicePatch;
  Buffer<unsigned char> scratch;
  std::vector<double> hostPatch;
};

APRL_SHAPE_HOST_DEVICE double* nativeRow(const DepositComponent& c,unsigned depth,int j,int k) {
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

template<class T>
std::size_t growth(const Buffer<T>& buffer,std::size_t count) {
  return count>buffer.capacity() ? (count-buffer.capacity())*sizeof(T) : 0;
}

// Preflight the whole operation before writing J so a smaller contiguous
// group can start from the same incoming current. Keep headroom for the
// other solver arrays. Cached buffers with sufficient capacity cost nothing.
bool fits(std::size_t bytes) { return !bytes || bytes<=availableDeviceBytes()/2; }

bool prepare(Storage& s,unsigned faces,unsigned count,unsigned denseTile,unsigned bits,std::size_t& sortBytes) {
  const std::size_t pairs=static_cast<std::size_t>(count)*facesPerSegment;
  const std::size_t terms=denseTile ? static_cast<std::size_t>(faces)*denseTile : pairs;
  const std::size_t base=growth(s.devicePatch,faces)+growth(s.segments,count)+growth(s.terms,terms);
  if (denseTile) {
    if (!fits(base)) return false;
  } else {
    const auto arrays=base+growth(s.keys,pairs)+growth(s.sortedKeys,pairs)+growth(s.sortedTerms,pairs);
    if (!fits(arrays)) return false;
    // CUB/hipCUB's sizing call takes the actual pointer types. Supply valid
    // distinct addresses even before the first sort has allocated its arrays.
    s.keys.resize(1); s.sortedKeys.resize(1); s.terms.resize(1); s.sortedTerms.resize(1);
    const auto query=radix::DeviceRadixSort::SortPairs(nullptr,sortBytes,s.keys.data(),s.sortedKeys.data(),
          s.terms.data(),s.sortedTerms.data(),static_cast<int>(pairs),0,bits);
#if defined(__HIPCC__)
    if (query==hipErrorOutOfMemory) { hipGetLastError(); return false; }
#else
    if (query==cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
#endif
    check(query,"size shaped current sort");
    if (!fits(arrays+growth(s.scratch,sortBytes))) return false;
    s.keys.resize(pairs); s.sortedKeys.resize(pairs); s.sortedTerms.resize(pairs);
    s.scratch.resize(sortBytes);
  }
  s.terms.resize(terms);
  s.devicePatch.resize(faces);
  s.segments.resize(count);
  return true;
}

// A tiny residual group may not have room for the minimum GPU radix
// scratch. Use the same cell-integral and native face ordering on the host.
struct NativeFaceAdd {
  const DepositGrid& grid;
  const double* scale;
  const DepositComponent* current;
  unsigned depth;

  APRL_SHAPE_HOST_DEVICE void operator()(unsigned a,long long i,long long j,long long k,double weight) {
    const Patch& p=grid.components[a];
    if (scale[a]==0. || i<p.x || i-p.x>=p.width || j<p.y || j-p.y>=p.height ||
        k<p.z || k-p.z>=p.planes) return;
    nativeRow(current[a],depth,static_cast<int>(j),static_cast<int>(k))[i]+=scale[a]*weight;
  }
};

void depositOnHost(const DepositGrid& grid,const DepositSegment* segments,std::size_t count,
                   const DepositComponent (&current)[3],unsigned depth) {
  for (std::size_t n=0;n<count;++n) {
    const auto& segment=segments[n];
    NativeFaceAdd add={grid,segment.scale,current,depth};
    longitudinal_shape::binomialXZSegment(grid,segment.start,segment.delta,segment.first,segment.last,add);
  }
}

// Mixed batches preserve the original particle/segment order. On a tight
// budget the caller can rebuild the same ordered records using the host copy
// of the accepted trajectory, before changing any mesh current.
bool uploadResident(Storage& s,const DepositSegment* segments,const ResidentDeposit& r,
                    const unsigned* references,unsigned count,std::size_t hits) {
  const std::size_t exceptions=count-hits;
  if (!fits(growth(s.references,count)+growth(s.external,exceptions))) return false;
  try { s.references.resize(count); s.external.resize(exceptions); }
  catch (const std::length_error&) { return false; }
  catch (const std::bad_alloc&) { return false; }
  s.hostReferences.resize(count);
  unsigned firstNative=0, copied=0;
  for (unsigned i=0;i<count;++i) {
    const unsigned key=references[i];
    if (key&nativeSegmentBit) {
      if (!copied) firstNative=key^nativeSegmentBit;
      s.hostReferences[i]=nativeSegmentBit|copied++;
    } else {
      s.hostReferences[i]=4*r.chords[key/4].row+key%4;
    }
  }
  s.references.upload(s.hostReferences.data(),count);
  if (exceptions) s.external.upload(segments+firstNative,exceptions);
  restoreResidentSegments<<<(count+127)/128,128>>>(r.orbits,r.geometry,s.references.data(),
      s.external.data(),s.segments.data(),count);
  checkLaunch("rebuild ordered current segments from resident trial endpoints");
  return true;
}

void rebuildOnHost(const DepositSegment* segments,const ResidentDeposit& r,
                   const unsigned* refs,std::size_t count,std::vector<DepositSegment>& out) {
  out.resize(count);
  for (std::size_t i=0;i<count;++i) {
    if (refs[i]&nativeSegmentBit) out[i]=segments[refs[i]^nativeSegmentBit];
    else {
      const unsigned key=refs[i];
      const auto& chord=r.chords[key/4];
      out[i]=fromEndpoints(chord.begin,chord.end,chord.charge,r.geometry,key%4);
    }
  }
}

bool makePatch(DepositGrid& grid,int nx,int ny,const int (&minCell)[3],const int (&maxCell)[3],
               const DepositComponent (&current)[3],unsigned depth,bool lower,bool upper) {
  grid={}; grid.nx=nx; grid.ny=ny;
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
      return false;
    }
    p.offset=grid.discard;
    grid.discard+=static_cast<unsigned>(plane)*p.planes;
  }
  return true;
}

void foldSegments(Storage& s,const DepositGrid& grid,unsigned count,unsigned denseTile,unsigned bits,
                  std::size_t sortBytes) {
  const unsigned pairs=count*facesPerSegment;
  constexpr unsigned threads=128;
  if (denseTile) {
    for (unsigned first=0;first<count;first+=denseTile) {
      const unsigned n=std::min(denseTile,count-first);
      const unsigned terms=grid.discard*n;
      clearDense<<<std::min(2048u,(terms+threads-1)/threads),threads>>>(s.terms.data(),terms);
      checkLaunch("initialize dense shaped current terms");
      emitContributions<true><<<(n+threads-1)/threads,threads>>>(
          grid,s.segments.data()+first,n,nullptr,s.terms.data());
      checkLaunch("emit dense shaped current contributions");
      foldDense<<<grid.discard,foldThreads>>>(s.terms.data(),n,s.devicePatch.data());
      checkLaunch("sum dense shaped current contributions");
    }
  } else {
    emitContributions<false><<<(count+threads-1)/threads,threads>>>(
        grid,s.segments.data(),count,s.keys.data(),s.terms.data());
    checkLaunch("emit shaped current contributions");

    // A stable radix sort retains particle, chord and subsegment order at each
    // face. Start each sequential sum with its original native current.
    check(radix::DeviceRadixSort::SortPairs(s.scratch.data(),sortBytes,s.keys.data(),s.sortedKeys.data(),
          s.terms.data(),s.sortedTerms.data(),static_cast<int>(pairs),0,bits),
          "sort shaped current by face");
    foldCurrent<<<(pairs+threads-1)/threads,threads>>>(s.sortedKeys.data(),s.sortedTerms.data(),
        pairs,grid.discard,s.devicePatch.data());
    checkLaunch("sum ordered shaped current contributions");
  }
}

Storage& depositStorage() {
  static thread_local Storage storage;
  return storage;
}

std::size_t run(Storage& s,const DepositSegment* segments,std::size_t count,
         const DepositComponent (&current)[3],int nx,int ny,
         unsigned depth,bool lower,bool upper,const ResidentDeposit* resident, const unsigned* refs) {
  int minCell[3],maxCell[3];
  std::size_t hits=0;
  for (std::size_t i=0;i<count;++i) {
    const int* lo;
    const int* hi;
    if (resident && !(refs[i]&nativeSegmentBit)) {
      const auto& chord=resident->chords[refs[i]/4];
      lo=chord.low; hi=chord.high; ++hits;
    } else {
      const auto n=resident ? (refs[i]^nativeSegmentBit) : i;
      lo=hi=segments[n].cell;
    }
    for (int d=0;d<3;++d) {
      minCell[d]=i ? std::min(minCell[d],lo[d]) : lo[d];
      maxCell[d]=i ? std::max(maxCell[d],hi[d]) : hi[d];
    }
  }
  const auto split=[&]() {
    const auto half=count/2;
    const auto first=run(s,segments,half,current,nx,ny,depth,lower,upper,resident,refs);
    return first+run(s,resident?segments:segments+half,count-half,current,nx,ny,depth,lower,upper,resident,
                     resident?refs+half:nullptr);
  };

  DepositGrid grid;
  if (!makePatch(grid,nx,ny,minCell,maxCell,current,depth,lower,upper)) return split();
  if (!grid.discard) return 0;

  // A compact patch stays dense independently of the number of trajectories.
  // Equal-sized tiles bound the contributions table and leave one device
  // current patch live throughout the original, ordered segment batch.
  unsigned denseTile=0;
  if (grid.discard<=384 && count>=128) {
    constexpr unsigned maxDenseTerms=8*1024*1024;
    const unsigned limit=maxDenseTerms/grid.discard;
    const unsigned tiles=(static_cast<unsigned>(count)+limit-1)/limit;
    denseTile=(static_cast<unsigned>(count)+tiles-1)/tiles;
  }
  unsigned bits=0;
  for (unsigned k=grid.discard;k;k>>=1) ++bits;
  std::size_t sortBytes=0;
  bool ready=false;
  for (;;) {
    try {
      ready=prepare(s,grid.discard,static_cast<unsigned>(count),denseTile,bits,sortBytes);
    } catch (const std::length_error&) {
      // Another thread may have reserved its buffers since the budget check.
    } catch (const std::bad_alloc&) {
      // Recoverable device allocation failure before the first contribution.
    }
    if (ready || denseTile<=128) break;
    denseTile=(denseTile+1)/2;
  }
  if (!ready && count>64) return split();
  if (ready) {
    s.hostPatch.resize(grid.discard);
    transferRows(grid,current,depth,s.hostPatch.data(),false);
    s.devicePatch.upload(s.hostPatch.data(),s.hostPatch.size());
  }
  std::vector<DepositSegment> fallback;
  std::size_t reused=0;
  if (hits && ready && uploadResident(s,segments,*resident,refs,static_cast<unsigned>(count),hits)) {
    reused=hits;
  } else {
    if (hits) {
      rebuildOnHost(segments,*resident,refs,count,fallback);
      segments=fallback.data();
    } else if (resident) {
      // This contiguous slice of the ordered batch contains only host records.
      segments+=(refs[0]^nativeSegmentBit);
    }
    if (!ready) {
      depositOnHost(grid,segments,count,current,depth);
      return 0;
    }
    s.segments.upload(segments,count);
  }
  foldSegments(s,grid,static_cast<unsigned>(count),denseTile,bits,sortBytes);
  s.devicePatch.download(s.hostPatch.data(),s.hostPatch.size());
  transferRows(grid,current,depth,s.hostPatch.data(),true);
  return reused;
}

} // namespace

bool replayInteriorCurrent(const InteriorCurrentSnapshot& snapshot,
                           const DepositComponent (&current)[3],int nx,int ny) {
  if (snapshot.outgoing.empty()) return false;
  DepositGrid grid;
  if (!makePatch(grid,nx,ny,snapshot.low,snapshot.high,current,0,false,false) ||
      grid.discard!=snapshot.outgoing.size() || grid.discard!=snapshot.incoming.size()) return false;
  // Trial and commit can have earlier contributions, including inlet sources.
  // All three components must match before the first output row is replaced.
  for (unsigned a=0;a<3;++a) {
    const Patch& p=grid.components[a];
    std::size_t offset=p.offset;
    for (int k=0;k<p.planes;++k) for (int j=0;j<p.height;++j) {
      const auto* row=nativeRow(current[a],0,p.y+j,p.z+k)+p.x;
      if (std::memcmp(row,snapshot.incoming.data()+offset,p.width*sizeof(double))) return false;
      offset+=p.width;
    }
  }
  for (unsigned a=0;a<3;++a) {
    const Patch& p=grid.components[a];
    std::size_t offset=p.offset;
    for (int k=0;k<p.planes;++k) for (int j=0;j<p.height;++j) {
      auto* row=nativeRow(current[a],0,p.y+j,p.z+k)+p.x;
      std::copy_n(snapshot.outgoing.data()+offset,p.width,row);
      offset+=p.width;
    }
  }
  return true;
}

bool depositOrbitBatch(const ResidentOrbits& orbits,std::size_t first,std::size_t count,
                       const DepositGeometry& geometry,const int (&low)[3],const int (&high)[3],
                       const DepositComponent (&current)[3],int nx,int ny,std::size_t& segments,
                       InteriorCurrentSnapshot* snapshot) {
  if (snapshot) snapshot->outgoing.clear();
  if (!count || first>=orbits.count || count>orbits.count-first ||
      count>std::numeric_limits<unsigned>::max()/4) return false;
  DepositGrid grid;
  if (!makePatch(grid,nx,ny,low,high,current,0,false,false) || !grid.discard) return false;
  auto& s=depositStorage();
  const unsigned rows=static_cast<unsigned>(count), blocks=(rows+orbitBlock-1)/orbitBlock;
  if (!fits(growth(s.orbitOffsets,rows)+growth(s.blockOffsets,blocks))) return false;
  try { s.orbitOffsets.resize(rows); s.blockOffsets.resize(blocks); }
  catch (const std::length_error&) { return false; }
  catch (const std::bad_alloc&) { return false; }
  indexOrbitSegments<<<blocks,orbitBlock>>>(orbits,geometry,first,rows,s.orbitOffsets.data(),
                                           s.blockOffsets.data());
  checkLaunch("index resident trajectory segments in particle order");
  std::vector<unsigned> offsets(blocks+1);
  s.blockOffsets.download(offsets.data()+1,blocks);
  for (unsigned b=0;b<blocks;++b) offsets[b+1]+=offsets[b];
  s.blockOffsets.upload(offsets.data(),blocks);

  unsigned capacity=std::min<unsigned>(maximumDepositBatch,offsets.back()),bits=0;
  for (unsigned k=grid.discard;k;k>>=1) ++bits;
  unsigned dense=0;
  std::size_t sortBytes=0;
  // Reserve enough for the largest tile before mutating J. Subsequent tiles
  // reuse this one current patch and their boundaries preserve face sum order.
  for (;;) {
    dense=grid.discard<=384 ? std::min(capacity,8u*1024*1024/grid.discard) : 0;
    bool ready=false;
    try { ready=prepare(s,grid.discard,capacity,dense,bits,sortBytes); }
    catch (const std::length_error&) {}
    catch (const std::bad_alloc&) {}
    if (ready) break;
    if (capacity<=4*orbitBlock) return false;
    capacity=std::max(4*orbitBlock,capacity/2);
  }
  s.hostPatch.resize(grid.discard);
  transferRows(grid,current,0,s.hostPatch.data(),false);
  // Only preserve compact patches, using at most one MiB for both images.
  if (snapshot && grid.discard<=count && grid.discard<=65536) {
    snapshot->incoming=s.hostPatch;
    std::copy_n(low,3,snapshot->low);
    std::copy_n(high,3,snapshot->high);
  } else snapshot=nullptr;
  s.devicePatch.upload(s.hostPatch.data(),s.hostPatch.size());
  for (unsigned begin=0;begin<blocks;) {
    unsigned end=begin+1;
    while (end<blocks && offsets[end+1]-offsets[begin]<=capacity) ++end;
    const unsigned n=offsets[end]-offsets[begin];
    packOrbitSegments<<<end-begin,orbitBlock>>>(orbits,geometry,first,rows,begin,offsets[begin],
                      s.orbitOffsets.data(),s.blockOffsets.data(),s.segments.data());
    checkLaunch("prepare ordered interior current directly from device orbits");
    foldSegments(s,grid,n,dense,bits,sortBytes);
    begin=end;
  }
  s.devicePatch.download(s.hostPatch.data(),s.hostPatch.size());
  transferRows(grid,current,0,s.hostPatch.data(),true);
  if (snapshot) snapshot->outgoing=s.hostPatch;
  segments=offsets.back();
  return true;
}

std::size_t depositBinomialXZ(const DepositSegment* segments,std::size_t count,
                       const DepositComponent (&current)[3],int nx,int ny,
                       unsigned depth,bool lower,bool upper,const ResidentDeposit* resident) {
  auto& storage=depositStorage();
  std::size_t reused=0;
  const unsigned* refs=resident?resident->references:nullptr;
  while (count) {
    const auto chunk=std::min(count,maximumDepositBatch);
    reused+=run(storage,segments,chunk,current,nx,ny,depth,lower,upper,resident,refs);
    if (resident) refs+=chunk;
    else segments+=chunk;
    count-=chunk;
  }
  return reused;
}
} }
