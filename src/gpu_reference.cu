#include "gpu_reference.h"
#include "gpu_runtime.h"

#include <algorithm>
#include <cmath>
#include <new>

namespace aprl { namespace gpu {
namespace {

__device__ double coulombTerm(ReferencePoint point, double x, double y, double z, double q)
{
  const double dx=point.x-x, dy=point.y-y, dz=point.z-z;
  return q/sqrt(dx*dx+dy*dy+dz*dz);
}

__global__ void coulombPotential(const double* x, const double* y,
    const double* z, const double* q, std::size_t sourceCount,
    const ReferencePoint* targets, std::size_t count, double* result)
{
  const std::size_t first=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const std::size_t stride=std::size_t(gridDim.x)*blockDim.x;
  for (std::size_t i=first; i<count; i+=stride) {
    const ReferencePoint point=targets[i];
    double sum=0.;
    for (std::size_t s=0; s<sourceCount; ++s)
      sum+=coulombTerm(point,x[s],y[s],z[s],q[s]);
    result[i]=sum;
  }
}

// A small wall table can have hundreds of targets but over a million sources.
// Generate its expensive square roots/divisions in parallel along both axes.
__global__ void coulombTerms(const double* x, const double* y, const double* z,
    const double* q, const ReferencePoint* targets, unsigned targetCount,
    unsigned pairs, double* terms)
{
  for (unsigned pair=blockIdx.x*blockDim.x+threadIdx.x; pair<pairs;
       pair+=gridDim.x*blockDim.x) {
    const unsigned source=pair/targetCount;
    const unsigned target=pair-source*targetCount;
    terms[pair]=coulombTerm(targets[target],x[source],y[source],z[source],q[source]);
  }
}

constexpr unsigned sumTargets=8;
constexpr unsigned sumSources=128;

__global__ void addOrderedTerms(const double* terms, unsigned targetCount,
    unsigned sourceCount, bool firstTile, double* result)
{
  // All lanes bring source-major rows into shared memory. One lane per
  // target then adds its column in exactly the direct kernel's source order.
  __shared__ double rows[sumSources][sumTargets];
  const unsigned firstTarget=blockIdx.x*sumTargets;
  const unsigned target=firstTarget+threadIdx.x;
  const bool owner=threadIdx.x<sumTargets && target<targetCount;
  double sum=0.;
  if (owner && !firstTile) sum=result[target];
  for (unsigned begin=0; begin<sourceCount; begin+=sumSources) {
    const unsigned remaining=sourceCount-begin;
    const unsigned chunk=remaining<sumSources ? remaining : sumSources;
    for (unsigned i=threadIdx.x; i<chunk*sumTargets; i+=blockDim.x) {
      const unsigned row=i/sumTargets, col=i%sumTargets;
      if (firstTarget+col<targetCount)
        rows[row][col]=terms[(begin+row)*targetCount+firstTarget+col];
    }
    __syncthreads();
    if (owner)
      for (unsigned row=0; row<chunk; ++row) sum+=rows[row][threadIdx.x];
    __syncthreads();
  }
  if (owner) result[target]=sum;
}

} // namespace

struct ReferencePotentials::Storage {
  Buffer<double> x, y, z, q, result, terms;
  Buffer<ReferencePoint> targets;
  std::size_t sourceCount=0;

  void prepareTargets(std::size_t count) {
    // Later batches may need a larger target table. Its mandatory storage
    // takes precedence over an optional terms tile cached by this instance.
    try {
      targets.resize(count);
      result.resize(count);
      return;
    } catch (const std::length_error&) {
      if (!terms.capacity()) throw;
    } catch (const std::bad_alloc&) {
      if (!terms.capacity()) throw;
    }
    terms.clear();
    targets.resize(count);
    result.resize(count);
  }

  unsigned reserveTerms(unsigned columns) {
    constexpr unsigned maxPairs=32*1024*1024/sizeof(double);
    const unsigned rows=static_cast<unsigned>(std::min<std::size_t>(sourceCount,maxPairs/columns));
    const unsigned requested=rows*columns;
    if (requested<=terms.capacity()) return requested;
    const auto cached=static_cast<unsigned>(terms.capacity());
    const auto growth=std::min<std::size_t>(requested-cached,availableDeviceBytes()/sizeof(double));
    const auto capacity=cached+static_cast<unsigned>(growth);
    if (capacity<columns) return 0;
    try {
      terms.resize(capacity);
    } catch (const std::length_error&) {
      return 0;
    } catch (const std::bad_alloc&) {
      return 0;
    }
    return capacity;
  }
};

ReferencePotentials::ReferencePotentials() : storage_(new Storage) {}
ReferencePotentials::~ReferencePotentials()=default;

std::unique_ptr<ReferencePotentials> ReferencePotentials::create(
    const double* x, const double* y, const double* z, const double* q,
    std::size_t sourceCount)
{
  if (!enabled()) return std::unique_ptr<ReferencePotentials>();
  std::unique_ptr<ReferencePotentials> context(new ReferencePotentials);
  Storage& s=*context->storage_;
  s.sourceCount=sourceCount;
  s.x.upload(x,sourceCount);
  s.y.upload(y,sourceCount);
  s.z.upload(z,sourceCount);
  s.q.upload(q,sourceCount);
  return context;
}

void ReferencePotentials::evaluate(const ReferencePoint* targets,
    std::size_t count, double* result)
{
  if (count==0) return;
  Storage& s=*storage_;
  s.prepareTargets(count);
  s.targets.upload(targets,count);
  const unsigned threads=128;
  const unsigned targetTile=static_cast<unsigned>(std::min<std::size_t>(512,count));
  const unsigned maxTerms=(s.sourceCount>=8192 && count<32768) ? s.reserveTerms(targetTile) : 0;
  if (!maxTerms) {
    const unsigned blocks=static_cast<unsigned>(
      std::min<std::size_t>(1+(count-1)/threads,65535));
    coulombPotential<<<blocks,threads>>>(s.x.data(),s.y.data(),s.z.data(),s.q.data(),
        s.sourceCount,s.targets.data(),count,s.result.data());
    checkLaunch("open transverse Coulomb potential");
  } else {
    for (std::size_t first=0; first<count;) {
      const unsigned n=static_cast<unsigned>(std::min<std::size_t>(targetTile,count-first));
      const unsigned sourceLimit=maxTerms/n;
      const unsigned sumBlocks=(n+sumTargets-1)/sumTargets;
      for (std::size_t source=0; source<s.sourceCount;) {
        const unsigned sources=static_cast<unsigned>(std::min<std::size_t>(
              sourceLimit,s.sourceCount-source));
        const unsigned pairs=n*sources;
        const unsigned termBlocks=(pairs+threads-1)/threads;
        coulombTerms<<<termBlocks,threads>>>(s.x.data()+source,s.y.data()+source,
            s.z.data()+source,s.q.data()+source,s.targets.data()+first,n,pairs,s.terms.data());
        checkLaunch("open transverse Coulomb terms");
        addOrderedTerms<<<sumBlocks,threads>>>(s.terms.data(),n,sources,source==0,
                                              s.result.data()+first);
        checkLaunch("ordered open transverse Coulomb sum");
        source+=sources;
      }
      first+=n;
    }
  }
  s.result.download(result,count);
}

}} // namespace aprl::gpu
