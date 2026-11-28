#include "gpu_reference.h"
#include "gpu_runtime.h"

#include <algorithm>
#include <cmath>

namespace aprl { namespace gpu {
namespace {

__global__ void coulombPotential(const double* x, const double* y,
    const double* z, const double* q, std::size_t sourceCount,
    const ReferencePoint* targets, std::size_t count, double* result)
{
  const std::size_t first=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const std::size_t stride=std::size_t(gridDim.x)*blockDim.x;
  for (std::size_t i=first; i<count; i+=stride) {
    const ReferencePoint point=targets[i];
    double sum=0.;
    for (std::size_t s=0; s<sourceCount; ++s) {
      const double dx=point.x-x[s], dy=point.y-y[s], dz=point.z-z[s];
      sum+=q[s]/sqrt(dx*dx+dy*dy+dz*dz);
    }
    result[i]=sum;
  }
}

} // namespace

struct ReferencePotentials::Storage {
  Buffer<double> x, y, z, q, result;
  Buffer<ReferencePoint> targets;
  std::size_t sourceCount=0;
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
  s.targets.upload(targets,count);
  s.result.resize(count);
  const unsigned threads=128;
  const unsigned blocks=static_cast<unsigned>(
    std::min<std::size_t>(1+(count-1)/threads,65535));
  coulombPotential<<<blocks,threads>>>(s.x.data(),s.y.data(),s.z.data(),s.q.data(),
      s.sourceCount,s.targets.data(),count,s.result.data());
  checkLaunch("open transverse Coulomb potential");
  s.result.download(result,count);
}

}} // namespace aprl::gpu
