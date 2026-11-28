#include "gpu_runtime.h"

#include <atomic>
#include <stdexcept>

namespace aprl { namespace gpu {
namespace {
std::atomic<std::uint64_t> launches(0);
}
std::uint64_t launchCount() { return launches.load(std::memory_order_relaxed); }

void checkLaunch(const char* operation) {
#if defined(__HIPCC__)
  check(hipGetLastError(),operation);
#else
  check(cudaGetLastError(),operation);
#endif
  launches.fetch_add(1,std::memory_order_relaxed);
}

std::string configureForRank(int nodeRank) {
  int count=0;
#if defined(__HIPCC__)
  check(hipGetDeviceCount(&count),"enumerate HIP devices");
#else
  check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
#endif
  if (count<=0) throw std::runtime_error("APRL_USE_GPU=1 but no visible accelerator");
  const int device=nodeRank%count;
#if defined(__HIPCC__)
  check(hipSetDevice(device),"select HIP device");
  hipDeviceProp_t properties{};
  check(hipGetDeviceProperties(&properties,device),"get HIP device properties");
  const char* backend="HIP";
#else
  check(cudaSetDevice(device),"select CUDA device");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties,device),"get CUDA device properties");
  const char* backend="CUDA";
#endif
  return std::string(backend)+" device "+std::to_string(device)+" ("+properties.name+")";
}
} }
