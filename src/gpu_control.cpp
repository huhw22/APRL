#include "gpu_runtime.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace aprl { namespace gpu {
bool enabled() {
  const char* value = std::getenv("APRL_USE_GPU");
  if (!value || std::strcmp(value,"0")==0) return false;
  if (std::strcmp(value,"1")!=0)
    throw std::invalid_argument("APRL_USE_GPU must be 0 or 1");
#ifdef APRL_HAS_GPU
  return true;
#else
  throw std::runtime_error("APRL_USE_GPU=1 requires a HIP or CUDA build");
#endif
}
#ifndef APRL_HAS_GPU
ResourceUsage resourceUsage() { return {}; }
std::size_t availableDeviceBytes() { return 0; }
std::uint64_t launchCount() { return 0; }
std::string configureForRank(int) { return "CPU"; }
#endif
} }
