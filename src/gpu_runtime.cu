#include "gpu_runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>

namespace aprl { namespace gpu {
namespace {
std::atomic<std::uint64_t> launches(0);
std::mutex allocationMutex;
std::size_t allocated=0,peakAllocated=0;
std::atomic<std::uint64_t> uploads(0),downloads(0),uploadBytes(0),downloadBytes(0);
constexpr std::size_t mib=1024*1024;
struct DeviceOutOfMemory final : std::bad_alloc {
  const char* what() const noexcept override { return "Insufficient device memory for GPU array"; }
};

std::size_t readLimit() {
  const char* value=std::getenv("APRL_GPU_MEMORY_LIMIT_MIB");
  if (!value) return std::numeric_limits<std::size_t>::max();
  const auto maxMiB=std::numeric_limits<std::size_t>::max()/mib;
  std::size_t limit=0;
  for (const char* c=value; *c; ++c) {
    if (*c<'0' || *c>'9' || limit>(maxMiB-static_cast<unsigned>(*c-'0'))/10)
      throw std::invalid_argument("APRL_GPU_MEMORY_LIMIT_MIB requires a positive whole number of MiB");
    limit=10*limit+static_cast<unsigned>(*c-'0');
  }
  if (!limit) throw std::invalid_argument("APRL_GPU_MEMORY_LIMIT_MIB must be positive");
  return limit*mib;
}
std::size_t allocationLimit() {
  static const std::size_t limit=readLimit();
  return limit;
}
void requireRoom(std::size_t used,std::size_t bytes) {
  const auto limit=allocationLimit();
  if (bytes>limit-used)
    throw std::length_error("GPU array allocation exceeds APRL_GPU_MEMORY_LIMIT_MIB: request="+
      std::to_string(bytes)+" bytes, other_arrays="+std::to_string(used)+
      " bytes, limit="+std::to_string(limit)+" bytes per MPI rank");
}
void deviceMemory(std::size_t& free,std::size_t& total) {
#if defined(__HIPCC__)
  check(hipMemGetInfo(&free,&total),"query HIP memory");
#else
  check(cudaMemGetInfo(&free,&total),"query CUDA memory");
#endif
}
}
std::size_t availableDeviceBytes() {
  std::size_t free,total;
  std::lock_guard<std::mutex> lock(allocationMutex);
  deviceMemory(free,total);
  return std::min(free,allocationLimit()-allocated);
}
void checkReplacementBudget(std::size_t oldBytes,std::size_t newBytes) {
  std::lock_guard<std::mutex> lock(allocationMutex);
  requireRoom(allocated-oldBytes,newBytes);
}
void* allocateBuffer(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(allocationMutex);
  requireRoom(allocated,bytes);
  void* ptr=nullptr;
#if defined(__HIPCC__)
  const auto result=hipMalloc(&ptr,bytes);
  if (result==hipErrorOutOfMemory) {
    hipGetLastError();
    throw DeviceOutOfMemory{};
  }
  check(result,"allocate HIP array");
#else
  const auto result=cudaMalloc(&ptr,bytes);
  if (result==cudaErrorMemoryAllocation) {
    cudaGetLastError();
    throw DeviceOutOfMemory{};
  }
  check(result,"allocate CUDA array");
#endif
  allocated+=bytes;
  peakAllocated=std::max(peakAllocated,allocated);
  return ptr;
}
Error releaseBuffer(void* ptr,std::size_t bytes) noexcept {
  std::lock_guard<std::mutex> lock(allocationMutex);
#if defined(__HIPCC__)
  const auto result=hipFree(ptr);
#else
  const auto result=cudaFree(ptr);
#endif
  if (result==0) allocated-=bytes;
  return result;
}
Error toDevice(void* d,const void* h,std::size_t bytes) {
#if defined(__HIPCC__)
  const auto result=hipMemcpy(d,h,bytes,hipMemcpyHostToDevice);
#else
  const auto result=cudaMemcpy(d,h,bytes,cudaMemcpyHostToDevice);
#endif
  if (result==0) { uploads.fetch_add(1,std::memory_order_relaxed); uploadBytes.fetch_add(bytes,std::memory_order_relaxed); }
  return result;
}
Error toHost(void* h,const void* d,std::size_t bytes) {
#if defined(__HIPCC__)
  const auto result=hipMemcpy(h,d,bytes,hipMemcpyDeviceToHost);
#else
  const auto result=cudaMemcpy(h,d,bytes,cudaMemcpyDeviceToHost);
#endif
  if (result==0) { downloads.fetch_add(1,std::memory_order_relaxed); downloadBytes.fetch_add(bytes,std::memory_order_relaxed); }
  return result;
}
ResourceUsage resourceUsage() {
  std::lock_guard<std::mutex> lock(allocationMutex);
  return {allocated,peakAllocated,uploadBytes.load(),downloadBytes.load(),uploads.load(),downloads.load()};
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
  std::size_t free,total;
  deviceMemory(free,total);
  const auto limit=allocationLimit();
  const std::string budget=limit==std::numeric_limits<std::size_t>::max() ? "unset" : std::to_string(limit);
  return std::string(backend)+" device "+std::to_string(device)+" ("+properties.name+") available_bytes="+std::to_string(free)+
    " total_bytes="+std::to_string(total)+" array_limit_bytes_per_rank="+budget;
}
} }
