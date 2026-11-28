#ifndef APRL_GPU_RUNTIME_H
#define APRL_GPU_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace aprl { namespace gpu {
struct ResourceUsage {
  std::uint64_t allocated, peakAllocated, uploadBytes, downloadBytes, uploads, downloads;
};
bool enabled();
ResourceUsage resourceUsage();
std::size_t availableDeviceBytes();
std::uint64_t launchCount();
std::string configureForRank(int nodeRank);
} }

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cstddef>
#include <limits>
#include <stdexcept>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace aprl { namespace gpu {
#if defined(__HIPCC__)
using Error = hipError_t;
inline const char* errorString(Error e) { return hipGetErrorString(e); }
#else
using Error = cudaError_t;
inline const char* errorString(Error e) { return cudaGetErrorString(e); }
#endif

inline void check(Error error, const char* operation) {
  if (error != 0)
    throw std::runtime_error(std::string(operation) + ": " + errorString(error));
}
void checkLaunch(const char* operation);
void checkReplacementBudget(std::size_t oldBytes,std::size_t newBytes);
void* allocateBuffer(std::size_t bytes);
Error releaseBuffer(void* p,std::size_t bytes) noexcept;
Error toDevice(void* d,const void* h,std::size_t bytes);
Error toHost(void* h,const void* d,std::size_t bytes);

template<class T>
class Buffer {
public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { if (ptr_) releaseBuffer(ptr_,capacity_*sizeof(T)); }
  void clear() {
    if (ptr_) {
      check(releaseBuffer(ptr_,capacity_*sizeof(T)), "release GPU buffer");
      ptr_=nullptr;
      capacity_=0;
    }
  }
  std::size_t capacity() const { return capacity_; }
  void resize(std::size_t count) {
    if (count <= capacity_) return;
    if (count > std::numeric_limits<std::size_t>::max()/sizeof(T))
      throw std::length_error("GPU buffer exceeds addressable memory");
    // Callers repopulate a growing scratch buffer before reading it.
    checkReplacementBudget(capacity_*sizeof(T),count*sizeof(T));
    clear();
    ptr_ = static_cast<T*>(allocateBuffer(count*sizeof(T)));
    capacity_ = count;
  }
  void upload(const T* host,std::size_t count) {
    resize(count);
    if (count) check(toDevice(ptr_,host,count*sizeof(T)), "copy to GPU");
  }
  void download(T* host,std::size_t count) const {
    if (count > capacity_) throw std::out_of_range("GPU buffer read exceeds capacity");
    if (count) check(toHost(host,ptr_,count*sizeof(T)), "copy from GPU");
  }
  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
private:
  T* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

} }
#endif
#endif
