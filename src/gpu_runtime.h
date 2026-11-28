#ifndef APRL_GPU_RUNTIME_H
#define APRL_GPU_RUNTIME_H

#include <cstdint>
#include <string>

namespace aprl { namespace gpu {
bool enabled();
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
inline Error allocate(void** p, std::size_t n) { return hipMalloc(p,n); }
inline Error release(void* p) { return hipFree(p); }
inline Error toDevice(void* d, const void* h, std::size_t n) {
  return hipMemcpy(d,h,n,hipMemcpyHostToDevice);
}
inline Error toHost(void* h, const void* d, std::size_t n) {
  return hipMemcpy(h,d,n,hipMemcpyDeviceToHost);
}
#else
using Error = cudaError_t;
inline const char* errorString(Error e) { return cudaGetErrorString(e); }
inline Error allocate(void** p, std::size_t n) { return cudaMalloc(p,n); }
inline Error release(void* p) { return cudaFree(p); }
inline Error toDevice(void* d, const void* h, std::size_t n) {
  return cudaMemcpy(d,h,n,cudaMemcpyHostToDevice);
}
inline Error toHost(void* h, const void* d, std::size_t n) {
  return cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost);
}
#endif

inline void check(Error error, const char* operation) {
  if (error != 0)
    throw std::runtime_error(std::string(operation) + ": " + errorString(error));
}
void checkLaunch(const char* operation);

template<class T>
class Buffer {
public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { if (ptr_) release(ptr_); }
  void resize(std::size_t count) {
    if (count <= capacity_) return;
    if (count > std::numeric_limits<std::size_t>::max()/sizeof(T))
      throw std::length_error("GPU buffer exceeds addressable memory");
    // Callers repopulate a growing scratch buffer before reading it.
    if (ptr_) {
      check(release(ptr_), "release GPU buffer");
      ptr_ = nullptr;
      capacity_ = 0;
    }
    void* raw = nullptr;
    check(allocate(&raw,count*sizeof(T)), "allocate GPU buffer");
    ptr_ = static_cast<T*>(raw);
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
