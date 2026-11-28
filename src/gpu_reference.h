#ifndef APRL_GPU_REFERENCE_H
#define APRL_GPU_REFERENCE_H

#include <cstddef>
#include <memory>

namespace aprl { namespace gpu {

struct ReferencePoint {
  double x, y, z;
};

// Owns a single rank's source arrays for the duration of a reference build.
class ReferencePotentials {
public:
  static std::unique_ptr<ReferencePotentials> create(
    const double* x, const double* y, const double* z, const double* q,
    std::size_t sourceCount);
  ~ReferencePotentials();
  void evaluate(const ReferencePoint* targets, std::size_t count, double* result);
private:
  ReferencePotentials();
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

}} // namespace aprl::gpu
#endif
