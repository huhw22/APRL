#ifndef APRL_GPU_DEPOSIT_H
#define APRL_GPU_DEPOSIT_H

#include <cstddef>

namespace aprl { namespace gpu {

// Bound device sorting scratch independently of the number of particles per rank.
constexpr std::size_t maximumDepositBatch = 32768;

// Cell crossings are split in native orbit order before the batch is submitted.
struct DepositSegment {
  double start[3], delta[3], scale[3], first, last;
  int cell[3];
};

struct DepositComponent {
  double* local;
  double* lower;
  double* upper;
  int nx, ny, nz;
};

void depositBinomialXZ(const DepositSegment* segments, std::size_t count,
                       const DepositComponent (&current)[3], int nx, int ny,
                       unsigned depth, bool lower, bool upper);

} }
#endif
