#ifndef APRL_GPU_DEPOSIT_H
#define APRL_GPU_DEPOSIT_H

#include <cstddef>
#include <vector>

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

struct TrialSeed;
struct TrialState;
struct GatherChord;
struct ResidentOrbits {
  const TrialSeed* seeds;
  const TrialState* states;
  const GatherChord* chords;
  std::size_t count;
  unsigned steps;
};

struct DepositGeometry {
  double origin[3], spacing[3], volumeTime;
};

// The host endpoints are only used if device scratch cannot accommodate the
// ordered batch. Ordinary device reconstruction uses the orbit row alone.
struct ResidentChord {
  double begin[3],end[3],charge;
  unsigned row;
  int low[3], high[3];
};

constexpr unsigned nativeSegmentBit=1u<<31;
struct ResidentDeposit {
  ResidentOrbits orbits;
  DepositGeometry geometry;
  const ResidentChord* chords;
  const unsigned* references; // nativeSegmentBit | host segment index, or chord index * 4 + cut
};

struct InteriorCurrentSnapshot {
  int low[3]{},high[3]{};
  std::vector<double> incoming,outgoing;
};

bool replayInteriorCurrent(const InteriorCurrentSnapshot&,const DepositComponent (&current)[3],
                           int nx,int ny);

// The caller has certified all rows in this range as native interior orbits
// and supplies enclosing cell indices. False leaves this range unapplied.
bool depositOrbitBatch(const ResidentOrbits&,std::size_t first,std::size_t count,
                       const DepositGeometry&,const int (&low)[3],const int (&high)[3],
                       const DepositComponent (&current)[3],int nx,int ny,std::size_t& segments,
                       InteriorCurrentSnapshot* snapshot=nullptr);

std::size_t depositBinomialXZ(const DepositSegment* segments, std::size_t count,
                       const DepositComponent (&current)[3], int nx, int ny,
                       unsigned depth, bool lower, bool upper,
                       const ResidentDeposit* resident=nullptr);

} }
#endif
