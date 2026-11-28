#ifndef APRL_GPU_GATHER_H
#define APRL_GPU_GATHER_H

#include <cstddef>

namespace aprl {
class EBFieldGrid;
class YeeComponent;

namespace gpu {
// Coordinates are normalized using the same world-to-slab transforms as
// the host electric chord and magnetic midpoint samplers, respectively.
struct GatherChord {
  double start[3], delta[3], middle[3];
};
struct GatherFields {
  double electric[3], magnetic[3];
};
struct GatherBox {
  int first[3], last[3]; // inclusive, fully inside all native components
};

// The caller supplies only unclipped chords with at most one crossed plane
// per dimension and support contained in the native box. Others use the
// host sampler (including its full physical boundary and MPI semantics).
bool gatherBinomialXZ(const EBFieldGrid& fields, const YeeComponent* oldElectric,
                      const GatherBox& box, const GatherChord* chords,
                      GatherFields* result, std::size_t count);
}}
#endif
