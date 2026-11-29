#ifndef APRL_GPU_GATHER_H
#define APRL_GPU_GATHER_H

#include "conservative_particle_step.h"
#include "gpu_deposit.h"
#include "prescribed_planar_undulator.h"
#include <cstddef>
#include <memory>
#include <functional>
#include <vector>

namespace aprl {
class EBFieldGrid;
class YeeComponent;

namespace gpu {
// Coordinates are normalized using the same world-to-slab transforms as
// the host electric chord and magnetic midpoint samplers, respectively.
struct GatherChord {
  double start[3], delta[3], middle[3];
  std::size_t slot=0;
};
struct GatherFields {
  double electric[3], magnetic[3];
};
struct ResidualReduction {
  double dt, lightSpeed;
  double local[4];
};
struct GatherBox {
  int first[3], last[3]; // inclusive, fully inside all native components
};

struct TrialSeed {
  double x[3],u[3],externalE[3],externalB[3],charge,mass;
  // A newly active leapfrog particle arrives at the integer field time.
  bool fresh=false;
  double previousSelfHalf=0.;
};
struct TrialState { double x[3],u[3]; };
struct TrialDomain {
  double lower[3],upper[3],origin[3],spacing[3];
  int cells[3];
};
struct TrialBounds {
  GatherBox gather,deposit;
  unsigned boundaryCount;
  int rejected;
};
struct BoundaryOrbit { std::size_t row; TrialState end; };

// Gather fields are retained between the post-trial residual calculation and
// the next trial push. Each coupling owns its own candidate and immutable
// start states; a second simulation cannot overwrite this device state.
class TrialOrbits {
public:
  TrialOrbits();
  ~TrialOrbits();
  TrialOrbits(const TrialOrbits&)=delete;
  TrialOrbits& operator=(const TrialOrbits&)=delete;
  bool canSeed(std::size_t count) const;
  bool begin(const std::vector<TrialSeed>& seeds);
  bool advance(double time,double dt,unsigned steps,double lightSpeed,std::size_t count,
               const conservative_orbit::TrialDipole& dipole,
               const std::function<void(std::size_t,std::size_t,const TrialState*)>& consume,
               bool keepOnDevice=false);
  bool advancePrescribed(double time,double dt,unsigned steps,double lightSpeed,std::size_t count,
               const conservative_orbit::TrialDipole& dipole,
               const prescribed_orbit::BoostedPlanarUndulator& planar,
               const std::function<void(std::size_t,std::size_t,const TrialState*)>& consume,
               bool keepOnDevice=false);
  // One work-matched endpoint per row. A NaN first coordinate requests host
  // replay. The work scalar is the change in gamma during the external map.
  bool advanceForwardPlanarMidpoint(double time,double dt,double lightSpeed,std::size_t count,
                            const prescribed_orbit::BoostedPlanarUndulator& planar,
                            const std::function<void(std::size_t,std::size_t,const TrialState*,
                                                     const double*)>& consume);
  bool advanceLeapfrog(double dt,double lightSpeed,std::size_t count);
  bool advanceSplitLeapfrog(double time,double dt,unsigned steps,double lightSpeed,std::size_t count,
                            const prescribed_orbit::BoostedPlanarUndulator&,unsigned fringeSteps=0);
  bool certifyInterior(const TrialDomain&,TrialBounds&,std::vector<BoundaryOrbit>&);
  void downloadStates(std::vector<TrialState>&) const;
  void downloadEndpoints(std::vector<TrialState>&);
  void downloadRows(std::size_t first,std::size_t count,TrialState* result) const;
  ResidentOrbits resident() const;
  void downloadFields(GatherFields* fields,std::size_t count,bool previous) const;
  struct Storage;
private:
  std::unique_ptr<Storage> storage_;
  friend bool gatherBinomialXZ(const EBFieldGrid&,const YeeComponent*,const GatherBox&,
      const GatherChord*,GatherFields*,std::size_t,TrialOrbits*,const double*,ResidualReduction*);
};

// The caller supplies only unclipped chords with at most one crossed plane
// per dimension and support contained in the native box. Others use the
// host sampler (including its full physical boundary and MPI semantics).
// With residentOrigin the rows are the preceding successful trial in the same
// order. The gather then reconstructs coordinates from device endpoints.
// With no oldElectric the caller supplies integer-time host E and centered
// host B, with the same values also available from a complete resident pair.
// A degenerate chord gathers a point for leapfrog.
bool gatherBinomialXZ(const EBFieldGrid& fields, const YeeComponent* oldElectric,
                      const GatherBox& box, const GatherChord* chords,
                      GatherFields* result, std::size_t count,TrialOrbits* cache=nullptr,
                      const double* residentOrigin=nullptr,ResidualReduction* reduction=nullptr);
}}
#endif
