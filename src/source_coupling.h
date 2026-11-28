#ifndef APRL_CONSERVATIVE_SOURCE_COUPLING_H
#define APRL_CONSERVATIVE_SOURCE_COUPLING_H
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <mpi.h>
#include "eb_particles.h"
namespace aprl {
namespace longitudinal_shape {class Current;}
class ConservativeSourceCoupling {
public:
  ConservativeSourceCoupling(MPI_Comm,const std::string& directory,bool quintic=false,bool linearNotch=false,bool linearBinomial3=false,bool compact=false,bool oneWayDiagnostic=false,bool transverseXBinomial3=false);
  ~ConservativeSourceCoupling();
  void reconfigurePartition();
  void begin(EBFieldGrid&,const FieldVector<Double>& origin,const std::vector<RelativisticParticleSI>&,unsigned physicalCellsX=0,unsigned physicalCellsY=0);
  longitudinal_shape::Current* longitudinalCurrent();
  // Frozen high-order sources can overlap the grid while their centers are
  // outside. Deposit their full source segment and pair its constraint work
  // without applying particle-center boundary clipping.
  void depositFrozenSourceSupport(const FieldVector<Double>& begin,const FieldVector<Double>& end,Double charge,bool recordWork);
  void completeCurrent();
  void beginTrial();
  void setReplay(bool enabled);
  void exchangeCandidate();
#ifdef APRL_HAS_GPU
  // Prefetch full-step fields for local active particles after exchanging
  // the first candidate. A matching push consumes the prediction.
  void prepareDeviceStarts(const std::vector<RelativisticParticleSI>&,const SIFieldSourceSet&,
                           const BoostFrameTransform&,Double time,Double dt,unsigned substeps);
  void prepareTrialOrbits();
  unsigned long long deviceTrialPushes() const;
  bool depositDeviceTrial(std::size_t slotHint,const RelativisticParticleSI& before,
                          const RelativisticParticleSI& after);
  void prepareInitialGather(const std::vector<RelativisticParticleSI>&,Double dt);
#endif
  void applyCurrentSource(Double sign);
  std::array<Double,4> localResidual(); // force, absolute work defect, work scale, active calls
  void swapElectric();
  void push(RelativisticParticleSI&,const SIFieldSourceSet&,const BoostFrameTransform&,Double time,Double dt,unsigned substeps,Double* prescribed,BorisWork*,ParticleSubstepObserver*);
  void recordConstraint(const FieldVector<Double>& begin,const FieldVector<Double>& end,Double charge,bool carrier);
  void recordActiveSegment(const FieldVector<Double>& begin,const FieldVector<Double>& end,Double charge);
  void recordLongitudinalHandoff(std::uint64_t id,const FieldVector<Double>& crossing,bool createsCarrier);
  // Frozen work/abs/count, carrier work/abs/count, held-face work, and the
  // first carrier remainder reclassified as the completed particle push.
  std::array<long double,8> finalizeConstraints();
  void finish(std::size_t step,unsigned iterations,Double force,Double work);
  void close(std::size_t step);
private:
  struct Impl;std::unique_ptr<Impl> impl_;
};
}
#endif
