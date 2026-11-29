#ifndef APRL_CONSERVATIVE_SOURCE_COUPLING_H
#define APRL_CONSERVATIVE_SOURCE_COUPLING_H
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <mpi.h>
#include "eb_particles.h"
namespace aprl {
namespace longitudinal_shape {class Current;}
#ifdef APRL_HAS_GPU
namespace gpu {struct MagneticHostBox;}
#endif
class ConservativeSourceCoupling {
public:
  ConservativeSourceCoupling(MPI_Comm,const std::string& directory,bool quintic=false,bool linearNotch=false,bool linearBinomial3=false,bool compact=false,bool oneWayDiagnostic=false,bool transverseXBinomial3=false,bool leapfrog=false);
  ~ConservativeSourceCoupling();
  void reconfigurePartition();
  void begin(EBFieldGrid&,const FieldVector<Double>& origin,const std::vector<RelativisticParticleSI>&,unsigned physicalCellsX=0,unsigned physicalCellsY=0,unsigned fringeSteps=0);
  longitudinal_shape::Current* longitudinalCurrent();
  // Frozen high-order sources can overlap the grid while their centers are
  // outside. Deposit their full source segment and pair its constraint work
  // without applying particle-center boundary clipping.
  void depositFrozenSourceSupport(const FieldVector<Double>& begin,const FieldVector<Double>& end,Double charge,bool recordWork);
  bool explicitLeapfrog() const;
  void saveLeapfrogMagnetic(EBFieldGrid&);
#ifdef APRL_HAS_GPU
  void saveLeapfrogMagneticPatch(EBFieldGrid&,const gpu::MagneticHostBox&);
#endif
  void swapLeapfrogMagnetic();
  void beginLeapfrog(EBFieldGrid&, const FieldVector<Double>&,
      const std::vector<RelativisticParticleSI>&,unsigned,unsigned,unsigned,bool,bool,
      unsigned fringeSteps=0);
  // Supply the prescribed device after beginLeapfrog enables the forward orbit.
  void configureForwardPlanar(const SIFieldSourceSet&,const BoostFrameTransform&);
  void auditPlanarWork(std::size_t step, const EBGridGeometry& globalGeometry,
                      const FieldVector<Double>& globalOrigin);
  bool planarWorkAuditEnabled() const;
  void pushLeapfrog(RelativisticParticleSI&,const SIFieldSourceSet&,
      const BoostFrameTransform&,Double,Double,Double*,BorisWork*,ParticleSubstepObserver*);
  void pushSplitLeapfrog(RelativisticParticleSI&,const SIFieldSourceSet&,
      const BoostFrameTransform&,Double time,Double dt);
  void leapfrogPlaneMomenta(RelativisticParticleSI&,RelativisticParticleSI&,double);
  RelativisticParticleSI leapfrogSynchronizedParticle(const RelativisticParticleSI&,
      const FieldVector<Double>&,const SIFieldSourceSet&,const BoostFrameTransform&,double);
  void completeCurrent();
  void beginTrial();
  void setReplay(bool enabled,bool endpointsOnly=false);
  void exchangeCandidate();
#ifdef APRL_HAS_GPU
  void prepareLeapfrogOrbits(const std::vector<RelativisticParticleSI>&,
      const SIFieldSourceSet&,const BoostFrameTransform&,Double time,Double dt);
  void enableLocalCurrent(bool referenceSurfaceCurrent);
  bool clearLocalCurrent();
  // Prefetch full-step fields for local active particles after exchanging
  // the first candidate. A matching push consumes the prediction.
  void prepareDeviceStarts(const std::vector<RelativisticParticleSI>&,const SIFieldSourceSet&,
                           const BoostFrameTransform&,Double time,Double dt,unsigned substeps);
  void prepareTrialOrbits();
  // Called in a restored trial on the same particles supplied to begin().
  // On acceptance their end states are needed on the host only at replay.
  bool tryInteriorTrial(const FieldVector<Double>& lower,const FieldVector<Double>& upper,
      const std::function<void(std::size_t,const RelativisticParticleSI&)>& boundary={});
  bool tryCommitInterior(std::vector<RelativisticParticleSI>&,const SIFieldSourceSet&,
                         const BoostFrameTransform&,Double time,Double dt,unsigned substeps);
  unsigned long long deviceTrialPushes() const;
  bool depositDeviceTrial(std::size_t slotHint,const RelativisticParticleSI& before,
                          const RelativisticParticleSI& after);
  void prepareInitialGather(const std::vector<RelativisticParticleSI>&,Double dt,bool deviceFirst=false);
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
