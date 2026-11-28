#include "source_coupling.h"
#include "source_coupling_math.h"
#include "compute_threads.h"
#include "longitudinal_shape.h"
#include "particle_momentum_probe.h"
#include "particle_force_probe.h"
#ifdef APRL_HAS_GPU
#include <cfenv>
#include "gpu_gather.h"
#include "gpu_runtime.h"
#endif
#include <fstream>
#include <exception>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <sstream>
#include <cstdlib>
#ifdef APRL_HAS_OPENMP
#include <omp.h>
#endif
namespace aprl {
using namespace source_coupling_math;
struct ConservativeSourceCoupling::Impl {
 struct Slot {RelativisticParticleSI first,last;Vec guess=Vec(0.),usedE=Vec(0.),usedB=Vec(0.),nextE=Vec(0.),nextB=Vec(0.);bool seen=false,initialized=false,replayed=false,nextReady=false;unsigned pushes=0,devicePushes=0;Double time=0.,dt=0.;std::vector<RelativisticParticleSI> states;std::vector<BorisWork> works;};
 struct Constraint {Vec begin,end;Double charge;bool carrier;};
 bool quintic=false,linearNotch=false,linearBinomial3=false,transverseXBinomial3=false,compact=false,oneWay=false;std::unique_ptr<longitudinal_shape::Current> shapedCurrent;
 bool wide()const{return quintic||linearNotch||linearBinomial3;}
#ifdef APRL_HAS_GPU
 bool localSource=false,wallSource=false;
 unsigned long long localSourcePasses=0,deviceSourcePasses=0,localSourcePoints=0;
 // Scratch capacities survive fixed-point iterations and moving-window steps.
 std::vector<gpu::GatherChord> gatherChords;
 std::vector<std::size_t> gatherSlots;
 std::vector<gpu::GatherFields> gatherResults;
 std::vector<unsigned char> onDevice;
 bool predictorValid=false,startsReady=false;
 bool residentTrialReady=false,initialFieldsDeferred=false;
 bool ordinaryTrial=false,ordinaryResidualDone=false;
 bool endpointReplay=false;
 unsigned long long endpointReplayRows=0,reusedCurrentRows=0;
 unsigned long long ordinaryStepPushes=0,ordinaryTotalPushes=0;
 unsigned long long checkedBoundaryRows=0,limitedDepositRows=0;
 std::vector<gpu::BoundaryOrbit> boundaryRows;
 gpu::GatherBox ordinaryBox{};
 std::vector<gpu::TrialState> ordinaryStates;
 void materializeOrdinary(bool previous);
 unsigned long long residentGatherChords=0,reducedResidualRows=0;
 gpu::TrialOrbits trialOrbits;
 conservative_orbit::TrialDipole trialDipole;
 std::vector<gpu::TrialSeed> seeds;
 std::vector<unsigned char> trialReady;
 std::vector<std::size_t> trialRows;
 unsigned trialSteps=0;
 double trialTime=0.,trialDt=0.;
 const SIFieldSourceSet* trialSources=nullptr;
 const BoostFrameTransform* trialFrame=nullptr;
 unsigned long long completedDevicePushes=0,previousPartitionSegments=0;
 bool matchesTrial(std::size_t i,const RelativisticParticleSI& p,
      const SIFieldSourceSet&,const BoostFrameTransform&,double time,double dt,unsigned steps) const;
 void gatherInterior(const std::vector<RelativisticParticleSI>* initial,double dt,bool deviceFirst=false);
 bool gatherHostChords(const std::vector<RelativisticParticleSI>* initial,double dt,bool deviceFirst);
 bool gatherResidentChords();
#endif
 // Two layers cover exact nonzero F3 support. Retain one more native layer
 // for IEEE world/local normalization and exact-zero interpolation corners.
 unsigned depth()const{return linearBinomial3&&compact?3:8;}
 void checkCompactChord(const Vec& a,const Vec& b)const{
  if(depth()>=8)return;const auto& g=fields->geometry();const double distance=std::abs(b[2]-a[2]),tolerance=128*std::numeric_limits<double>::epsilon()*std::max(g.dz,std::max(std::abs(origin[2]),std::max(std::abs(a[2]),std::abs(b[2]))));
  if(!std::isfinite(distance)||distance>g.dz+tolerance)throw std::out_of_range("Compact binomial3 gather requires at most one-cell longitudinal motion");
 }
 longitudinal_shape::Shape shape()const{return linearBinomial3?longitudinal_shape::Shape::LinearBinomial3:(linearNotch?longitudinal_shape::Shape::LinearNotch:longitudinal_shape::Shape::QuinticCompensated);}
 Vec electric(const Vec& a,const Vec& b,bool open=true){
  if(!wide())return open?openOrbitElectric(*fields,&old,origin,a,b,&newHalo,&oldHalo):orbitElectric(*fields,&old,origin,a,b,&newHalo,&oldHalo);
  checkCompactChord(a,b);
  const auto path=open?clipOpenOrbit(fields->geometry(),origin,a,b,&newHalo):OpenOrbit();
  const Vec& first=open?path.begin:a;const Vec& last=open?path.end:b;if(open&&!path.valid)throw std::out_of_range("Quintic active orbit outside domain");
  Vec result(0.);const YeeComponent* e[3]={&fields->ex(),&fields->ey(),&fields->ez()};
  longitudinal_shape::weights(fields->geometry(),origin,first,last,[&](unsigned d,long long i,long long j,long long k,double w){const auto& v=*e[d];if(i<0||j<0||i>=static_cast<long long>(v.nx())||j>=static_cast<long long>(v.ny()))return;if((k<0&&!newHalo.hasLower())||(k>=static_cast<long long>(v.nz())&&!newHalo.hasUpper()))return;result[d]+=.5*w*(newHalo.value(v,d,i,j,k)+oldHalo.value(old[d],d,i,j,k));},shape(),transverseXBinomial3);
  if(open)result*=path.last-path.first;return result;
 }
 Vec magnetic(const Vec& a,const Vec& b){
  if(!linearNotch&&!linearBinomial3)return openOrbitMagnetic(*fields,origin,a,b,&magneticHalo);
  checkCompactChord(a,b);
  const auto path=clipOpenOrbit(fields->geometry(),origin,a,b,&magneticHalo);
  if(!path.valid)throw std::out_of_range("Notch magnetic orbit outside domain");
  Vec middle(path.begin);middle+=path.end;middle*=.5;Vec result(0.);
  if(transverseXBinomial3)
    return binomialXZMagneticSample(*fields,origin,middle,magneticHalo);
  if(linearBinomial3){for(int k=-1;k<=1;++k){Vec point(middle);point[2]+=k*fields->geometry().dz;const Vec value=magneticSample(*fields,origin,point,false,&magneticHalo,true).value;result.pmv(longitudinal_shape::binomial3Coefficient(k),value);}return result;}
  for(int k=-3;k<=3;++k){Vec point(middle);point[2]+=k*fields->geometry().dz;const Vec value=magneticSample(*fields,origin,point,false,&magneticHalo,true).value;result.pmv(longitudinal_shape::notchCoefficient(k),value);}
  return result;
 }
 EBFieldGrid* fields=nullptr;Vec origin=Vec(0.);Electric old;NativeHalo oldHalo,newHalo,magneticHalo;MPI_Comm comm;int rank=0,size=1;bool replay=false;
 std::unordered_map<std::uint64_t,std::size_t> index;std::vector<Slot> slots;std::vector<Constraint> constraints,activeSegments,longitudinalHandoffs;unsigned cx=0,cy=0;std::size_t completedStep=0;std::ofstream exitAudit;std::string auditPath;
 std::ofstream log,oneWayLog,virtualForceLog;std::string path,oneWayPath,virtualForcePath;unsigned long long trialPushes=0,committedPushes=0;
 explicit Impl(MPI_Comm c,const std::string& dir):comm(c){MPI_Comm_rank(c,&rank);MPI_Comm_size(c,&size);std::ostringstream p;p<<dir<<"/source-coupling-rank-"<<std::setw(5)<<std::setfill('0')<<rank;path=p.str();log.open(path+".csv");if(!log)throw std::runtime_error("Cannot open source-coupling log");log<<std::setprecision(18)<<"step,iterations,self_force_defect,relative_fixed_point_work_defect,trial_pushes,committed_pushes\n";const char* audit=std::getenv("APRL_SOURCE_EXIT_AUDIT");if(audit&&std::string(audit)!="0"){auditPath=dir+"/source-exit-rank-"+p.str().substr(p.str().size()-5);exitAudit.open(auditPath+".csv");if(!exitAudit)throw std::runtime_error("Cannot open source exit audit");exitAudit<<std::setprecision(21)<<"step,active_deposited_chord_work_J,frozen_deposited_chord_work_J,carrier_deposited_chord_work_J,held_global_z_node_work_J,handoff_reclassified_work_J,active_segments\n";}}
 Slot& slot(const RelativisticParticleSI& p){const auto& map=index;auto i=map.find(p.id);if(i!=map.end())return slots[i->second];
#ifdef APRL_HAS_OPENMP
 if(omp_in_parallel())throw std::logic_error("Unseeded parallel source-coupling particle");
#endif
 index.emplace(p.id,slots.size());slots.emplace_back();return slots.back();}
};
ConservativeSourceCoupling::ConservativeSourceCoupling(MPI_Comm c,const std::string& directory,bool quintic,bool linearNotch,bool linearBinomial3,bool compact,bool oneWayDiagnostic,bool transverseXBinomial3):impl_(new Impl(c,directory)){if(static_cast<unsigned>(quintic)+static_cast<unsigned>(linearNotch)+static_cast<unsigned>(linearBinomial3)>1)throw std::invalid_argument("Ambiguous longitudinal source shape");impl_->quintic=quintic;impl_->linearNotch=linearNotch;impl_->linearBinomial3=linearBinomial3;impl_->compact=compact;impl_->oneWay=oneWayDiagnostic;
 if(transverseXBinomial3 && !linearBinomial3)throw std::invalid_argument("Transverse three-point source requires longitudinal linear-binomial3");
 impl_->transverseXBinomial3=transverseXBinomial3;
 if(oneWayDiagnostic){auto& s=*impl_;std::ostringstream suffix;suffix<<std::setw(5)<<std::setfill('0')<<s.rank;s.oneWayPath=directory+"/one-way-source-rank-"+suffix.str();s.oneWayLog.open(s.oneWayPath+".csv");if(!s.oneWayLog)throw std::runtime_error("Cannot open one-way source work log");s.oneWayLog<<std::setprecision(21)<<"step,passive_grid_work_J,controller_work_J,absolute_passive_grid_work_J,passive_x_J,passive_y_J,passive_z_J,active_segments\n";
  if(ParticleForceProbe::enabled()){s.virtualForcePath=directory+"/one-way-virtual-force-rank-"+suffix.str();s.virtualForceLog.open(s.virtualForcePath+".csv");if(!s.virtualForceLog)throw std::runtime_error("Cannot open one-way virtual force log");s.virtualForceLog<<std::setprecision(21)<<"step,source_id,runtime_id,time_box_s,dt_box_s,charge_C,mass_kg,weight,x0_m,y0_m,z0_m,x1_m,y1_m,z1_m,ux0,uy0,uz0,ux1,uy1,uz1,virtual_Ex_Vpm,virtual_Ey_Vpm,virtual_Ez_Vpm,virtual_Bx_T,virtual_By_T,virtual_Bz_T,virtual_work_x_J,virtual_work_y_J,virtual_work_z_J,controller_work_J\n";}
 }
}
ConservativeSourceCoupling::~ConservativeSourceCoupling()=default;
void ConservativeSourceCoupling::reconfigurePartition(){auto& s=*impl_;
#ifdef APRL_HAS_GPU
 if(s.shapedCurrent) s.previousPartitionSegments+=s.shapedCurrent->residentSegments();
#endif
 s.shapedCurrent.reset();s.fields=nullptr;s.index.clear();s.slots.clear();s.constraints.clear();s.activeSegments.clear();s.longitudinalHandoffs.clear();}
void ConservativeSourceCoupling::begin(EBFieldGrid& f,const Vec& origin,const std::vector<RelativisticParticleSI>& p,unsigned cx,unsigned cy){auto& s=*impl_;s.cx=cx;s.cy=cy;s.fields=&f;s.origin=origin;s.old[0]=f.ex();s.old[1]=f.ey();s.old[2]=f.ez();s.oldHalo.exchange(f,s.comm,false,s.wide()?s.depth():1);if(s.wide()&&!s.shapedCurrent)s.shapedCurrent.reset(new longitudinal_shape::Current(f,s.comm,s.shape(),s.depth(),s.transverseXBinomial3,true));s.magneticHalo.exchange(f,s.comm,true,(s.linearNotch||s.linearBinomial3)?s.depth():1);s.index.clear();s.slots.clear();s.slots.reserve(p.size()+32);for(const auto& q:p){s.index.emplace(q.id,s.slots.size());s.slots.emplace_back();}s.constraints.clear();s.activeSegments.clear();s.longitudinalHandoffs.clear();s.trialPushes=s.committedPushes=0;s.replay=false;
#ifdef APRL_HAS_GPU
 s.predictorValid=false;
 s.localSource=false;
 s.trialReady.clear();
 s.startsReady=false;
 s.ordinaryTrial=false;s.ordinaryResidualDone=false;s.ordinaryStepPushes=0;
 s.initialFieldsDeferred=false;
#endif
}
longitudinal_shape::Current* ConservativeSourceCoupling::longitudinalCurrent(){return impl_->shapedCurrent.get();}
void ConservativeSourceCoupling::depositFrozenSourceSupport(const Vec& begin,const Vec& end,Double charge,bool recordWork){
 auto& s=*impl_;
 if(!s.wide()||!s.shapedCurrent)throw std::logic_error("Frozen source support requires initialized wide current");
 s.shapedCurrent->deposit(s.origin,begin,end,charge);
 if(recordWork)s.constraints.push_back({begin,end,charge,false});
}
void ConservativeSourceCoupling::completeCurrent(){if(impl_->shapedCurrent)impl_->shapedCurrent->complete();}
void ConservativeSourceCoupling::beginTrial(){if(impl_->shapedCurrent)impl_->shapedCurrent->clear();for(auto& q:impl_->slots)q.seen=false;
#ifdef APRL_HAS_GPU
 impl_->residentTrialReady=false;
 impl_->ordinaryTrial=false;
#endif
}
void ConservativeSourceCoupling::setReplay(bool enabled,bool endpointsOnly){
#ifdef APRL_HAS_GPU
 auto& s=*impl_;
 s.endpointReplay=false;
 if (enabled && s.ordinaryTrial) {
   if (endpointsOnly && s.trialSteps==1 && !s.exitAudit.is_open() &&
       !ParticleForceProbe::enabled() && !ParticleMomentumProbe::selected(s.trialTime)) {
     // With no substep observers or ledger, the committed physics needs
     // only position and momentum. The existing boundary/depositor still
     // consumes these actual endpoints in original particle order.
     s.trialOrbits.downloadStates(s.ordinaryStates);
     s.ordinaryTrial=s.ordinaryResidualDone=false;
     s.endpointReplay=true;
     s.endpointReplayRows+=s.slots.size();
   } else s.materializeOrdinary(s.ordinaryResidualDone);
 }
#else
 (void)endpointsOnly;
#endif
 impl_->replay=enabled;if(enabled&&impl_->shapedCurrent)impl_->shapedCurrent->clear();}
void ConservativeSourceCoupling::exchangeCandidate(){
 auto& s=*impl_;
 s.newHalo.exchange(*s.fields,s.comm,false,s.wide()?s.depth():1);
#ifdef APRL_HAS_GPU
 s.predictorValid=false;
 s.trialReady.clear();
#endif
}
#ifdef APRL_HAS_GPU
void ConservativeSourceCoupling::enableLocalCurrent(bool referenceSurfaceCurrent) {
  auto& s=*impl_;
  s.localSource=s.size==1 && s.shapedCurrent && s.shapedCurrent->trackCurrentSupport();
  s.wallSource=referenceSurfaceCurrent;
}
bool ConservativeSourceCoupling::clearLocalCurrent() {
  auto& s=*impl_;
  if (!s.localSource) return false;
  gpu::clearLocalCurrent(*s.fields,s.shapedCurrent->currentSupport(),s.wallSource,s.cx,s.cy);
  return true;
}
void ConservativeSourceCoupling::prepareDeviceStarts(const std::vector<RelativisticParticleSI>& particles,
    const SIFieldSourceSet& sources,const BoostFrameTransform& frame,double time,double dt,unsigned steps) {
  auto& s=*impl_;
  s.startsReady=false;
  s.trialReady.clear();
  if (!gpu::enabled() || s.oneWay || !s.transverseXBinomial3 || s.slots.size()<128 || !steps) return;
  const bool external=sources.prescribedLabMagnetCount()!=0 || sources.prescribedLabWaveCount()!=0;
  // A one-substep prescribed field is sampled at the unperturbed midpoint,
  // identical for all trials. With no prescribed source all substeps qualify.
  s.trialDipole={};
  if (steps!=1 && external) {
    const auto* magnet=sources.solePrescribedDipole();
    if (!magnet) return;
    auto& dipole=s.trialDipole;
    dipole.active=true; dipole.z0=magnet->center[2]; dipole.length=magnet->length;
    dipole.boxOrigin=frame.boxZOrigin(); dipole.labOrigin=frame.labZOrigin();
    dipole.boostGamma=frame.gamma(); dipole.gammaBetaC=frame.gammaBeta()*frame.c0();
    SIFieldValue lab; sources.samplePrescribedLab(magnet->center,0.,lab);
    Vec e(0.),b(0.); frame.fieldsLabToBox(lab.electric,lab.magnetic,e,b);
    for (int d=0;d<3;++d) { dipole.e[d]+=e[d]; dipole.b[d]+=b[d]; }
  }
  if (std::count_if(particles.begin(),particles.end(),[](const RelativisticParticleSI& p) {
        return !p.frozen;
      })<128 || !s.trialOrbits.canSeed(s.slots.size())) return;
  s.seeds.assign(s.slots.size(),{});
  std::size_t ready=0;
  for (const auto& p:particles) {
    if (p.frozen) continue;
    const auto entry=s.index.find(p.id);
    if (entry==s.index.end()) continue;
    Vec e(0.),b(0.);
    if (external && !s.trialDipole.active) {
      Vec point=p.position;
      const double gamma=BoostFrameTransform::gammaFromProperVelocity(p.properVelocity);
      point.pmv(.5*dt*SI::c/gamma,p.properVelocity);
      // A speculative starting particle can be outside the forced physical
      // box. Only its real push should propagate a source-domain error.
      try { sources.addPrescribedBox(point,time+.5*dt,frame,e,b); }
      catch (const std::domain_error&) { continue; }
      catch (const std::invalid_argument&) { continue; }
      catch (const std::overflow_error&) { continue; }
    }
    auto& seed=s.seeds[entry->second];
    s.slots[entry->second].first=p;
    for (int d=0;d<3;++d) {
      seed.x[d]=p.position[d]; seed.u[d]=p.properVelocity[d];
      seed.externalE[d]=e[d]; seed.externalB[d]=b[d];
    }
    seed.mass=p.mass; seed.charge=p.charge; ++ready;
  }
  if (ready<128 || !s.trialOrbits.begin(s.seeds)) return;
  s.startsReady=true; s.trialSteps=steps; s.trialTime=time; s.trialDt=dt;
  s.trialSources=&sources; s.trialFrame=&frame;
}

void ConservativeSourceCoupling::prepareTrialOrbits() {
  auto& s=*impl_;
  s.residentTrialReady=false;
  s.trialReady.clear();
  if ((s.ordinaryResidualDone || s.initialFieldsDeferred) && !s.replay) {
    // A previously accepted iteration left its next force on the device.
    // The physical boundary path needs those exact values when it takes over.
    s.gatherResults.resize(s.slots.size());
    s.trialOrbits.downloadFields(s.gatherResults.data(),s.slots.size(),false);
    for (std::size_t i=0;i<s.slots.size();++i) {
      auto& q=s.slots[s.gatherSlots[i]];
      if (s.ordinaryResidualDone) q.initialized=q.nextReady=true;
      for (int d=0;d<3;++d) {
        q.nextE[d]=s.gatherResults[i].electric[d];
        q.nextB[d]=s.gatherResults[i].magnetic[d];
      }
    }
    s.ordinaryResidualDone=false;
    s.initialFieldsDeferred=false;
  }
  if (!s.startsReady || s.onDevice.empty() || s.replay) return;
  s.trialReady.assign(s.slots.size(),0);
  s.trialRows.assign(s.slots.size(),std::numeric_limits<std::size_t>::max());
  // beginTrial has discarded the last candidate. Fill just its existing
  // replay storage, leaving full particle metadata for the actual push.
  s.trialOrbits.advance(s.trialTime,s.trialDt,s.trialSteps,SI::c,s.gatherSlots.size(),s.trialDipole,
    [&](std::size_t first,std::size_t count,const gpu::TrialState* tile) {
      for (std::size_t j=0;j<count;++j) {
        const auto i=s.gatherSlots[first+j];
        if (i>=s.seeds.size() || !s.seeds[i].mass || s.slots[i].seen) continue;
        const auto* path=tile+j*s.trialSteps;
        if (!std::isfinite(path[0].x[0])) continue;
        auto& states=s.slots[i].states;
        states.resize(s.trialSteps+1);
        for (unsigned n=0;n<s.trialSteps;++n) for (int d=0;d<3;++d) {
          states[n+1].position[d]=path[n].x[d];
          states[n+1].properVelocity[d]=path[n].u[d];
        }
        s.trialReady[i]=1;
        s.trialRows[i]=first+j;
      }
    });
  s.residentTrialReady=s.trialOrbits.resident().count!=0;
}

bool ConservativeSourceCoupling::tryInteriorTrial(const Vec& lower,const Vec& upper,
    const std::function<void(std::size_t,const RelativisticParticleSI&)>& boundary) {
  auto& s=*impl_;
  const auto count=s.slots.size();
  if (!s.startsReady || s.replay || !s.shapedCurrent || s.gatherSlots.size()!=count) return false;
  const auto& g=s.fields->geometry();
  const std::size_t cells[3]={g.nx,g.ny,g.nz};
  gpu::TrialDomain domain{};
  for (int d=0;d<3;++d) {
    if (cells[d]>=std::numeric_limits<int>::max() || !(lower[d]<upper[d])) return false;
    domain.lower[d]=lower[d]; domain.upper[d]=upper[d];
    domain.cells[d]=static_cast<int>(cells[d]); domain.origin[d]=s.origin[d];
  }
  domain.spacing[0]=g.dx; domain.spacing[1]=g.dy; domain.spacing[2]=g.dz;
  if (!s.trialOrbits.advance(s.trialTime,s.trialDt,s.trialSteps,SI::c,count,s.trialDipole,{},true)) return false;
  gpu::TrialBounds bounds;
  if (!s.trialOrbits.certifyInterior(domain,bounds,s.boundaryRows) || (!boundary && !s.boundaryRows.empty())) return false;
  const auto deposit=[&](std::size_t first,std::size_t n) {
    return !n || s.shapedCurrent->depositResidentBatch(s.trialOrbits.resident(),s.origin,
                                                        bounds.deposit.first,bounds.deposit.last,first,n,
                                                        s.trialSteps==1 && s.boundaryRows.empty());
  };
  std::size_t first=0;
  // After the first boundary event the current already contains a prefix
  // of this batch. A tight device budget can switch only the uncommitted
  // span to the native depositor. Never restart the complete batch.
  const auto depositSpan=[&](std::size_t n) {
    if (deposit(first,n)) return true;
    if (!first) return false;
    const auto tile=std::max<std::size_t>(1,65536/s.trialSteps);
    for (std::size_t offset=0;offset<n;offset+=tile) {
      const std::size_t take=std::min(tile,n-offset);
      s.ordinaryStates.resize(take*s.trialSteps);
      s.trialOrbits.downloadRows(first+offset,take,s.ordinaryStates.data());
      for (std::size_t j=0;j<take;++j) {
        const auto& p=s.slots[first+offset+j].first;
        const auto& last=s.ordinaryStates[(j+1)*s.trialSteps-1];
        Vec end(0.);
        for (int d=0;d<3;++d) end[d]=last.x[d];
        s.shapedCurrent->deposit(s.origin,p.position,end,p.charge);
      }
    }
    s.limitedDepositRows+=n;
    return true;
  };
  for (const auto& event:s.boundaryRows) {
    if (!depositSpan(event.row-first)) return false;
    auto p=s.slots[event.row].first;
    for (int d=0;d<3;++d) {
      p.position[d]=event.end.x[d];p.properVelocity[d]=event.end.u[d];
    }
    boundary(event.row,p);
    first=event.row+1;
  }
  if (!depositSpan(count-first)) return false;
  s.checkedBoundaryRows+=s.boundaryRows.size();
  s.ordinaryBox=bounds.gather;
  s.ordinaryTrial=true;
  s.ordinaryResidualDone=false;
  s.ordinaryStepPushes+=count;
  return true;
}

bool ConservativeSourceCoupling::tryCommitInterior(std::vector<RelativisticParticleSI>& particles,
    const SIFieldSourceSet& sources,const BoostFrameTransform& frame,Double time,Double dt,unsigned steps) {
  auto& s=*impl_;
  if (!s.replay || !s.endpointReplay || !s.boundaryRows.empty() || s.trialSources!=&sources ||
      s.trialFrame!=&frame || s.trialTime!=time || s.trialDt!=dt || steps!=1 ||
      particles.size()!=s.slots.size() || particles.size()!=s.ordinaryStates.size()) return false;
  // The current was deposited from these initial particles to the certified
  // converged endpoints. Restore only after checking the complete ordering.
  for (std::size_t i=0;i<particles.size();++i) {
    const auto& p=particles[i];
    const auto& first=s.slots[i].first;
    if (p.id!=first.id || p.frozen || p.charge!=first.charge || p.mass!=first.mass) return false;
    for (int d=0;d<3;++d)
      if (p.position[d]!=first.position[d] || p.properVelocity[d]!=first.properVelocity[d]) return false;
  }
  if (!s.shapedCurrent->replayInteriorCurrent()) return false;
  for (std::size_t i=0;i<particles.size();++i) {
    auto& p=particles[i];
    const auto& end=s.ordinaryStates[i];
    for (int d=0;d<3;++d) { p.position[d]=end.x[d]; p.properVelocity[d]=end.u[d]; }
    s.slots[i].last=p;
    s.slots[i].replayed=true;
  }
  s.reusedCurrentRows+=particles.size();
  return true;
}

void ConservativeSourceCoupling::Impl::materializeOrdinary(bool previous) {
  const auto count=slots.size();
  gatherResults.resize(count);
  trialOrbits.downloadFields(gatherResults.data(),count,previous);
  trialOrbits.downloadStates(ordinaryStates);
  // The replay requires the original extended-precision work ledger in
  // substep order. Read a converged ordinary orbit once per field step.
  const double h=trialDt/trialSteps;
#ifdef APRL_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(computeThreadCount()) if(count>=128)
#endif
  for (std::size_t i=0;i<count;++i) {
    auto& q=slots[i];
    q.dt=trialDt;q.time=trialTime;q.seen=q.initialized=true;
    for (int d=0;d<3;++d) {
      q.usedE[d]=gatherResults[i].electric[d];q.usedB[d]=gatherResults[i].magnetic[d];
    }
    q.states.resize(trialSteps+1);q.works.resize(trialSteps);q.states[0]=q.first;
    for (unsigned n=0;n<trialSteps;++n) {
      const auto& before=q.states[n];
      auto& after=q.states[n+1];after=before;
      const auto& end=ordinaryStates[i*trialSteps+n];
      const bool inside=trialDipole.active && trialDipole.inField(before.position[2],before.properVelocity[2],
          conservative_orbit::gamma(before.properVelocity),h,SI::c,trialTime+(n+.5)*h);
      Vec ee(0.);
      for (int d=0;d<3;++d) {
        after.position[d]=end.x[d];after.properVelocity[d]=end.u[d];
        ee[d]=trialDipole.active ? (inside?trialDipole.e[d]:0.) : seeds[i].externalE[d];
      }
      BorisWork w;
      w.gridWork=chargeWork(q.first.charge,q.usedE,before.position,after.position);
      w.prescribedWork=chargeWork(q.first.charge,ee,before.position,after.position);
      q.works[n]=w;
    }
    q.last=q.states.back();q.guess=q.last.position;
  }
  ordinaryTrial=false;ordinaryResidualDone=false;
}

bool ConservativeSourceCoupling::Impl::matchesTrial(std::size_t i,
    const RelativisticParticleSI& p,const SIFieldSourceSet& sources,const BoostFrameTransform& frame,
    double time,double dt,unsigned steps) const {
  if (i>=trialReady.size() || !trialReady[i] || !slots[i].nextReady ||
      trialSources!=&sources || trialFrame!=&frame || time!=trialTime || dt!=trialDt ||
      steps!=trialSteps) return false;
  const auto& seed=seeds[i];
  if (seed.mass!=p.mass || seed.charge!=p.charge) return false;
  for (int d=0;d<3;++d)
    if (seed.x[d]!=p.position[d] || seed.u[d]!=p.properVelocity[d]) return false;
  return true;
}

bool ConservativeSourceCoupling::depositDeviceTrial(std::size_t i,const RelativisticParticleSI& before,
                                                    const RelativisticParticleSI& after) {
  auto& s=*impl_;
  if (s.replay || !s.shapedCurrent || i>=s.trialRows.size() || i>=s.slots.size() ||
      s.trialReady.empty() || before.frozen || after.frozen) return false;
  const auto& slot=s.slots[i];
  if (!slot.seen || slot.first.id!=before.id || slot.last.id!=after.id ||
      slot.first.charge!=before.charge || slot.last.charge!=after.charge) return false;
  for (int d=0;d<3;++d)
    if (slot.first.position[d]!=before.position[d] || slot.last.position[d]!=after.position[d]) return false;
  return s.shapedCurrent->depositResident(s.trialOrbits.resident(),s.trialRows[i],s.origin,
                                          before.position,after.position,after.charge);
}

unsigned long long ConservativeSourceCoupling::deviceTrialPushes() const {
  unsigned long long total=impl_->ordinaryStepPushes;
  for (const auto& slot:impl_->slots) total+=slot.devicePushes;
  return total;
}

void ConservativeSourceCoupling::prepareInitialGather(const std::vector<RelativisticParticleSI>& initial,double dt,bool deviceFirst) {
 impl_->gatherInterior(&initial,dt,deviceFirst);
}
#endif
void ConservativeSourceCoupling::swapElectric(){auto& s=*impl_;using std::swap;swap(s.fields->ex(),s.old[0]);swap(s.fields->ey(),s.old[1]);swap(s.fields->ez(),s.old[2]);}
void ConservativeSourceCoupling::applyCurrentSource(Double sign){auto& s=*impl_;auto& f=*s.fields;const auto& g=f.geometry();YeeComponent* e[3]={&f.ex(),&f.ey(),&f.ez()};const YeeComponent* j[3]={&f.jx(),&f.jy(),&f.jz()};
#ifdef APRL_HAS_GPU
 if (s.localSource) {
   ++s.localSourcePasses;
   std::size_t visited=0;
   if (gpu::applyLocalCurrent(f,s.shapedCurrent->currentSupport(),s.wallSource,s.cx,s.cy,
                              sign*g.dt/SI::epsilon0,visited)) ++s.deviceSourcePasses;
   s.localSourcePoints+=visited;
   return;
 }
#endif
 for(unsigned a=0;a<3;++a){auto* dst=e[a]->data();const auto* current=j[a]->data();const auto nx=e[a]->nx(),ny=e[a]->ny(),nz=e[a]->nz();
#pragma omp parallel for collapse(2) schedule(static)
  for(std::size_t k=0;k<nz;++k)for(std::size_t y=0;y<ny;++y)for(std::size_t x=0;x<nx;++x){const bool applied=a==0?(y>0&&y<g.ny&&!(k==0&&s.rank==0)&&!(k==g.nz&&s.rank+1==s.size)):(a==1?(x>0&&x<g.nx&&!(k==0&&s.rank==0)&&!(k==g.nz&&s.rank+1==s.size)):(x>0&&x<g.nx&&y>0&&y<g.ny));if(applied){const auto n=(k*ny+y)*nx+x;if(current[n]!=0.)dst[n]+=sign*g.dt/SI::epsilon0*current[n];}}
 }
}
static Vec predictedPosition(const RelativisticParticleSI& p,Double dt) {
 Vec end=p.position;
 const Double gamma=BoostFrameTransform::gammaFromProperVelocity(p.properVelocity);
 end.pmv(dt*SI::c/gamma,p.properVelocity);
 return end;
}
void ConservativeSourceCoupling::push(RelativisticParticleSI& p,const SIFieldSourceSet& sources,const BoostFrameTransform& frame,Double time,Double dt,unsigned steps,Double* prescribed,BorisWork* work,ParticleSubstepObserver* observer){auto& s=*impl_;auto& q=s.slot(p);
#ifdef APRL_HAS_GPU
 if(s.endpointReplay) {
   if (work || prescribed || observer || steps!=1 || s.trialTime!=time || s.trialDt!=dt ||
       s.trialSources!=&sources || s.trialFrame!=&frame || q.first.id!=p.id ||
       q.first.mass!=p.mass || q.first.charge!=p.charge || p.frozen)
     throw std::logic_error("Inconsistent endpoint-only committed orbit");
   for (int d=0;d<3;++d)
     if (q.first.position[d]!=p.position[d] || q.first.properVelocity[d]!=p.properVelocity[d])
       throw std::logic_error("Release state changed during endpoint replay");
   const auto& end=s.ordinaryStates.at(static_cast<std::size_t>(&q-s.slots.data()));
   for (int d=0;d<3;++d) {p.position[d]=end.x[d];p.properVelocity[d]=end.u[d];}
   q.last=p;q.replayed=true;
   return;
 }
#endif
 if(s.replay){if(!q.seen||q.time!=time||q.dt!=dt||q.states.size()!=steps+1)throw std::logic_error("Missing converged particle replay");for(unsigned a=0;a<3;++a)if(q.first.position[a]!=p.position[a]||q.first.properVelocity[a]!=p.properVelocity[a])throw std::logic_error("Release state changed during coupled replay");}
 else {
  if(!q.initialized){
#ifdef APRL_HAS_GPU
   if(s.predictorValid) {
    const auto i=static_cast<std::size_t>(&q-s.slots.data());
    bool match=i<s.onDevice.size() && s.onDevice[i] && q.dt==dt;
    for(unsigned d=0;match && d<3;++d)
     match=q.first.position[d]==p.position[d] &&
           q.first.properVelocity[d]==p.properVelocity[d];
    q.nextReady=match;
   }
#endif
   q.guess=q.nextReady ? q.last.position : predictedPosition(p,dt);
   q.initialized=true;
  }
  q.first=p;q.time=time;q.dt=dt;q.seen=true;++q.pushes;
  if(s.oneWay){q.usedE=Vec(0.);q.usedB=Vec(0.);}
  else if(q.nextReady){q.usedE=q.nextE;q.usedB=q.nextB;}
  else{q.usedE=s.electric(p.position,q.guess);q.usedB=s.magnetic(p.position,q.guess);}
  bool trial=false;
  const Double h=dt/steps;
#ifdef APRL_HAS_GPU
  const std::size_t slotIndex=static_cast<std::size_t>(&q-s.slots.data());
  trial=s.matchesTrial(slotIndex,p,sources,frame,time,dt,steps);
  if (slotIndex<s.trialReady.size()) s.trialReady[slotIndex]=0;
  if (!trial && slotIndex<s.trialRows.size()) s.trialRows[slotIndex]=std::numeric_limits<std::size_t>::max();
  if (trial) ++q.devicePushes;
#endif
  q.works.clear(); q.works.reserve(steps);
  if (trial) q.states[0]=p;
  else { q.states.clear(); q.states.reserve(steps+1); q.states.push_back(p); }
  for(unsigned n=0;n<steps;++n) {
   const auto before=p;
   Vec ee(0.),bb(0.);
#ifdef APRL_HAS_GPU
   if (trial) {
     bool inside=false;
     if (s.trialDipole.active)
       inside=s.trialDipole.inField(before.position[2],before.properVelocity[2],
           conservative_orbit::gamma(before.properVelocity),h,SI::c,time+(n+.5)*h);
     for (int d=0;d<3;++d) {
       ee[d]=s.trialDipole.active ? (inside ? s.trialDipole.e[d] : 0.) : s.seeds[slotIndex].externalE[d];
       p.position[d]=q.states[n+1].position[d]; p.properVelocity[d]=q.states[n+1].properVelocity[d];
     }
   } else
#endif
   {
     const Double g0=BoostFrameTransform::gammaFromProperVelocity(p.properVelocity);
     Vec point(p.position); point.pmv(.5*h*SI::c/g0,p.properVelocity);
     sources.addPrescribedBox(point,time+(n+.5)*h,frame,ee,bb);
     Vec e=q.usedE; e+=ee; Vec b=q.usedB; b+=bb;
     momentum(p.properVelocity,e,b,p.charge,p.mass,h,g0);
     const Double g1=BoostFrameTransform::gammaFromProperVelocity(p.properVelocity);
     Vec mean(before.properVelocity); mean+=p.properVelocity; p.position.pmv(h*SI::c/(g0+g1),mean);
   }
   // The residual needs grid work in native substep order. Only the
   // accepted trajectory consumes kinetic-energy and roundoff diagnostics.
   BorisWork w;
   w.gridWork=chargeWork(p.charge,q.usedE,before.position,p.position);
   w.prescribedWork=chargeWork(p.charge,ee,before.position,p.position);
   q.works.push_back(w);
   if (trial) q.states[n+1]=p; else q.states.push_back(p);
  }q.last=p;q.guess=p.position;
 }
 if(s.replay) {
  q.replayed=true;
  p=q.last;
  for(unsigned n=0;n<steps;++n) {
   auto& w=q.works[n];
   w.totalDeltaK=(long double)p.mass*SI::c*SI::c*
       deltaGamma(q.states[n].properVelocity,q.states[n+1].properVelocity);
   w.roundoffResidual=w.totalDeltaK-w.gridWork-w.prescribedWork;
   w.absoluteWork=std::abs(w.gridWork)+std::abs(w.prescribedWork);
   if(work)work->add(w);
   if(prescribed)*prescribed+=static_cast<Double>(w.prescribedWork);
   if(observer)observer->observe(q.states[n],q.states[n+1],time+n*(dt/steps),time+(n+1)*(dt/steps),&w);
  }
  if(ParticleMomentumProbe::selected(time))ParticleMomentumProbe::record(q.first,p,q.usedE,q.usedB,time,dt);
  if(ParticleForceProbe::selected(q.first.sourceId))ParticleForceProbe::record(s.completedStep+1,s.rank,q.first,p,q.usedE,q.usedB,time,dt,steps,q.states,q.works,sources,frame);
 }
}
#ifdef APRL_HAS_GPU
bool ConservativeSourceCoupling::Impl::gatherResidentChords() {
  const auto rows=trialOrbits.resident().count;
  if (!rows || rows!=gatherSlots.size()) return false;
  const auto& g=fields->geometry();
  const double h[]={g.dx,g.dy,g.dz};
  const std::size_t cells[]={g.nx,g.ny,g.nz};
  Vec lo(std::numeric_limits<double>::max()),hi(-std::numeric_limits<double>::max());
  std::size_t row=0;
  for (std::size_t i=0;i<slots.size();++i) {
    const auto& q=slots[i];
    if (!q.seen) continue;
    if (row>=rows || gatherSlots[row]!=i || i>=trialRows.size() || trialRows[i]!=row) return false;
    ++row;
    for (unsigned d=0;d<3;++d) {
      const double a=q.first.position[d],b=q.last.position[d];
      if (!(std::abs(b-a)<=h[d])) return false;
      lo[d]=std::min(lo[d],std::min(a,b));
      hi[d]=std::max(hi[d],std::max(a,b));
    }
  }
  if (row!=rows) return false;
  gpu::GatherBox box;
  for (unsigned d=0;d<3;++d) {
    // Bound both rounded expressions x + delta and ((a+b)/2-origin)/h.
    // One extra cell covers the unit-length chord and either Yee stagger.
    if (std::max(std::abs(lo[d]),std::abs(hi[d]))>std::numeric_limits<double>::max()*.5) return false;
    const double low=std::floor((lo[d]-origin[d])/h[d]-1.)-(d==1?0:1);
    const double high=std::floor((hi[d]-origin[d])/h[d]+1.)+(d==1?1:2);
    if (!(low>=0. && high<double(cells[d])) || cells[d]>=std::numeric_limits<int>::max()) return false;
    box.first[d]=static_cast<int>(low);
    box.last[d]=static_cast<int>(high);
  }
  // A wide envelope can make a usual per-particle gather cheaper.
  const std::size_t width=box.last[0]-box.first[0]+1;
  const std::size_t height=box.last[1]-box.first[1]+1;
  const std::size_t depth=box.last[2]-box.first[2]+1;
  // Transfer at most one chord's worth of field data per avoided chord upload.
  if (width>rows/height/depth) return false;
  gatherResults.resize(rows);
  if (!gpu::gatherBinomialXZ(*fields,old.data(),box,nullptr,gatherResults.data(),rows,
                             &trialOrbits,&origin[0])) return false;
  residentGatherChords+=rows;
  return true;
}

bool ConservativeSourceCoupling::Impl::gatherHostChords(const std::vector<RelativisticParticleSI>* initial,double dt,bool deviceFirst) {
  const auto& g=fields->geometry();
  const double spacing[3]={g.dx,g.dy,g.dz};
  const std::size_t cells[3]={g.nx,g.ny,g.nz};
  const int limit=std::numeric_limits<int>::max();
  if (g.nx>=limit || g.ny>=limit || g.nz>=limit) return false;
  gpu::GatherBox box={{limit,limit,limit},{-1,-1,-1}};
  gatherChords.clear();
  gatherSlots.clear();
  const auto count=initial ? initial->size() : slots.size();
  for (std::size_t n=0;n<count;++n) {
    std::size_t indexInSlots=n;
    if (initial) {
      const auto& p=(*initial)[n];
      if (p.frozen) continue;
      const auto found=index.find(p.id);
      if (found==index.end() || slots[found->second].initialized) continue;
      indexInSlots=found->second;
      auto& slot=slots[indexInSlots];
      slot.first.position=p.position;
      slot.first.properVelocity=p.properVelocity;
      slot.last.position=predictedPosition(p,dt);
      slot.dt=dt;
    } else if (!slots[n].seen) continue;
    const auto& slot=slots[indexInSlots];
    gpu::GatherChord chord;
    chord.slot=indexInSlots;
    int first[3],last[3];
    bool interior=true;
    for (int d=0;d<3;++d) {
      const double a=slot.first.position[d], b=slot.last.position[d];
      const double x=(a-origin[d])/spacing[d], v=(b-a)/spacing[d];
      const double middle=((a+b)*.5-origin[d])/spacing[d];
      // Keep the host clipping, end continuation, and exchanged collars
      // whenever any visited native value might lie outside the slab. Check
      // the independently rounded magnetic midpoint at both Yee staggers.
      if (!std::isfinite(x) || !std::isfinite(middle) || !(std::abs(v)<=1.)) {
        interior=false; break;
      }
      const bool smooth=(d!=1);
      const double low=std::floor(std::min(std::min(x,x+v),middle-.5))-(smooth?1:0);
      const double high=std::floor(std::max(std::max(x,x+v),middle))+(smooth?2:1);
      if (low<0. || high>=static_cast<double>(cells[d])) {interior=false; break;}
      chord.start[d]=x; chord.delta[d]=v; chord.middle[d]=middle;
      first[d]=static_cast<int>(low); last[d]=static_cast<int>(high);
    }
    if (!interior) continue;
    for (int d=0;d<3;++d) {
      box.first[d]=std::min(box.first[d],first[d]);
      box.last[d]=std::max(box.last[d],last[d]);
    }
    gatherChords.push_back(chord);
    gatherSlots.push_back(indexInSlots);
  }
  if (gatherChords.size()<128) return false;
  const bool defer=initial && deviceFirst && startsReady && gatherSlots.size()==slots.size();
  if (!defer) gatherResults.resize(gatherChords.size());
  if (!gpu::gatherBinomialXZ(*fields,old.data(),box,gatherChords.data(),
                             defer?nullptr:gatherResults.data(),gatherChords.size(),&trialOrbits)) return false;
  initialFieldsDeferred=defer;
  return true;
}

void ConservativeSourceCoupling::Impl::gatherInterior(const std::vector<RelativisticParticleSI>* initial,double dt,bool deviceFirst) {
  predictorValid=false;
  initialFieldsDeferred=false;
  onDevice.clear();
  const bool candidate=residentTrialReady && !initial;
  residentTrialReady=false;
  if (oneWay || !transverseXBinomial3 || slots.size()<128 || !gpu::enabled()) return;
  if (!(candidate && gatherResidentChords()) && !gatherHostChords(initial,dt,deviceFirst)) return;
  onDevice.assign(slots.size(),0);
  for (std::size_t n=0;n<gatherSlots.size();++n) {
    auto& slot=slots[gatherSlots[n]];
    if (!initialFieldsDeferred) for (int d=0;d<3;++d) {
      slot.nextE[d]=gatherResults[n].electric[d];
      slot.nextB[d]=gatherResults[n].magnetic[d];
    }
    // A prediction becomes ready only when the actual pusher supplies the
    // same starting point, time increment and complete predicted chord.
    slot.nextReady=!initial;
    onDevice[gatherSlots[n]]=1;
  }
  predictorValid=(initial!=nullptr);
}
#endif
std::array<Double,4> ConservativeSourceCoupling::localResidual() {
  auto& s = *impl_;
  Double force = 0., defect = 0., scale = 0., calls = 0.;
#ifdef APRL_HAS_GPU
  if (s.ordinaryTrial) {
    // The native CPU expressions use binary80 for each work operation,
    // followed by a binary64 conversion after each ordered accumulation.
    gpu::ResidualReduction reduction={s.trialDt,SI::c,{}};
    const auto count=s.slots.size();
    if (std::numeric_limits<long double>::digits==64 &&
        std::numeric_limits<long double>::max_exponent>=4096 && std::fegetround()==FE_TONEAREST &&
        gpu::gatherBinomialXZ(*s.fields,s.old.data(),s.ordinaryBox,nullptr,nullptr,count,
                              &s.trialOrbits,&s.origin[0],&reduction)) {
      s.ordinaryResidualDone=true;
      s.residentGatherChords+=count; s.reducedResidualRows+=count;
      return {{reduction.local[0],reduction.local[1],reduction.local[2],reduction.local[3]}};
    }
    s.materializeOrdinary(false);
  }
  s.gatherInterior(nullptr,0.);
#endif
  const auto gather = [&](std::size_t i) {
#ifdef APRL_HAS_GPU
    if (!s.onDevice.empty() && s.onDevice[i]) return;
#endif
    auto& slot=s.slots[i];
    slot.nextE = s.electric(slot.first.position, slot.last.position);
    slot.nextB = s.magnetic(slot.first.position, slot.last.position);
    slot.nextReady = true;
  };
  const auto accumulate = [&](const Impl::Slot& slot) {
    Vec de = slot.nextE, db = slot.nextB;
    de -= slot.usedE;
    db -= slot.usedB;
    force = std::max(force, std::abs(slot.first.charge / slot.first.mass) *
        slot.dt / SI::c * (std::sqrt(de.norm2()) + SI::c * std::sqrt(db.norm2())));
    defect += std::abs(chargeWork(slot.first.charge, de, slot.first.position, slot.last.position));
    for (const auto& work : slot.works) scale += std::abs(work.gridWork);
    scale += std::abs(chargeWork(slot.first.charge, slot.nextE, slot.first.position, slot.last.position));
  };

  // Each gather reads the exchanged fields and writes only its particle slot.
  // Sum the defects in particle and substep order to preserve the stopping test.
  const bool parallel = !s.oneWay && s.slots.size() >= 32 && computeThreadCount() > 1;
  if (parallel) {
    std::exception_ptr gatherError;
    std::size_t firstError = s.slots.size();
#ifdef APRL_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(computeThreadCount())
#endif
    for (std::size_t i = 0; i < s.slots.size(); ++i) {
      if (!s.slots[i].seen) continue;
      try {
        gather(i);
      } catch (...) {
#ifdef APRL_HAS_OPENMP
#pragma omp critical(aprl_residual_gather_error)
#endif
        {
          if (i < firstError) {
            firstError = i;
            gatherError = std::current_exception();
          }
        }
      }
    }
    if (gatherError) std::rethrow_exception(gatherError);
  }
  for (std::size_t i=0;i<s.slots.size();++i) {
    const auto& slot=s.slots[i];
    if (!slot.seen) continue;
    calls += 1;
    if (s.oneWay) continue;
    if (!parallel) gather(i);
    accumulate(slot);
  }
  return {{force, defect, scale, calls}};
}
void ConservativeSourceCoupling::recordConstraint(const Vec& a,const Vec& b,Double charge,bool carrier){impl_->constraints.push_back({a,b,charge,carrier});}
void ConservativeSourceCoupling::recordActiveSegment(const Vec& a,const Vec& b,Double charge){auto& s=*impl_;if(s.exitAudit.is_open()||s.oneWay)s.activeSegments.push_back({a,b,charge,false});}
void ConservativeSourceCoupling::recordLongitudinalHandoff(std::uint64_t id,const Vec& crossing,bool carrier){
 if(!carrier)return;auto& s=*impl_;const auto found=s.index.find(id);if(found==s.index.end())throw std::logic_error("Longitudinal handoff has no coupled orbit");const auto& q=s.slots[found->second];s.longitudinalHandoffs.push_back({crossing,q.last.position,q.first.charge,true});
}
std::array<long double,8> ConservativeSourceCoupling::finalizeConstraints(){auto& s=*impl_;s.newHalo.exchange(*s.fields,s.comm,false,s.wide()?s.depth():1);std::array<long double,8> out{};for(const auto& q:s.constraints){const Vec e=s.electric(q.begin,q.end,false);const auto work=-chargeWork(q.charge,e,q.begin,q.end);const unsigned i=q.carrier?3:0;out[i]+=work;out[i+1]+=std::abs(work);out[i+2]+=1;}long double held=0.;
 for(const auto& q:s.longitudinalHandoffs){const auto path=clipOpenOrbit(s.fields->geometry(),s.origin,q.begin,q.end,&s.newHalo);if(path.valid){const Vec e=s.electric(path.begin,path.end,false);out[7]+=chargeWork(q.charge,e,path.begin,path.end);}}
 long double active=0.,passive[3]={},passiveAbsolute=0.;if(s.exitAudit.is_open()||s.oneWay)for(const auto& q:s.activeSegments){const Vec e=s.electric(q.begin,q.end,false);const auto work=chargeWork(q.charge,e,q.begin,q.end);active+=work;if(s.oneWay){passiveAbsolute+=std::abs(work);for(unsigned a=0;a<3;++a)passive[a]+=(long double)q.charge*e[a]*((long double)q.end[a]-q.begin[a]);}}
 if(s.oneWay){if(!std::isfinite(active)||!std::isfinite(passiveAbsolute)||!std::isfinite(passive[0])||!std::isfinite(passive[1])||!std::isfinite(passive[2]))throw std::runtime_error("Nonfinite one-way passive work");s.oneWayLog<<s.completedStep<<','<<active<<','<<-active<<','<<passiveAbsolute<<','<<passive[0]<<','<<passive[1]<<','<<passive[2]<<','<<s.activeSegments.size()<<'\n';if(!s.oneWayLog)throw std::runtime_error("Cannot write one-way source work log");
  // A separate passive trace preserves the actual-force v1 probe semantics:
  // its grid fields remain zero. These fields are sampled only after the
  // Maxwell current source and the physical boundary were really committed.
  if(s.virtualForceLog.is_open())for(const auto& q:s.slots)if(q.replayed&&ParticleForceProbe::selected(q.first.sourceId)){
   const Vec e=s.electric(q.first.position,q.last.position),b=s.magnetic(q.first.position,q.last.position);long double component[3],total=0.;for(unsigned a=0;a<3;++a){component[a]=(long double)q.first.charge*e[a]*((long double)q.last.position[a]-q.first.position[a]);total+=component[a];if(!std::isfinite(e[a])||!std::isfinite(b[a])||!std::isfinite(component[a]))throw std::runtime_error("Nonfinite one-way virtual force");}
   auto& log=s.virtualForceLog;log<<s.completedStep<<','<<q.first.sourceId<<','<<q.first.id<<','<<q.time<<','<<q.dt<<','<<q.first.charge<<','<<q.first.mass<<','<<q.first.weight;
   for(unsigned a=0;a<3;++a)log<<','<<q.first.position[a];for(unsigned a=0;a<3;++a)log<<','<<q.last.position[a];for(unsigned a=0;a<3;++a)log<<','<<q.first.properVelocity[a];for(unsigned a=0;a<3;++a)log<<','<<q.last.properVelocity[a];for(unsigned a=0;a<3;++a)log<<','<<e[a];for(unsigned a=0;a<3;++a)log<<','<<b[a];for(unsigned a=0;a<3;++a)log<<','<<component[a];log<<','<<-total<<'\n';
  }if(s.virtualForceLog.is_open()&&!s.virtualForceLog)throw std::runtime_error("Cannot write one-way virtual force log");
 }
 const auto& f=*s.fields;const auto& g=f.geometry();const long double v=(long double)g.dt*g.dx*g.dy*g.dz;
 const YeeComponent* field[2]={&f.ex(),&f.ey()};const YeeComponent* current[2]={&f.jx(),&f.jy()};
 for(unsigned face=0;face<2;++face)if((face==0&&s.rank==0)||(face==1&&s.rank+1==s.size)) {
  const auto k=face==0?0:g.nz;
  for(unsigned a=0;a<2;++a)for(std::size_t j=s.cy;j<g.ny-s.cy+(a==0);++j)for(std::size_t i=s.cx;i<g.nx-s.cx+(a==1);++i) {
   long double weight=1.;if(a==0&&(j==s.cy||j==g.ny-s.cy))weight*=.5;if(a==1&&(i==s.cx||i==g.nx-s.cx))weight*=.5;
   held+=v*weight*(*current[a])(i,j,k)*((long double)s.old[a](i,j,k)+(*field[a])(i,j,k))/2;
  }
 }
 out[6]=held;
 if(s.exitAudit.is_open())s.exitAudit<<s.completedStep<<','<<active<<','<<-out[0]<<','<<-out[3]<<','<<held<<','<<out[7]<<','<<s.activeSegments.size()<<'\n';if(s.exitAudit.is_open()&&!s.exitAudit)throw std::runtime_error("Cannot write source exit audit");s.activeSegments.clear();s.longitudinalHandoffs.clear();s.constraints.clear();return out;}
void ConservativeSourceCoupling::finish(std::size_t step,unsigned iterations,Double force,Double work){auto& s=*impl_;
#ifdef APRL_HAS_GPU
 s.completedDevicePushes+=deviceTrialPushes();
 s.ordinaryTotalPushes+=s.ordinaryStepPushes;
#endif
 s.completedStep=step;unsigned long long tries=0,commits=0;
#ifdef APRL_HAS_GPU
 tries+=s.ordinaryStepPushes;
#endif
 for(const auto& q:s.slots){tries+=q.pushes;commits+=q.replayed?1:0;}s.log<<step<<','<<iterations<<','<<force<<','<<work<<','<<tries<<','<<commits<<'\n';if(!s.log)throw std::runtime_error("Cannot write source coupling step");}
void ConservativeSourceCoupling::close(std::size_t step){auto& s=*impl_;
#ifdef APRL_HAS_GPU
 if(gpu::enabled())
   std::cout<<"GPU resident current subsegments on rank "<<s.rank<<": "<<(s.previousPartitionSegments+(s.shapedCurrent?s.shapedCurrent->residentSegments():0))<<'\n';
 if(gpu::enabled()) std::cout<<"GPU conservative trial pushes on rank "<<s.rank<<": "<<s.completedDevicePushes<<'\n';
 if(gpu::enabled()) std::cout<<"GPU certified interior trial particles on rank "<<s.rank<<": "<<s.ordinaryTotalPushes-s.checkedBoundaryRows<<'\n'
   <<"GPU trial rows sent to physical boundary checks on rank "<<s.rank<<": "<<s.checkedBoundaryRows<<'\n'
   <<"GPU trial rows read for limited deposit scratch on rank "<<s.rank<<": "<<s.limitedDepositRows<<'\n'
   <<"GPU endpoint-only committed particles on rank "<<s.rank<<": "<<s.endpointReplayRows<<'\n'
   <<"GPU committed particles reusing converged current on rank "<<s.rank<<": "<<s.reusedCurrentRows<<'\n';
 if(gpu::enabled()) std::cout<<"Local electric source updates on rank "<<s.rank<<": "<<s.localSourcePasses
    <<", on GPU: "<<s.deviceSourcePasses<<", component visits: "<<s.localSourcePoints<<'\n';
 if(gpu::enabled()) std::cout<<"GPU reduced residual particles on rank "<<s.rank<<": "<<s.reducedResidualRows<<'\n';
 if(gpu::enabled()) std::cout<<"GPU resident residual chords on rank "<<s.rank<<": "<<s.residentGatherChords<<'\n';
#endif
 s.log.flush();if(!s.log)throw std::runtime_error("Cannot flush source coupling log");s.log.close();std::ofstream f(s.path+".complete");f<<"1 "<<step<<'\n';if(!f)throw std::runtime_error("Cannot complete source coupling log");if(s.exitAudit.is_open()){s.exitAudit.flush();if(!s.exitAudit)throw std::runtime_error("Cannot flush source exit audit");s.exitAudit.close();std::ofstream mark(s.auditPath+".complete");mark<<"1 "<<step<<'\n';if(!mark)throw std::runtime_error("Cannot complete source exit audit");}
 if(s.oneWay){s.oneWayLog.flush();if(!s.oneWayLog)throw std::runtime_error("Cannot flush one-way source log");s.oneWayLog.close();std::ofstream mark(s.oneWayPath+".complete");mark<<"1 "<<step<<'\n';if(!mark)throw std::runtime_error("Cannot complete one-way source log");if(s.virtualForceLog.is_open()){s.virtualForceLog.flush();if(!s.virtualForceLog)throw std::runtime_error("Cannot flush one-way virtual force log");s.virtualForceLog.close();std::ofstream virtualMark(s.virtualForcePath+".complete");virtualMark<<"1 "<<step<<'\n';if(!virtualMark)throw std::runtime_error("Cannot complete one-way virtual force log");}}
}
}
