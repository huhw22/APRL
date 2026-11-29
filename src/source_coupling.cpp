#include "source_coupling.h"
#include "source_coupling_math.h"
#include "compute_threads.h"
#include "forward_planar_orbit.h"
#include "longitudinal_shape.h"
#include "work_matched_planar.h"
#include "particle_momentum_probe.h"
#include "particle_force_probe.h"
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
 enum class ForwardRoute : unsigned char {
   Unused, AnalyticOrDrift, FringeBoris, OtherBoris
 };
 struct Slot {RelativisticParticleSI first,last;Vec guess=Vec(0.),usedE=Vec(0.),usedB=Vec(0.),nextE=Vec(0.),nextB=Vec(0.);bool seen=false,initialized=false,replayed=false,nextReady=false;unsigned pushes=0;Double time=0.,dt=0.;std::vector<RelativisticParticleSI> states;std::vector<BorisWork> works;
   Vec leapfrogEnd=Vec(0.);
   long double auditPrescribedWork=0.;
   ForwardRoute forwardRoute=ForwardRoute::Unused;
 };
 struct Constraint {Vec begin,end;Double charge;bool carrier;};
 bool leapfrog=false;
 bool leapfrogDiagnostic=false;
 unsigned splitSteps=1;
 unsigned fringeSteps=0;
 bool localMagnetSubsteps=false;
 unsigned radiationSamples=0;
 bool splitExternal() const { return splitSteps>1 || fringeSteps>0 || localMagnetSubsteps; }
 prescribed_orbit::BoostedPlanarUndulator forwardPlanar;
 unsigned long long forwardAccepted=0,forwardFringe=0,forwardOther=0;
 void reportForwardPlanar(std::size_t step,bool final) const {
   std::ostringstream message;
   message<<"[forward-planar-orbit] "<<(final?"final ":"")<<"step="<<step
     <<" rank="<<rank<<" cpu_analytic_or_drift="<<forwardAccepted
     <<" cpu_fringe_boris="<<forwardFringe<<" cpu_other_boris="<<forwardOther
     <<" gpu_committed=0";
   std::cout<<message.str()<<'\n';
 }
 std::array<YeeComponent,3> savedMagnetic;
 bool quintic=false,linearNotch=false,linearBinomial3=false,transverseXBinomial3=false,compact=false,oneWay=false;std::unique_ptr<longitudinal_shape::Current> shapedCurrent;
 bool wide()const{return quintic||linearNotch||linearBinomial3;}
 // Two layers cover exact nonzero F3 support. Retain one more native layer
 // for IEEE world/local normalization and exact-zero interpolation corners.
 unsigned depth()const{return linearBinomial3&&compact?3:8;}
 void checkCompactChord(const Vec& a,const Vec& b)const{
  if(depth()>=8)return;const auto& g=fields->geometry();const double distance=std::abs(b[2]-a[2]),tolerance=128*std::numeric_limits<double>::epsilon()*std::max(g.dz,std::max(std::abs(origin[2]),std::max(std::abs(a[2]),std::abs(b[2]))));
  if(!std::isfinite(distance)||distance>g.dz+tolerance)throw std::out_of_range("Compact binomial3 gather requires at most one-cell longitudinal motion");
 }
 longitudinal_shape::Shape shape()const{return linearBinomial3?longitudinal_shape::Shape::LinearBinomial3:(linearNotch?longitudinal_shape::Shape::LinearNotch:longitudinal_shape::Shape::QuinticCompensated);}
 Vec electric(const Vec& a,const Vec& b,bool open=true,bool integerField=false){
  if(!wide())return open?openOrbitElectric(*fields,&old,origin,a,b,&newHalo,&oldHalo):orbitElectric(*fields,&old,origin,a,b,&newHalo,&oldHalo);
  checkCompactChord(a,b);
  const auto path=open?clipOpenOrbit(fields->geometry(),origin,a,b,&newHalo):OpenOrbit();
  const Vec& first=open?path.begin:a;const Vec& last=open?path.end:b;if(open&&!path.valid)throw std::out_of_range("Quintic active orbit outside domain");
  Vec result(0.);const YeeComponent* e[3]={&fields->ex(),&fields->ey(),&fields->ez()};
  longitudinal_shape::weights(fields->geometry(),origin,first,last,[&](unsigned d,long long i,long long j,long long k,double w){const auto& v=*e[d];if(i<0||j<0||i>=static_cast<long long>(v.nx())||j>=static_cast<long long>(v.ny()))return;if((k<0&&!newHalo.hasLower())||(k>=static_cast<long long>(v.nz())&&!newHalo.hasUpper()))return;if(integerField)result[d]+=w*newHalo.value(v,d,i,j,k);else result[d]+=.5*w*(newHalo.value(v,d,i,j,k)+oldHalo.value(old[d],d,i,j,k));},shape(),transverseXBinomial3);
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
 std::ofstream log,oneWayLog,virtualForceLog,planarWorkAudit;std::string path,oneWayPath,virtualForcePath;unsigned long long trialPushes=0,committedPushes=0;
 explicit Impl(MPI_Comm c,const std::string& dir):comm(c){MPI_Comm_rank(c,&rank);MPI_Comm_size(c,&size);std::ostringstream p;p<<dir<<"/source-coupling-rank-"<<std::setw(5)<<std::setfill('0')<<rank;path=p.str();log.open(path+".csv");if(!log)throw std::runtime_error("Cannot open source-coupling log");log<<std::setprecision(18)<<"step,iterations,self_force_defect,relative_fixed_point_work_defect,trial_pushes,committed_pushes\n";const char* audit=std::getenv("APRL_SOURCE_EXIT_AUDIT");if(audit&&std::string(audit)!="0"){auditPath=dir+"/source-exit-rank-"+p.str().substr(p.str().size()-5);exitAudit.open(auditPath+".csv");if(!exitAudit)throw std::runtime_error("Cannot open source exit audit");exitAudit<<std::setprecision(21)<<"step,active_deposited_chord_work_J,frozen_deposited_chord_work_J,carrier_deposited_chord_work_J,held_global_z_node_work_J,handoff_reclassified_work_J,active_segments\n";}}
 Slot& slot(const RelativisticParticleSI& p){const auto& map=index;auto i=map.find(p.id);if(i!=map.end())return slots[i->second];
#ifdef APRL_HAS_OPENMP
 if(omp_in_parallel())throw std::logic_error("Unseeded parallel source-coupling particle");
#endif
 index.emplace(p.id,slots.size());slots.emplace_back();return slots.back();}
};
ConservativeSourceCoupling::ConservativeSourceCoupling(MPI_Comm c,const std::string& directory,bool quintic,bool linearNotch,bool linearBinomial3,bool compact,bool oneWayDiagnostic,bool transverseXBinomial3,bool leapfrog):impl_(new Impl(c,directory)){if(static_cast<unsigned>(quintic)+static_cast<unsigned>(linearNotch)+static_cast<unsigned>(linearBinomial3)>1)throw std::invalid_argument("Ambiguous longitudinal source shape");impl_->quintic=quintic;impl_->linearNotch=linearNotch;impl_->linearBinomial3=linearBinomial3;impl_->compact=compact;impl_->oneWay=oneWayDiagnostic;impl_->leapfrog=leapfrog;
 if(transverseXBinomial3 && !linearBinomial3)throw std::invalid_argument("Transverse three-point source requires longitudinal linear-binomial3");
 impl_->transverseXBinomial3=transverseXBinomial3;
 const char* audit=std::getenv("APRL_PLANAR_WORK_AUDIT");
 const int localAudit=audit && std::string(audit)=="1";
 int auditRanks=0;
 auto& s=*impl_;
 MPI_Allreduce(&localAudit,&auditRanks,1,MPI_INT,MPI_SUM,c);
 if(auditRanks!=0 && auditRanks!=s.size)
   throw std::invalid_argument("APRL_PLANAR_WORK_AUDIT must agree on every MPI rank");
 if(auditRanks) {
   if(!transverseXBinomial3 || oneWayDiagnostic)
     throw std::invalid_argument("Planar work audit requires the matched x/z F3 source and self-consistent feedback");
   std::ostringstream file;
   file<<directory<<"/planar-work-rank-"<<std::setw(5)<<std::setfill('0')<<s.rank<<".csv";
   s.planarWorkAudit.open(file.str());
   if(!s.planarWorkAudit) throw std::runtime_error("Cannot open planar work audit");
   s.planarWorkAudit<<std::setprecision(21)<<"step,particles,grid_work_J,prescribed_work_J,"
     "kinetic_change_J,signed_defect_J,absolute_defect_J,absolute_grid_work_J,absolute_orbit_defect_J\n";
 }
 if(oneWayDiagnostic){auto& s=*impl_;std::ostringstream suffix;suffix<<std::setw(5)<<std::setfill('0')<<s.rank;s.oneWayPath=directory+"/one-way-source-rank-"+suffix.str();s.oneWayLog.open(s.oneWayPath+".csv");if(!s.oneWayLog)throw std::runtime_error("Cannot open one-way source work log");s.oneWayLog<<std::setprecision(21)<<"step,passive_grid_work_J,controller_work_J,absolute_passive_grid_work_J,passive_x_J,passive_y_J,passive_z_J,active_segments\n";
  if(ParticleForceProbe::enabled()){s.virtualForcePath=directory+"/one-way-virtual-force-rank-"+suffix.str();s.virtualForceLog.open(s.virtualForcePath+".csv");if(!s.virtualForceLog)throw std::runtime_error("Cannot open one-way virtual force log");s.virtualForceLog<<std::setprecision(21)<<"step,source_id,runtime_id,time_box_s,dt_box_s,charge_C,mass_kg,weight,x0_m,y0_m,z0_m,x1_m,y1_m,z1_m,ux0,uy0,uz0,ux1,uy1,uz1,virtual_Ex_Vpm,virtual_Ey_Vpm,virtual_Ez_Vpm,virtual_Bx_T,virtual_By_T,virtual_Bz_T,virtual_work_x_J,virtual_work_y_J,virtual_work_z_J,controller_work_J\n";}
 }
}
ConservativeSourceCoupling::~ConservativeSourceCoupling()=default;
bool ConservativeSourceCoupling::planarWorkAuditEnabled() const {
  return impl_->planarWorkAudit.is_open();
}
void ConservativeSourceCoupling::reconfigurePartition(){auto& s=*impl_;
 s.shapedCurrent.reset();s.fields=nullptr;s.index.clear();s.slots.clear();s.constraints.clear();s.activeSegments.clear();s.longitudinalHandoffs.clear();}
void ConservativeSourceCoupling::begin(EBFieldGrid& f,const Vec& origin,const std::vector<RelativisticParticleSI>& p,unsigned cx,unsigned cy,unsigned fringeSteps){auto& s=*impl_;s.fringeSteps=fringeSteps;s.cx=cx;s.cy=cy;s.fields=&f;s.origin=origin;s.old[0]=f.ex();s.old[1]=f.ey();s.old[2]=f.ez();s.oldHalo.exchange(f,s.comm,false,s.wide()?s.depth():1);if(s.wide()&&!s.shapedCurrent)s.shapedCurrent.reset(new longitudinal_shape::Current(f,s.comm,s.shape(),s.depth(),s.transverseXBinomial3,true));s.magneticHalo.exchange(f,s.comm,true,(s.linearNotch||s.linearBinomial3)?s.depth():1);s.index.clear();s.slots.clear();s.slots.reserve(p.size()+32);for(const auto& q:p){s.index.emplace(q.id,s.slots.size());s.slots.emplace_back();}s.constraints.clear();s.activeSegments.clear();s.longitudinalHandoffs.clear();s.trialPushes=s.committedPushes=0;s.replay=false;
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
}
void ConservativeSourceCoupling::setReplay(bool enabled){
 impl_->replay=enabled;if(enabled&&impl_->shapedCurrent)impl_->shapedCurrent->clear();}
void ConservativeSourceCoupling::exchangeCandidate(){
 auto& s=*impl_;
 s.newHalo.exchange(*s.fields,s.comm,false,s.wide()?s.depth():1);
}
void ConservativeSourceCoupling::swapElectric(){auto& s=*impl_;using std::swap;swap(s.fields->ex(),s.old[0]);swap(s.fields->ey(),s.old[1]);swap(s.fields->ez(),s.old[2]);}
void ConservativeSourceCoupling::applyCurrentSource(Double sign){auto& s=*impl_;auto& f=*s.fields;const auto& g=f.geometry();YeeComponent* e[3]={&f.ex(),&f.ey(),&f.ez()};const YeeComponent* j[3]={&f.jx(),&f.jy(),&f.jz()};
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
bool ConservativeSourceCoupling::explicitLeapfrog() const { return impl_->leapfrog; }

void ConservativeSourceCoupling::saveLeapfrogMagnetic(EBFieldGrid& fields) {
 auto& s=*impl_;
 s.savedMagnetic[0]=fields.bx();
 s.savedMagnetic[1]=fields.by();
 s.savedMagnetic[2]=fields.bz();
}


void ConservativeSourceCoupling::swapLeapfrogMagnetic() {
 auto& s=*impl_;
 using std::swap;
 swap(s.fields->bx(),s.savedMagnetic[0]);
 swap(s.fields->by(),s.savedMagnetic[1]);
 swap(s.fields->bz(),s.savedMagnetic[2]);
}

void ConservativeSourceCoupling::beginLeapfrog(EBFieldGrid& fields,const Vec& origin,
    const std::vector<RelativisticParticleSI>& particles,unsigned cx,unsigned cy,
    unsigned splitSteps,bool ledger,bool diagnostic,unsigned fringeSteps,
    bool localMagnetSubsteps,unsigned radiationSamples) {
 auto& s=*impl_;
 s.fields=&fields;
 s.origin=origin;
 s.cx=cx;
 s.cy=cy;
 s.leapfrogDiagnostic=diagnostic;
 s.splitSteps=splitSteps;
 s.fringeSteps=fringeSteps;
 s.localMagnetSubsteps=localMagnetSubsteps;
 s.radiationSamples=radiationSamples;
 s.forwardPlanar={};
 // Preserve the native B half-level for Ampere and all field diagnostics.
 // The arithmetic center is the split Faraday value in the interior.
 {
 const YeeComponent* future[3]={&fields.bx(),&fields.by(),&fields.bz()};
 for(unsigned d=0;d<3;++d) {
   auto* central=s.savedMagnetic[d].data();
   const auto* next=future[d]->data();
   const auto count=s.savedMagnetic[d].size();
#pragma omp parallel for schedule(static) if(computeThreadCount()>1)
   for(std::size_t i=0;i<count;++i) central[i]=0.5*(central[i]+next[i]);
 }
 swapLeapfrogMagnetic();
 }
 s.magneticHalo.exchange(fields,s.comm,true,s.depth());
 s.newHalo.exchange(fields,s.comm,false,s.depth());
 if(ledger || s.planarWorkAudit.is_open()) {
   s.old[0]=fields.ex();
   s.old[1]=fields.ey();
   s.old[2]=fields.ez();
   s.oldHalo.exchange(fields,s.comm,false,s.depth());
 }
 if(!s.shapedCurrent)
   s.shapedCurrent.reset(new longitudinal_shape::Current(fields,s.comm,s.shape(),s.depth(),
       s.transverseXBinomial3,true));
 s.shapedCurrent->clear();

 s.index.clear();
 s.slots.clear();
 s.index.reserve(particles.size()+32);
 s.slots.reserve(particles.size()+32);
 for(const auto& p:particles) {
   s.index.emplace(p.id,s.slots.size());
   s.slots.emplace_back();
 }
 s.constraints.clear();
 s.activeSegments.clear();
 s.longitudinalHandoffs.clear();
 s.trialPushes=s.committedPushes=0;
 s.replay=false;
}

void ConservativeSourceCoupling::configureForwardPlanar(const SIFieldSourceSet& sources,
    const BoostFrameTransform& frame) {
 auto& s=*impl_;
 if(!s.fringeSteps) return;
 const auto* magnet=sources.solePrescribedPlanarUndulator();
 if(!magnet)
   throw std::invalid_argument("Forward planar orbit requires one prescribed planar undulator");
 magnet->copyPlanarCoefficients(s.forwardPlanar.magnet);
 s.forwardPlanar.boxOrigin=frame.boxZOrigin();
 s.forwardPlanar.labOrigin=frame.labZOrigin();
 s.forwardPlanar.gamma=frame.gamma();
 s.forwardPlanar.gammaBetaC=frame.gammaBeta()*frame.c0();
}

namespace {
void signedBorisKick(RelativisticParticleSI& p,const Vec& electric,const Vec& magnetic,double duration) {
 if(duration==0.) return;
 RelativisticBorisPusher::pushMomentum(p.properVelocity,electric,magnetic,
     duration<0. ? -p.charge : p.charge,p.mass,std::abs(duration));
}

void observeAnalyticOrbit(const forward_planar_orbit::AcceptedOrbit& orbit,
    RelativisticParticleSI before, const RelativisticParticleSI& endpoint,
    Double time, Double dt, unsigned samples, ParticleSubstepObserver& observer) {
  if (!samples)
    throw std::logic_error("Analytic LW screen requires a positive sample count");
  // A field-free external step can radiate only in the initial segment
  // carrying the self-field kicks. The remaining proper velocity is constant.
  const unsigned intervals = orbit.isDrift() ? 1u : samples;
  Double segmentStart = time;
  for (unsigned i=0; i<intervals; ++i) {
    const bool last = i+1==samples;
    const Double elapsed = last ? dt : dt*(static_cast<Double>(i+1)/samples);
    const Double segmentEnd = time+elapsed;
    if (!(segmentEnd>segmentStart))
      throw std::runtime_error("Analytic LW trajectory sampling is below time precision");
    RelativisticParticleSI after(endpoint);
    if (!last) {
      double x[3], u[3];
      if (!orbit.sample(elapsed,x,u))
        throw std::runtime_error("Could not sample the accepted analytic undulator orbit");
      for (unsigned axis=0; axis<3; ++axis) {
        after.position[axis]=x[axis];
        after.properVelocity[axis]=u[axis];
      }
    }
    observer.observe(before,after,segmentStart,segmentEnd,nullptr);
    before=after;
    segmentStart=segmentEnd;
  }
}
}

void ConservativeSourceCoupling::pushSplitLeapfrog(RelativisticParticleSI& p,
    const SIFieldSourceSet& sources,const BoostFrameTransform& frame,Double time,Double dt,
    ParticleSubstepObserver* observer) {
 auto& s=*impl_;
 auto& q=s.slot(p);
 const Double fieldDt=s.fields->geometry().dt;
 const Vec selfElectric=s.electric(p.position,p.position,true,true);
 const Vec selfMagnetic=s.magnetic(p.position,p.position);
 // Record the momentum before both committed self-field half kicks at this
 // step's start. The screen includes their net change in the first segment;
 // the deferred kick at the next field time is recorded by that next step.
 RelativisticParticleSI radiationStart;
 if (observer) radiationStart=p;
 if(p.leapfrogHalfStep)
   signedBorisKick(p,selfElectric,selfMagnetic,p.deferredSelfHalf);
 q.first=p;
 signedBorisKick(p,selfElectric,selfMagnetic,.5*dt);
 const Double externalStartUz=p.properVelocity[2];

 bool forwarded=false;
 if(s.fringeSteps && dt==fieldDt) {
   forward_planar_orbit::AcceptedOrbit orbit;
   double x[3],u[3];
   for(unsigned d=0;d<3;++d) { x[d]=p.position[d]; u[d]=p.properVelocity[d]; }
   forwarded=forward_planar_orbit::advance(s.forwardPlanar,x,u,time,dt,p.charge,p.mass,SI::c,
     observer ? &orbit : nullptr);
   if(forwarded) {
     for(unsigned d=0;d<3;++d) { p.position[d]=x[d]; p.properVelocity[d]=u[d]; }
     q.forwardRoute=Impl::ForwardRoute::AnalyticOrDrift;
     if (observer) observeAnalyticOrbit(orbit,radiationStart,p,time,dt,s.radiationSamples,*observer);
   }
 }
 if(!forwarded) {
   unsigned fullStepCount=s.splitSteps;
   if(s.fringeSteps) {
     const bool fringe=forward_planar_orbit::touchesFringe(s.forwardPlanar,p.position[2],time,dt,SI::c);
     if(fringe) fullStepCount=s.fringeSteps;
     q.forwardRoute=fringe ? Impl::ForwardRoute::FringeBoris : Impl::ForwardRoute::OtherBoris;
   }
   const Double substepRatio=dt/fieldDt*fullStepCount;
   const Double roundoff=16.*std::numeric_limits<Double>::epsilon()*fullStepCount;
   auto count=static_cast<unsigned>(std::max(1.,std::ceil(substepRatio-roundoff)));
   if (s.localMagnetSubsteps)
     count=sources.prescribedMagnetSubsteps(p.position,time,dt,frame,count);
   const Double h=dt/count;
   for(unsigned step=0;step<count;++step) {
     RelativisticBorisPusher::pushPosition(p.position,p.properVelocity,.5*h);
     Vec electric(0.),magnetic(0.);
     const Double sampleTime=time+(step+.5)*h;
     if(s.fringeSteps) {
       const double point[]={p.position[0],p.position[1],p.position[2]};
       double e[3],b[3];
       s.forwardPlanar.sampleBox(point,sampleTime,e,b);
       for(unsigned d=0;d<3;++d) { electric[d]=e[d]; magnetic[d]=b[d]; }
     } else {
       sources.addPrescribedBox(p.position,sampleTime,frame,electric,magnetic);
     }
     signedBorisKick(p,electric,magnetic,h);
     RelativisticBorisPusher::pushPosition(p.position,p.properVelocity,.5*h);
     if (observer) {
       const Double begin=time+step*h;
       const Double end=step+1==count ? time+dt : time+(step+1)*h;
       if (!(end>begin))
         throw std::runtime_error("Numerical LW trajectory sampling is below time precision");
       observer->observe(radiationStart,p,begin,end,nullptr);
       radiationStart=p;
     }
   }
 }
 if(s.planarWorkAudit.is_open()) {
   q.dt=dt;
   const long double beta=frame.beta();
   q.auditPrescribedWork=-static_cast<long double>(p.mass)*SI::c*SI::c*beta
     *(static_cast<long double>(p.properVelocity[2])-externalStartUz);
 }
 p.leapfrogHalfStep=true;
 p.deferredSelfHalf=.5*dt;
 q.last=p;
 q.seen=q.replayed=true;
 ++q.pushes;
 if(s.leapfrogDiagnostic) {
   auto synchronous=p;
   // Center diagnostic momentum without using an unknown end field.
   signedBorisKick(synchronous,selfElectric,selfMagnetic,.5*dt);
   q.leapfrogEnd=synchronous.properVelocity;
 }
}

void ConservativeSourceCoupling::pushLeapfrog(RelativisticParticleSI& p,const SIFieldSourceSet& sources,
    const BoostFrameTransform& frame,Double time,Double dt,Double* prescribed,
    BorisWork* work,ParticleSubstepObserver* observer) {
 auto& s=*impl_;
 auto& q=s.slot(p);
 q.seen=q.replayed=true;
 ++q.pushes;
 q.first=p;
 const double fieldDt=s.fields->geometry().dt;
 // A release may occur between global time levels. Drift with the
 // midpoint momentum on the active remainder, then retime its stored
 // momentum onto the global half layer for the following full step.
 const bool partial=dt<fieldDt;
 Vec point(p.position);
 double sampleTime=time;
 if(partial) {
   const auto gamma=BoostFrameTransform::gammaFromProperVelocity(p.properVelocity);
   point.pmv(.5*dt*SI::c/gamma,p.properVelocity);
   sampleTime+=.5*dt;
 }
 Vec grid(0.),magnetic(0.),extE(0.),extB(0.);
 {
   grid=s.electric(point,point,true,true);
   magnetic=s.magnetic(point,point);
   sources.addPrescribedBox(point,sampleTime,frame,extE,extB);
 }
 magnetic+=extB;
 Vec electric(grid);
 electric+=extE;

 RelativisticParticleSI synchronousAfter=p;
 if(partial) {
   if(p.leapfrogHalfStep) throw std::logic_error("Leapfrog partial step without a fresh release");
   signedBorisKick(p,electric,magnetic,.5*dt);
   RelativisticBorisPusher::pushPosition(p.position,p.properVelocity,dt);
   synchronousAfter.position=p.position;
   if(work) RelativisticBorisPusher::pushMomentumWithWork(synchronousAfter.properVelocity,
       electric,magnetic,grid,extE,p.charge,p.mass,dt,*work);
   else if(s.leapfrogDiagnostic || observer) signedBorisKick(synchronousAfter,electric,magnetic,dt);
   signedBorisKick(p,electric,magnetic,-.5*(fieldDt-dt));
 } else {
   if(!p.leapfrogHalfStep) signedBorisKick(p,electric,magnetic,-.5*fieldDt);
   else if(s.leapfrogDiagnostic || observer) signedBorisKick(q.first,electric,magnetic,.5*fieldDt);
   if(work) RelativisticBorisPusher::pushMomentumWithWork(p.properVelocity,
       electric,magnetic,grid,extE,p.charge,p.mass,dt,*work);
   {
     if(!work) signedBorisKick(p,electric,magnetic,dt);
     RelativisticBorisPusher::pushPosition(p.position,p.properVelocity,dt);
   }
   if(s.leapfrogDiagnostic || observer) {
     synchronousAfter=p;
     signedBorisKick(synchronousAfter,electric,magnetic,.5*fieldDt);
   }
 }
 p.leapfrogHalfStep=true;
 q.last=p;
 q.leapfrogEnd=synchronousAfter.properVelocity;
 if(prescribed) *prescribed=work ? static_cast<Double>(work->prescribedWork) : 0.;
 if(observer) observer->observe(q.first,synchronousAfter,time,time+dt,work);
}

void ConservativeSourceCoupling::leapfrogPlaneMomenta(RelativisticParticleSI& begin,
    RelativisticParticleSI& end,double fraction) {
 const auto& s=*impl_;
 const auto found=s.index.find(begin.id);
 if(found==s.index.end() || !s.slots[found->second].seen)
   throw std::logic_error("Leapfrog particle-plane output has no active push");
 const auto& q=s.slots[found->second];
 begin.properVelocity=q.first.properVelocity;
 end.properVelocity=q.first.properVelocity;
 Vec delta(q.leapfrogEnd);
 delta-=q.first.properVelocity;
 end.properVelocity.pmv(fraction,delta);
}

RelativisticParticleSI ConservativeSourceCoupling::leapfrogSynchronizedParticle(
    const RelativisticParticleSI& particle,const Vec& origin,const SIFieldSourceSet& sources,
    const BoostFrameTransform& frame,double time) {
 auto result=particle;
 auto& s=*impl_;
 if(!s.fields || !result.leapfrogHalfStep) return result;
 // Read only. For an integer-time diagnostic after remapping, use the
 // actual final E and the preceding native B half-level. The diagnostic
 // half kick with this B has an O(dt^2) timing truncation.
 const auto previousOrigin=s.origin;
 s.origin=origin;
 Vec electric=s.electric(particle.position,particle.position,true,true);
 Vec magnetic=s.magnetic(particle.position,particle.position);
 s.origin=previousOrigin;
 Double halfKick=.5*s.fields->geometry().dt;
 if(s.splitExternal()) {
   halfKick=particle.deferredSelfHalf;
 } else {
   sources.addPrescribedBox(particle.position,time,frame,electric,magnetic);
 }
 signedBorisKick(result,electric,magnetic,halfKick);
 return result;
}

void ConservativeSourceCoupling::push(RelativisticParticleSI& p,const SIFieldSourceSet& sources,const BoostFrameTransform& frame,Double time,Double dt,unsigned steps,Double* prescribed,BorisWork* work,ParticleSubstepObserver* observer){auto& s=*impl_;
 if(s.leapfrog) {
   if(s.splitExternal()) {
     if(prescribed || work)
       throw std::logic_error("External split does not support substep work diagnostics");
     pushSplitLeapfrog(p,sources,frame,time,dt,observer);
     return;
   }
   return pushLeapfrog(p,sources,frame,time,dt,prescribed,work,observer);
 }
 auto& q=s.slot(p);
 if(s.replay){
   if(s.fringeSteps || sources.minimumPrescribedMagnetSubstepLimit()>0.)
     steps=static_cast<unsigned>(q.works.size());
   if(!q.seen||!steps||q.time!=time||q.dt!=dt||q.states.size()!=steps+1)
     throw std::logic_error("Missing converged particle replay");
   for(unsigned a=0;a<3;++a)
     if(q.first.position[a]!=p.position[a]||q.first.properVelocity[a]!=p.properVelocity[a])
       throw std::logic_error("Release state changed during coupled replay");
 }
 else {
  if(!q.initialized){
   q.guess=q.nextReady ? q.last.position : predictedPosition(p,dt);
   q.initialized=true;
  }
  q.first=p;q.time=time;q.dt=dt;q.seen=true;++q.pushes;
  if(s.oneWay){q.usedE=Vec(0.);q.usedB=Vec(0.);}
  else if(q.nextReady){q.usedE=q.nextE;q.usedB=q.nextB;}
  else{q.usedE=s.electric(p.position,q.guess);q.usedB=s.magnetic(p.position,q.guess);}
  BorisWork mappedWork;
  bool mapped=false;
  if(s.fringeSteps) {
    const Double fieldDt=s.fields->geometry().dt;
    q.forwardRoute=Impl::ForwardRoute::Unused;
    if (dt==fieldDt && work_matched_planar::advance(
        s.forwardPlanar,p,q.usedE,q.usedB,time,dt,mappedWork)) {
      mapped=true;
      q.forwardRoute=Impl::ForwardRoute::AnalyticOrDrift;
    }
    if(mapped) {
      steps=1;
    } else {
      const bool fringe=forward_planar_orbit::touchesFringe(s.forwardPlanar,p.position[2],time,dt,SI::c);
      const unsigned fullSteps=fringe ? s.fringeSteps : steps;
      const Double roundoff=16.*std::numeric_limits<Double>::epsilon()*fullSteps;
      steps=static_cast<unsigned>(std::max(1.,std::ceil(dt/fieldDt*fullSteps-roundoff)));
      q.forwardRoute=fringe ? Impl::ForwardRoute::FringeBoris : Impl::ForwardRoute::OtherBoris;
    }
  } else {
    steps=sources.prescribedMagnetSubsteps(p.position,time,dt,frame,steps);
  }
  const Double h=dt/steps;
  q.works.clear(); q.works.reserve(steps);
  q.states.clear(); q.states.reserve(steps+1); q.states.push_back(q.first);
  if(mapped) {
    q.works.push_back(mappedWork);
    q.states.push_back(p);
  }
  else for(unsigned n=0;n<steps;++n) {
   const auto before=p;
   Vec ee(0.),bb(0.);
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
   q.states.push_back(p);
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
std::array<Double,4> ConservativeSourceCoupling::localResidual() {
  auto& s = *impl_;
  Double force = 0., defect = 0., scale = 0., calls = 0.;
  const auto gather = [&](std::size_t i) {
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
 s.completedStep=step;unsigned long long tries=0,commits=0;
 for(const auto& q:s.slots) {
   tries+=q.pushes;
   commits+=q.replayed?1:0;
   if(s.fringeSteps && q.replayed) {
     s.forwardAccepted+=q.forwardRoute==Impl::ForwardRoute::AnalyticOrDrift;
     s.forwardFringe+=q.forwardRoute==Impl::ForwardRoute::FringeBoris;
     s.forwardOther+=q.forwardRoute==Impl::ForwardRoute::OtherBoris;
   }
 }
 if(s.fringeSteps && step%100==0) s.reportForwardPlanar(step,false);
 s.log<<step<<','<<iterations<<','<<force<<','<<work<<','<<tries<<','<<commits<<'\n';
 if(!s.log)throw std::runtime_error("Cannot write source coupling step");
}

void ConservativeSourceCoupling::auditPlanarWork(std::size_t step,
    const EBGridGeometry& globalGeometry, const FieldVector<Double>& globalOrigin) {
 auto& s=*impl_;
 if(!s.planarWorkAudit.is_open()) return;
 auto& fields=*s.fields;
 const auto& g=fields.geometry();
 s.newHalo.exchange(fields,s.comm,false,s.depth());
 const Double spacing[]={g.dx,g.dy,g.dz};
 const std::size_t cells[]={globalGeometry.nx,globalGeometry.ny,globalGeometry.nz};
 // Leave out release remainders and boundary-truncated trajectories.
 // An MPI slab face is an interior face and does not change this selection.
 const unsigned collar[]={s.cx+2,s.cy+2,2};
 const auto interior=[&](const Vec& x) {
   for(unsigned d=0;d<3;++d)
     if(x[d]<=globalOrigin[d]+collar[d]*spacing[d] ||
        x[d]>=globalOrigin[d]+(static_cast<Double>(cells[d])-collar[d])*spacing[d])
       return false;
   return true;
 };
 std::size_t particles=0;
 long double grid=0.,external=0.,kinetic=0.,signedDefect=0.;
 long double absoluteDefect=0.,absoluteGrid=0.,absoluteOrbitDefect=0.;
 for(const auto& q:s.slots) {
   if(!q.replayed || q.dt!=g.dt || !interior(q.first.position) || !interior(q.last.position)) continue;
   const long double gridWork=chargeWork(q.first.charge,
       s.electric(q.first.position,q.last.position),q.first.position,q.last.position);
   auto end=q.last;
   long double externalWork=0.,usedGridWork=0.;
   if(s.leapfrog) {
     // Synchronize the outgoing half momentum as in the native diagnostic,
     // using the committed integer-time electric and native magnetic fields.
     signedBorisKick(end,s.electric(end.position,end.position,true,true),
         s.magnetic(end.position,end.position),end.deferredSelfHalf);
     externalWork=q.auditPrescribedWork;
   } else {
     for(const auto& w:q.works) {
       externalWork+=w.prescribedWork;
       usedGridWork+=w.gridWork;
     }
   }
   const long double kineticChange=static_cast<long double>(q.first.mass)*SI::c*SI::c
       *deltaGamma(q.first.properVelocity,end.properVelocity);
   const long double defect=kineticChange-externalWork-gridWork;
   grid+=gridWork;
   external+=externalWork;
   kinetic+=kineticChange;
   signedDefect+=defect;
   absoluteDefect+=std::abs(defect);
   absoluteGrid+=std::abs(gridWork);
   if(!s.leapfrog) absoluteOrbitDefect+=std::abs(kineticChange-externalWork-usedGridWork);
   ++particles;
 }
 s.planarWorkAudit<<step<<','<<particles<<','<<grid<<','<<external<<','<<kinetic<<','
     <<signedDefect<<','<<absoluteDefect<<','<<absoluteGrid<<','<<absoluteOrbitDefect<<'\n';
 if(!s.planarWorkAudit) throw std::runtime_error("Cannot write planar work audit");
}

void ConservativeSourceCoupling::close(std::size_t step){auto& s=*impl_;
 if(s.fringeSteps) s.reportForwardPlanar(step,true);
 if(s.planarWorkAudit.is_open()) {
   s.planarWorkAudit.close();
   if(!s.planarWorkAudit) throw std::runtime_error("Cannot close planar work audit");
 }
 s.log.flush();if(!s.log)throw std::runtime_error("Cannot flush source coupling log");s.log.close();std::ofstream f(s.path+".complete");f<<"1 "<<step<<'\n';if(!f)throw std::runtime_error("Cannot complete source coupling log");if(s.exitAudit.is_open()){s.exitAudit.flush();if(!s.exitAudit)throw std::runtime_error("Cannot flush source exit audit");s.exitAudit.close();std::ofstream mark(s.auditPath+".complete");mark<<"1 "<<step<<'\n';if(!mark)throw std::runtime_error("Cannot complete source exit audit");}
 if(s.oneWay){s.oneWayLog.flush();if(!s.oneWayLog)throw std::runtime_error("Cannot flush one-way source log");s.oneWayLog.close();std::ofstream mark(s.oneWayPath+".complete");mark<<"1 "<<step<<'\n';if(!mark)throw std::runtime_error("Cannot complete one-way source log");if(s.virtualForceLog.is_open()){s.virtualForceLog.flush();if(!s.virtualForceLog)throw std::runtime_error("Cannot flush one-way virtual force log");s.virtualForceLog.close();std::ofstream virtualMark(s.virtualForcePath+".complete");virtualMark<<"1 "<<step<<'\n';if(!virtualMark)throw std::runtime_error("Cannot complete one-way virtual force log");}}
}
}
