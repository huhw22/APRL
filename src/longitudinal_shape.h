#ifndef APRL_LONGITUDINAL_SHAPE_H
#define APRL_LONGITUDINAL_SHAPE_H
#include "eb_field.h"
#ifdef APRL_HAS_GPU
#include "gpu_deposit.h"
#include "gpu_runtime.h"
#endif
#include "z_partition.h"
#include "binomial_xz_segment.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <mpi.h>
namespace aprl { namespace longitudinal_shape {
// Quintic source and quartic normal-current basis, with the same symmetric
// seven-point continuum-response compensation as the independent 1-D model.
struct Basis {long long first;unsigned count;double v[12];};
enum class Shape {QuinticCompensated,LinearNotch,LinearBinomial3};
inline double notchCoefficient(int offset) {
 const double c[7]={1./64.,-6./64.,15./64.,44./64.,15./64.,-6./64.,1./64.};
 return c[offset+3];
}
inline double binomial3Coefficient(int offset) {
 const double c[3]={.25,.5,.25};
 return c[offset+1];
}
inline Basis basis(double z,bool edge=false,Shape shape=Shape::QuinticCompensated) {
 if(shape==Shape::LinearBinomial3) {
  const double cell=std::floor(z),f=z-cell;Basis r;
  r.first=static_cast<long long>(cell)-1;r.count=edge?3:4;
  std::fill(r.v,r.v+12,0.);
  for(int k=-1;k<=1;++k) {
   const double w=binomial3Coefficient(k);
   if(edge)r.v[k+1]+=w;
   else {r.v[k+1]+=w*(1.-f);r.v[k+2]+=w*f;}
  }
  return r;
 }
 if(shape==Shape::LinearNotch) {
  const double cell=std::floor(z),f=z-cell;Basis r;
  r.first=static_cast<long long>(cell)-3;r.count=edge?7:8;
  std::fill(r.v,r.v+12,0.);
  for(int k=-3;k<=3;++k) {
   const double w=notchCoefficient(k);
   if(edge)r.v[k+3]+=w;
   else {r.v[k+3]+=w*(1.-f);r.v[k+4]+=w*f;}
  }
  return r;
 }
 const unsigned degree=edge?4:5;const double cell=std::floor(z),f=z-cell;
 double n[6]={1.,0.,0.,0.,0.,0.};
 for(unsigned j=1;j<=degree;++j){double saved=0.;for(unsigned k=0;k<j;++k){const double t=n[k]/j;n[k]=saved+(k+1-f)*t;saved=(f+j-k-1)*t;}n[j]=saved;}
 const double p=5.,a=p/6.,b=3*p/40.+p*(p-1)/72.,d=5*p/112.+p*(p-1)/80.+p*(p-1)*(p-2)/1296.;
 const double c[7]={-d/64.,b/16.+3*d/32.,-a/4.-b/4.-15*d/64.,1+a/2.+3*b/8.+5*d/16.,-a/4.-b/4.-15*d/64.,b/16.+3*d/32.,-d/64.};
 Basis r;r.first=static_cast<long long>(cell)-5;r.count=degree+7;std::fill(r.v,r.v+12,0.);
 for(unsigned j=0;j<=degree;++j)for(unsigned k=0;k<7;++k)r.v[j+k]+=n[j]*c[k];return r;
}
inline double nodeWeight(double z,long long node,Shape shape=Shape::QuinticCompensated){const auto b=basis(z,false,shape);return node<b.first||node>=b.first+b.count?0.:b.v[node-b.first];}
inline unsigned orbitCuts(const EBGridGeometry& g,const FieldVector<Double>& origin,
 const FieldVector<Double>& begin,const FieldVector<Double>& end,
 double (&x)[3],double (&v)[3],double (&cuts)[64]) {
 const double h[3]={g.dx,g.dy,g.dz};unsigned count=2;cuts[0]=0.;cuts[1]=1.;
 for(unsigned a=0;a<3;++a){x[a]=(begin[a]-origin[a])/h[a];v[a]=(end[a]-begin[a])/h[a];
  if(v[a]!=0.)for(long long j=static_cast<long long>(std::floor(std::min(x[a],x[a]+v[a])))+1;j<std::max(x[a],x[a]+v[a]);++j){if(count==64)throw std::runtime_error("Quintic orbit exceeds crossing budget");cuts[count++]=(j-x[a])/v[a];}}
 std::sort(cuts,cuts+count);return count;
}
// Exact polynomial quadrature on each crossed tensor cell: degree <= 6.
// Callback receives orbit-average current weights, with native Yee indices.
template<class Visit> unsigned weights(const EBGridGeometry& g,const FieldVector<Double>& origin,
 const FieldVector<Double>& begin,const FieldVector<Double>& end,Visit visit,Shape shape=Shape::QuinticCompensated,
 bool smoothX=false) {
 double x[3],v[3],cuts[64];const unsigned count=orbitCuts(g,origin,begin,end,x,v,cuts);
 const double q[4]={-.8611363115940525752,-.3399810435848562648,.3399810435848562648,.8611363115940525752},qw[4]={.3478548451374538574,.6521451548625461426,.6521451548625461426,.3478548451374538574};unsigned segments=0;
 for(unsigned s=1;s<count;++s){const double width=cuts[s]-cuts[s-1];if(width<=0.)continue;++segments;
  if(smoothX && shape==Shape::LinearBinomial3){
    binomialXZSegment(g,x,v,cuts[s-1],cuts[s],visit);
    continue;
  }
  const unsigned points=(shape==Shape::LinearNotch||shape==Shape::LinearBinomial3)?2:4;
  for(unsigned t=0;t<points;++t){const double node=points==2?(t?0.57735026918962576451:-0.57735026918962576451):q[t],weight=points==2?1.:qw[t];const double u=.5*(cuts[s]+cuts[s-1]+width*node),factor=.5*width*weight,xx=x[0]+u*v[0],yy=x[1]+u*v[1],zz=x[2]+u*v[2];
   long long i=static_cast<long long>(std::floor(xx)),j=static_cast<long long>(std::floor(yy));if(i==static_cast<long long>(g.nx))--i;if(j==static_cast<long long>(g.ny))--j;
   const double fx=xx-i,fy=yy-j;const auto nodes=basis(zz,false,shape),edge=basis(zz,true,shape);
   for(unsigned k=0;k<nodes.count;++k){const double w=factor*nodes.v[k];if(w==0.)continue;for(unsigned b=0;b<2;++b)visit(0,i,j+b,nodes.first+k,w*(b?fy:1.-fy));for(unsigned a=0;a<2;++a)visit(1,i+a,j,nodes.first+k,w*(a?fx:1.-fx));}
   for(unsigned k=0;k<edge.count;++k){const double w=factor*edge.v[k];if(w==0.)continue;for(unsigned b=0;b<2;++b)for(unsigned a=0;a<2;++a)visit(2,i+a,j+b,edge.first+k,w*(a?fx:1.-fx)*(b?fy:1.-fy));}
  }
 }return segments;
}
// z ghost source contributions are reduced before the existing shared-plane
// current sum. Shared node planes themselves retain the original ownership.
class Current {
 EBFieldGrid& f_;MPI_Comm comm_;int rank_,size_;unsigned depth;Shape shape_;bool smoothX_;
 std::vector<double> lower_[3],upper_[3],receive_;
 ZPartition partition_;bool thin_;
#ifdef APRL_HAS_GPU
 bool batchOnDevice_=false;
 std::vector<gpu::DepositSegment> pending_;
 std::vector<unsigned> references_;
 std::vector<gpu::ResidentChord> hostChords_;
 gpu::ResidentOrbits residentOrbits_{};
 gpu::DepositGeometry depositGeometry_{};
 gpu::InteriorCurrentSnapshot committedCurrent_;
 gpu::CurrentCellBounds sourceBounds_;
 bool trackSource_=false;
 unsigned long long residentSegments_=0;
 std::size_t queuedSegments() const { return references_.empty()?pending_.size():references_.size(); }
 void deviceComponents(gpu::DepositComponent (&current)[3]) {
  for(unsigned a=0;a<3;++a){
   auto& v=component(a);
   current[a]={v.data(),lower_[a].data(),upper_[a].data(),
      static_cast<int>(v.nx()),static_cast<int>(v.ny()),static_cast<int>(v.nz())};
  }
 }
 void flushDevice() {
  const std::size_t count=queuedSegments();
  if (!count) return;
  gpu::DepositComponent current[3];
  deviceComponents(current);
  gpu::ResidentDeposit resident={residentOrbits_,depositGeometry_,hostChords_.data(),references_.data()};
  residentSegments_+=gpu::depositBinomialXZ(pending_.data(),count,current,
      static_cast<int>(f_.geometry().nx),static_cast<int>(f_.geometry().ny),
      depth,rank_>0,rank_+1<size_,references_.empty()?nullptr:&resident);
  pending_.clear();
  references_.clear();
  hostChords_.clear();
 }
 unsigned queueDevice(const FieldVector<Double>& origin,const FieldVector<Double>& begin,
                      const FieldVector<Double>& end,const double (&scale)[3]) {
  const auto& g=f_.geometry();
  gpu::DepositSegment part;double cuts[64];
  const unsigned count=orbitCuts(g,origin,begin,end,part.start,part.delta,cuts);
  std::copy(scale,scale+3,part.scale);
  unsigned segments=0;
  for(unsigned s=1;s<count;++s){
   part.first=cuts[s-1];part.last=cuts[s];
   if(part.last<=part.first)continue;
   ++segments;
   if(scale[0]==0. && scale[1]==0. && scale[2]==0.)continue;
   const double mid=(part.first+part.last)*0.5;
   long long cell[3];
   for(unsigned a=0;a<3;++a)
    cell[a]=static_cast<long long>(std::floor(part.start[a]+mid*part.delta[a]));
   if(cell[0]==static_cast<long long>(g.nx))--cell[0];
   if(cell[1]==static_cast<long long>(g.ny))--cell[1];
   // All three component stencils start at (i-1,j,k-1); only x
   // and physical z may be clipped by the native deposit callback.
   if(cell[0]+2<0 || cell[0]-1>static_cast<long long>(g.nx))continue;
   for(unsigned a=0;a<3;++a){
    if(scale[a]==0.)continue;
    const auto& v=component(a);
    const long long maxX=cell[0]+(a==0?1:2);
    if(maxX<0 || cell[0]-1>=static_cast<long long>(v.nx()))continue;
    if(cell[1]<0 || cell[1]+(a==1?0:1)>=static_cast<long long>(v.ny()))
     throw std::out_of_range("Transverse current support outside y grid");
    if(rank_>0 && cell[2]-1<-static_cast<long long>(depth))
     throw std::out_of_range("Quintic lower current collar");
    if(rank_+1<size_ && cell[2]+(a==2?1:2)>=static_cast<long long>(v.nz()+depth))
     throw std::out_of_range("Quintic upper current collar");
   }
   if(cell[2]+2<-(rank_>0?static_cast<long long>(depth):0LL) ||
      cell[2]-1>static_cast<long long>(g.nz)+(rank_+1<size_?depth:0))continue;
   for(unsigned a=0;a<3;++a)part.cell[a]=static_cast<int>(cell[a]);
   if (trackSource_) sourceBounds_.include(part.cell,part.cell);
   if (!references_.empty()) references_.push_back(gpu::nativeSegmentBit|static_cast<unsigned>(pending_.size()));
   pending_.push_back(part);
   // Bound radix-sort storage per rank when a large bunch occupies one slab.
   if(queuedSegments()==gpu::maximumDepositBatch)flushDevice();
  }
  return segments;
 }
#endif
 void completeThin() {
  const auto displacement=[](const std::vector<int>& counts,std::vector<int>& offsets)->std::size_t {
   std::size_t total=0;offsets.resize(counts.size());
   for(std::size_t p=0;p<counts.size();++p){if(counts[p]<0||total>static_cast<std::size_t>(std::numeric_limits<int>::max())-static_cast<std::size_t>(counts[p]))throw std::overflow_error("Current plane routing exceeds MPI count");offsets[p]=static_cast<int>(total);total+=counts[p];}return total;
  };
  if(partition_.totalCells()>static_cast<std::size_t>(std::numeric_limits<long long>::max()))
   throw std::overflow_error("Current global z indices exceed signed routing range");
  for(unsigned a=0;a<3;++a) {
   auto& v=component(a);const std::size_t plane=v.nx()*v.ny();const bool node=a<2;
   const long long last=static_cast<long long>(partition_.totalCells())-(node?0:1);
   std::vector<std::vector<unsigned long long> > indices(static_cast<std::size_t>(size_));
   std::vector<std::vector<std::size_t> > sources(static_cast<std::size_t>(size_));
   for(unsigned side=0;side<2;++side)for(unsigned k=0;k<depth;++k) {
    const long long global=static_cast<long long>(partition_.offset(rank_))+
      (side?static_cast<long long>(v.nz()+k):static_cast<long long>(k)-depth);
    if(global<0||global>last)continue;
    const int owner=node?partition_.ownerNode(static_cast<std::size_t>(global)):
      partition_.ownerCell(static_cast<std::size_t>(global));
    indices[owner].push_back(static_cast<unsigned long long>(global));
    sources[owner].push_back(static_cast<std::size_t>(side)*depth+k);
   }
   std::vector<int> sendCounts(static_cast<std::size_t>(size_)),receiveCounts(static_cast<std::size_t>(size_));
   for(int p=0;p<size_;++p)sendCounts[p]=static_cast<int>(indices[p].size());
   if(MPI_Alltoall(sendCounts.data(),1,MPI_INT,receiveCounts.data(),1,MPI_INT,comm_)!=MPI_SUCCESS)
    throw std::runtime_error("Cannot exchange current collar counts");
   std::vector<int> sendOffsets,receiveOffsets;
   const auto sent=displacement(sendCounts,sendOffsets),received=displacement(receiveCounts,receiveOffsets);
   std::vector<unsigned long long> sendIndices(sent),receiveIndices(received);
   std::vector<std::size_t> source(sent);
   for(int p=0;p<size_;++p){std::copy(indices[p].begin(),indices[p].end(),sendIndices.begin()+sendOffsets[p]);std::copy(sources[p].begin(),sources[p].end(),source.begin()+sendOffsets[p]);}
   if(MPI_Alltoallv(sendIndices.data(),sendCounts.data(),sendOffsets.data(),MPI_UNSIGNED_LONG_LONG,
       receiveIndices.data(),receiveCounts.data(),receiveOffsets.data(),MPI_UNSIGNED_LONG_LONG,comm_)!=MPI_SUCCESS)
    throw std::runtime_error("Cannot route current collar indices");
   std::vector<int> valueSendCounts(static_cast<std::size_t>(size_)),valueReceiveCounts(static_cast<std::size_t>(size_));
   for(int p=0;p<size_;++p){if(static_cast<std::size_t>(sendCounts[p])>static_cast<std::size_t>(std::numeric_limits<int>::max())/plane||static_cast<std::size_t>(receiveCounts[p])>static_cast<std::size_t>(std::numeric_limits<int>::max())/plane)throw std::overflow_error("Current collar reply exceeds MPI count");valueSendCounts[p]=static_cast<int>(sendCounts[p]*plane);valueReceiveCounts[p]=static_cast<int>(receiveCounts[p]*plane);}
   std::vector<int> valueSendOffsets,valueReceiveOffsets;
   const auto valueSent=displacement(valueSendCounts,valueSendOffsets),valueReceived=displacement(valueReceiveCounts,valueReceiveOffsets);
   std::vector<double> sendValues(valueSent),receiveValues(valueReceived);
   for(std::size_t n=0;n<sent;++n){const auto slot=source[n];const auto& values=slot<depth?lower_[a]:upper_[a];const auto k=slot%depth;std::copy(values.begin()+k*plane,values.begin()+(k+1)*plane,sendValues.begin()+n*plane);}
   if(MPI_Alltoallv(sendValues.data(),valueSendCounts.data(),valueSendOffsets.data(),MPI_DOUBLE,
       receiveValues.data(),valueReceiveCounts.data(),valueReceiveOffsets.data(),MPI_DOUBLE,comm_)!=MPI_SUCCESS)
    throw std::runtime_error("Cannot route current collar planes");
   // Only ghost contributions move. Existing local copies of a shared node
   // stay untouched, and the original tangential shared-plane sum follows.
   for(std::size_t n=0;n<received;++n){const auto global=static_cast<std::size_t>(receiveIndices[n]);if(global<partition_.offset(rank_)||global-partition_.offset(rank_)>=v.nz())throw std::logic_error("Current collar reached a non-owning rank");const auto k=global-partition_.offset(rank_);for(std::size_t j=0;j<v.ny();++j)for(std::size_t i=0;i<v.nx();++i)v(i,j,k)+=receiveValues[n*plane+j*v.nx()+i];}
  }
 }
public:
 Current(EBFieldGrid& f,MPI_Comm c,Shape shape=Shape::QuinticCompensated,unsigned haloDepth=8,bool smoothX=false,bool enableDeviceBatch=false):f_(f),comm_(c),depth(haloDepth),shape_(shape),smoothX_(smoothX && shape==Shape::LinearBinomial3),partition_(ZPartition::gather(f.geometry().nz,c)),thin_(partition_.minimumCells()<depth){if(!depth||(depth<8&&(shape_!=Shape::LinearBinomial3||depth<2)))throw std::invalid_argument("Compact current collar requires binomial3 and at least two layers");MPI_Comm_rank(c,&rank_);MPI_Comm_size(c,&size_);for(unsigned a=0;a<3;++a){auto& v=component(a);const auto n=depth*v.nx()*v.ny();if(n>std::numeric_limits<int>::max())throw std::overflow_error("Quintic current halo exceeds MPI count");lower_[a].resize(n);upper_[a].resize(n);}
#ifdef APRL_HAS_GPU
   const auto& g=f.geometry();
   const auto limit=static_cast<std::size_t>(std::numeric_limits<int>::max()/2);
   batchOnDevice_=enableDeviceBatch && smoothX_ && g.nx<limit && g.ny<limit &&
       g.nz<limit && depth<limit && gpu::enabled();
#else
   (void)enableDeviceBatch;
#endif
 }
#ifdef APRL_HAS_GPU
 unsigned long long residentSegments() const { return residentSegments_; }
 bool trackCurrentSupport() {
  sourceBounds_={};
  trackSource_=batchOnDevice_ && size_==1;
  return trackSource_;
 }
 const gpu::CurrentCellBounds& currentSupport() const { return sourceBounds_; }

 bool depositResidentBatch(const gpu::ResidentOrbits& orbits,const FieldVector<Double>& origin,
                           const int (&low)[3],const int (&high)[3],
                           std::size_t first,std::size_t count,bool keepForReplay=false) {
  committedCurrent_.outgoing.clear();
  if (!batchOnDevice_ || !count) return false;
  const auto& g=f_.geometry();
  const std::size_t cells[3]={g.nx,g.ny,g.nz};
  gpu::DepositGeometry geometry={{origin[0],origin[1],origin[2]},{g.dx,g.dy,g.dz},
                                  g.dx*g.dy*g.dz*g.dt};
  for (unsigned d=0;d<3;++d)
    if (low[d]<0 || high[d]<low[d] || static_cast<std::size_t>(high[d])>=cells[d]) return false;
  // Earlier exceptional particles have to reach every shared face first.
  flushDevice();
  gpu::DepositComponent current[3];
  deviceComponents(current);
  std::size_t segments=0;
  if (!gpu::depositOrbitBatch(orbits,first,count,geometry,low,high,current,
                              static_cast<int>(g.nx),static_cast<int>(g.ny),segments,
                              keepForReplay ? &committedCurrent_ : nullptr)) return false;
  if (trackSource_) sourceBounds_.include(low,high);
  residentSegments_+=segments;
  return true;
 }

 bool replayInteriorCurrent() {
  if (committedCurrent_.outgoing.empty()) return false;
  flushDevice();
  gpu::DepositComponent current[3];
  deviceComponents(current);
  const auto& g=f_.geometry();
  const bool applied=gpu::replayInteriorCurrent(committedCurrent_,current,
                                               static_cast<int>(g.nx),static_cast<int>(g.ny));
  if (trackSource_ && applied) sourceBounds_.include(committedCurrent_.low,committedCurrent_.high);
  committedCurrent_.outgoing.clear();
  return applied;
 }

 bool depositResident(const gpu::ResidentOrbits& orbits,std::size_t row,
                      const FieldVector<Double>& origin,const FieldVector<Double>& begin,
                      const FieldVector<Double>& end,double charge) {
  if (!batchOnDevice_ || row>=orbits.count || row>=(1u<<29) || !std::isfinite(charge)) return false;
  const auto& g=f_.geometry();
  const double h[3]={g.dx,g.dy,g.dz};
  const std::size_t cells[3]={g.nx,g.ny,g.nz};
  int low[3],high[3];
  unsigned intervals=1;
  for (int d=0;d<3;++d) {
   const double x=(begin[d]-origin[d])/h[d], v=(end[d]-begin[d])/h[d];
   const double first=std::min(x,x+v), last=std::max(x,x+v);
   // All touched native faces must lie in this rank. Boundary transfers,
   // extended trajectories and invalid coordinates follow their native checks.
   if (!std::isfinite(x) || !(std::abs(v)<=1.) || first<1. || last>=double(cells[d])-2.) return false;
   low[d]=static_cast<int>(std::floor(first));
   high[d]=static_cast<int>(std::floor(last));
   if (low[d]+1<last) ++intervals;
  }
  if (queuedSegments()+intervals>gpu::maximumDepositBatch) flushDevice();
  if (hostChords_.empty()) {
   // The prefix consists entirely of ordinary host segments. Switch to
   // ordered 32-bit references without copying or padding endpoint records.
   references_.resize(pending_.size());
   for (unsigned i=0;i<pending_.size();++i) references_[i]=gpu::nativeSegmentBit|i;
   residentOrbits_=orbits;
   for (int d=0;d<3;++d) { depositGeometry_.origin[d]=origin[d]; depositGeometry_.spacing[d]=h[d]; }
   depositGeometry_.volumeTime=g.dx*g.dy*g.dz*g.dt;
  }
  gpu::ResidentChord chord;
  for (int d=0;d<3;++d) { chord.begin[d]=begin[d]; chord.end[d]=end[d]; chord.low[d]=low[d]; chord.high[d]=high[d]; }
  chord.charge=charge; chord.row=static_cast<unsigned>(row);
  const unsigned key=static_cast<unsigned>(hostChords_.size())*4;
  hostChords_.push_back(chord);
  if (trackSource_) sourceBounds_.include(low,high);
  for (unsigned interval=0;interval<intervals;++interval) references_.push_back(key+interval);
  if (queuedSegments()==gpu::maximumDepositBatch) flushDevice();
  return true;
 }
#endif
 YeeComponent& component(unsigned a){return a==0?f_.jx():(a==1?f_.jy():f_.jz());}
 void clear(){
#ifdef APRL_HAS_GPU
  pending_.clear(); references_.clear(); hostChords_.clear(); sourceBounds_={};
#endif
  for(unsigned a=0;a<3;++a){std::fill(lower_[a].begin(),lower_[a].end(),0.);std::fill(upper_[a].begin(),upper_[a].end(),0.);}}
 unsigned deposit(const FieldVector<Double>& origin,const FieldVector<Double>& begin,const FieldVector<Double>& end,double charge){const auto& g=f_.geometry();
  if(depth<8){const double distance=std::abs(end[2]-begin[2]),tolerance=128*std::numeric_limits<double>::epsilon()*std::max(g.dz,std::max(std::abs(origin[2]),std::max(std::abs(begin[2]),std::abs(end[2]))));if(!std::isfinite(distance)||distance>g.dz+tolerance)throw std::out_of_range("Compact binomial3 current requires at most one-cell longitudinal motion");}
  double scale[3];for(unsigned a=0;a<3;++a)scale[a]=charge*(end[a]-begin[a])/(g.dx*g.dy*g.dz*g.dt);
#ifdef APRL_HAS_GPU
  if(batchOnDevice_)return queueDevice(origin,begin,end,scale);
#endif
  return weights(g,origin,begin,end,[&](unsigned a,long long i,long long j,long long k,double w){
   if(scale[a]==0.)return;
   auto& v=component(a);
   if(i<0 || i>=static_cast<long long>(v.nx())) {
    if(smoothX_)return;
    throw std::out_of_range("Transverse current support outside x grid");
   }
   if(j<0 || j>=static_cast<long long>(v.ny()))throw std::out_of_range("Transverse current support outside y grid");
   const auto plane=v.nx()*v.ny();const double value=scale[a]*w;if(k>=0&&k<static_cast<long long>(v.nz()))v(i,j,k)+=value;else if(k<0&&rank_>0){if(k<-(long long)depth)throw std::out_of_range("Quintic lower current collar");lower_[a][(depth+k)*plane+j*v.nx()+i]+=value;}else if(k>=static_cast<long long>(v.nz())&&rank_+1<size_){if(k>=static_cast<long long>(v.nz()+depth))throw std::out_of_range("Quintic upper current collar");upper_[a][(k-v.nz())*plane+j*v.nx()+i]+=value;}},shape_,smoothX_);
 }
 void complete(){
#ifdef APRL_HAS_GPU
  flushDevice();
#endif
  if(thin_){completeThin();return;}for(unsigned a=0;a<3;++a){auto& v=component(a);const auto plane=v.nx()*v.ny(),n=lower_[a].size();receive_.assign(n,0.);const int lo=rank_?rank_-1:MPI_PROC_NULL,hi=rank_+1<size_?rank_+1:MPI_PROC_NULL;
   MPI_Sendrecv(lower_[a].data(),n,MPI_DOUBLE,lo,22100+a,receive_.data(),n,MPI_DOUBLE,hi,22100+a,comm_,MPI_STATUS_IGNORE);
   if(hi!=MPI_PROC_NULL)for(unsigned k=0;k<depth;++k)for(std::size_t j=0;j<v.ny();++j)for(std::size_t i=0;i<v.nx();++i)v(i,j,f_.geometry().nz-depth+k)+=receive_[k*plane+j*v.nx()+i];
   std::fill(receive_.begin(),receive_.end(),0.);MPI_Sendrecv(upper_[a].data(),n,MPI_DOUBLE,hi,22110+a,receive_.data(),n,MPI_DOUBLE,lo,22110+a,comm_,MPI_STATUS_IGNORE);
   if(lo!=MPI_PROC_NULL)for(unsigned k=0;k<depth;++k)for(std::size_t j=0;j<v.ny();++j)for(std::size_t i=0;i<v.nx();++i)v(i,j,k+(a<2?1:0))+=receive_[k*plane+j*v.nx()+i];
  }}
};
}}
#endif
