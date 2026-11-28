#ifndef APRL_CONSERVATIVE_PARTICLE_STEP_H
#define APRL_CONSERVATIVE_PARTICLE_STEP_H

#include <cmath>
#include <cfloat>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_ORBIT_HD __host__ __device__
#else
#define APRL_ORBIT_HD
#endif

namespace aprl { namespace conservative_orbit {

// Hard-edge magnets are tabulated in lab coordinates. This is the same
// FMA and inclusive interval check used by the native source evaluator.
APRL_ORBIT_HD inline double labZ(double z,double t,double boxOrigin,double labOrigin,
                                double boostGamma,double gammaBetaC) {
  return labOrigin+::fma(gammaBetaC,t,boostGamma*(z-boxOrigin));
}
APRL_ORBIT_HD inline bool insideDipole(double relativeZ,double length) {
  return relativeZ>=0. && relativeZ<=length;
}
struct TrialDipole {
  bool active=false;
  double z0=0.,length=0.,boxOrigin=0.,labOrigin=0.,boostGamma=0.,gammaBetaC=0.;
  double e[3]={},b[3]={};
  APRL_ORBIT_HD bool inField(double z,double uz,double g0,double h,double c,double t) const {
    const double mid=z+(.5*h*c/g0)*uz;
    return insideDipole(labZ(mid,t,boxOrigin,labOrigin,boostGamma,gammaBetaC)-z0,length);
  }
};

template<class V>
APRL_ORBIT_HD inline double gamma(const V& u) {
  double scale=1.;
  for (unsigned d=0;d<3;++d)
    if (::fabs(u[d])>scale) scale=::fabs(u[d]);
  const double inv=1./scale;
  const double x=u[0]*inv,y=u[1]*inv,z=u[2]*inv;
  return scale*::sqrt(inv*inv+x*x+y*y+z*z);
}

template<class A,class B>
APRL_ORBIT_HD inline double dot(const A& a,const B& b) {
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

// Lapenta--Markidis energy velocity. Return the iteration count, -1 on a
// nonphysical root or -2 on iteration exhaustion; CPU and GPU share the solve.
template<class U,class E,class B>
APRL_ORBIT_HD inline int momentum(U& u,const E& e,const B& magnetic,double q,double m,
                                 double h,double g0,double c) {
  double before[3],kick[3],b[3],a[3],axb[3];
  const double ek=q*h/(2*m*c),bk=q*h/(2*m);
  for (int d=0;d<3;++d) {
    before[d]=u[d]; kick[d]=e[d]*ek; b[d]=magnetic[d]*bk; a[d]=before[d]+kick[d];
  }
  for (int d=0;d<3;++d) axb[d]=a[(d+1)%3]*b[(d+2)%3]-a[(d+2)%3]*b[(d+1)%3];
  const double b2=dot(b,b),ka=dot(kick,a),kb=dot(kick,b),ab=dot(a,b),kcross=dot(kick,axb);
  const double first=dot(kick,before)/g0;
  double G=g0+first+(dot(kick,kick)+kcross/g0-first*first)/g0;
  const double lower=.5*(g0+1.);
  if (G<lower) G=lower;
  for (int iteration=1;iteration<=12;++iteration) {
    const double den=G*G+b2,numerator=G*G*ka+G*kcross+ab*kb;
    const double f=G*(G-g0)-numerator/den;
    const double derivative=2*G-g0-((2*G*ka+kcross)*den-2*G*numerator)/(den*den);
    const double correction=f/derivative,next=G-correction;
    if (!std::isfinite(next) || next<lower-1e-13) return -1;
    G=next<lower ? lower : next;
    if (::fabs(correction)<=8*DBL_EPSILON*(G>1. ? G : 1.)) {
      const double denom=G*G+b2;
      for (int d=0;d<3;++d) u[d]=2*(G*G*a[d]+ab*b[d]+G*axb[d])/denom-before[d];
      return iteration;
    }
  }
  return -2;
}

} }
#undef APRL_ORBIT_HD
#endif
