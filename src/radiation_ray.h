#ifndef APRL_RADIATION_RAY_H
#define APRL_RADIATION_RAY_H

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_RAY_HD __host__ __device__
#else
#define APRL_RAY_HD
#endif

namespace aprl { namespace radiation {
constexpr double c=299792458., epsilon0=8.8541878128e-12;
constexpr double lwScale=1./(4.*3.14159265358979323846*epsilon0*c);
struct Vector { double v[3]; };
struct Source {
  Vector x0,x1,u0,u1,midpoint,du,meanBeta;
  double gamma0,gamma1,charge,base0,base1,tail0,tail1;
};
struct Clock { long double base0,base1; };

APRL_RAY_HD inline double dot(Vector a, Vector b) {
  return a.v[0]*b.v[0]+a.v[1]*b.v[1]+a.v[2]*b.v[2];
}
APRL_RAY_HD inline Vector cross(Vector a, Vector b) {
  return {{a.v[1]*b.v[2]-a.v[2]*b.v[1],a.v[2]*b.v[0]-a.v[0]*b.v[2],
           a.v[0]*b.v[1]-a.v[1]*b.v[0]}};
}
APRL_RAY_HD inline double inverseDenominator(double gamma, double projection, Vector crossU) {
  return projection>=0. ? (gamma+projection)/(1.+dot(crossU,crossU)) : 1./(gamma-projection);
}
APRL_RAY_HD inline bool areaAt(const Source& s, double x, double y, double z, double* area) {
  Vector n={{x-s.midpoint.v[0], y-s.midpoint.v[1], z-s.midpoint.v[2]}};
  const double r=::sqrt(dot(n,n));
  if (!(r>0.) || !std::isfinite(r)) return false;
  for (unsigned d=0; d<3; ++d) n.v[d]/=r;
  const Vector cross0=cross(n,s.u0);
  const double inv0=inverseDenominator(s.gamma0,dot(n,s.u0),cross0);
  const double inv1=inverseDenominator(s.gamma1,dot(n,s.u1),cross(n,s.u1));
  Vector meanMinusN;
  for (unsigned d=0; d<3; ++d) meanMinusN.v[d]=s.meanBeta.v[d]-n.v[d];
  const double deltaDen=dot(meanMinusN,s.du);
  Vector kick=cross(n,s.du);
  const double scale=(s.charge*lwScale/r)*inv1;
  for (unsigned d=0; d<3; ++d) kick.v[d]=(kick.v[d]-cross0.v[d]*(deltaDen*inv0))*scale;
  const Vector e=cross(n,kick);
  for (unsigned d=0; d<3; ++d) { area[d]=e.v[d]; area[3+d]=-kick.v[d]; }
  return true;
}
// The axial flight time is already included in the high-precision source clock.
APRL_RAY_HD inline double transverseDelay(Vector source,double x,double y,double z) {
  const double dx=x-source.v[0], dy=y-source.v[1], dz=z-source.v[2];
  const double transverse2=dx*dx+dy*dy, r=::sqrt(transverse2+dz*dz);
  return r==0. ? 0. : transverse2/((r+::fabs(dz))*c);
}
} }
#undef APRL_RAY_HD
#endif
