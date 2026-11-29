#ifndef APRL_PRESCRIBED_PLANAR_UNDULATOR_H
#define APRL_PRESCRIBED_PLANAR_UNDULATOR_H

#include "conservative_particle_step.h"
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_PLANAR_HD __host__ __device__
#else
#define APRL_PLANAR_HD
#endif

namespace aprl { namespace prescribed_orbit {

// Validated coefficients from SIMagneticElement::prepare. Positions and B
// are laboratory-frame SI values. This object can be passed by value to
// CUDA and HIP kernels.
struct PlanarUndulator {
  double center[3]={};
  double length=0., waveNumber=0., peakField=0.;
  double cosine=1., sine=0., phase=0., ramp=0.;
  double fringeExtent=0.; // zero selects the compact non-Gaussian end

  template<class B>
  APRL_PLANAR_HD void sampleRelative(double x,double y,double z,B& magnetic) const {
    constexpr double twoPi=6.283185307179586476925286766559005768;
    magnetic[0]=magnetic[1]=magnetic[2]=0.;
    double transverseShape;
    double longitudinalShape;
    if (z>=0. && z<=length) {
      const double angle=phase==0. ? waveNumber*z : waveNumber*z+phase;
      transverseShape=::sin(angle);
      longitudinalShape=::cos(angle);
      const double distance=z<length-z ? z : length-z;
      if (distance<ramp) {
        const double phaseRamp=.5*twoPi*distance/ramp;
        const double envelope=.5*(1.-::cos(phaseRamp));
        const double derivative=.25*twoPi/ramp*::sin(phaseRamp)*(z<ramp ? 1. : -1.);
        transverseShape=envelope*transverseShape-derivative/waveNumber*longitudinalShape;
        longitudinalShape*=envelope;
      }
    } else {
      const double distance=z<0. ? -z : z-length;
      if (!(fringeExtent>0.) || distance>=fringeExtent) return;
      const double q=distance/fringeExtent;
      const double q2=q*q,q3=q2*q,q4=q3*q,q5=q4*q;
      const double taper=1.-10.*q3+15.*q4-6.*q5;
      const double derivative=(-30.*q2+60.*q3-30.*q4)/fringeExtent;
      const double gaussian=::exp(-.5*::pow(waveNumber*distance,2.));
      longitudinalShape=gaussian*taper;
      const double derivativeByDistance=gaussian*
        (derivative-waveNumber*waveNumber*distance*taper);
      transverseShape=z<0. ? derivativeByDistance/waveNumber : -derivativeByDistance/waveNumber;
    }

    const double transverseCoordinate=x*cosine+y*sine;
    const double transverseField=peakField*::cosh(waveNumber*transverseCoordinate)*transverseShape;
    magnetic[0]=transverseField*cosine;
    magnetic[1]=transverseField*sine;
    magnetic[2]=peakField*::sinh(waveNumber*transverseCoordinate)*longitudinalShape;
  }
};

struct BoostedPlanarUndulator {
  PlanarUndulator magnet;
  double boxOrigin=0.,labOrigin=0.,gamma=1.,gammaBetaC=0.;

  APRL_PLANAR_HD bool enabled() const { return magnet.waveNumber>0.; }

  APRL_PLANAR_HD void sampleBox(const double (&x)[3],double time,
                               double (&e)[3],double (&b)[3]) const {
    double labB[3]={};
    if (enabled()) {
      const double labZ=conservative_orbit::labZ(x[2],time,boxOrigin,labOrigin,gamma,gammaBetaC);
      magnet.sampleRelative(x[0]-magnet.center[0],x[1]-magnet.center[1],
                            labZ-magnet.center[2],labB);
    }
    e[0]=::fma(-gammaBetaC,labB[1],0.);
    e[1]=::fma(gammaBetaC,labB[0],0.);
    e[2]=0.;
    b[0]=gamma*labB[0];
    b[1]=gamma*labB[1];
    b[2]=labB[2];
  }

  APRL_PLANAR_HD void samplePredictedMidpoint(const double (&x)[3],const double (&u)[3],
      double gamma0,double time,double dt,double lightSpeed,double (&e)[3],double (&b)[3]) const {
    double predicted[3];
    const double travel=.5*dt*lightSpeed/gamma0;
    for (unsigned d=0;d<3;++d) predicted[d]=x[d]+travel*u[d];
    sampleBox(predicted,time,e,b);
  }
};

} }
#undef APRL_PLANAR_HD
#endif
