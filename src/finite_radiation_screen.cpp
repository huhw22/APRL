#include "finite_radiation_screen.h"
#include "radiation_ray.h"
#ifdef APRL_HAS_GPU
#include "gpu_runtime.h"
#include "gpu_screen.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aprl
{
  namespace
  {
    using radiation::Source;

    std::size_t product(std::size_t a,std::size_t b)
    {
      if (a && b>std::numeric_limits<std::size_t>::max()/a)
        throw std::length_error("Finite radiation screen dimensions overflow");
      return a*b;
    }

    long double baseTime(long double t,double dz,double origin)
    {
      return (t-origin)+static_cast<long double>(std::abs(dz))/radiation::c;
    }

    void addTimeBins(double* output,const RadiationScreenSpec& spec,
                     long double start,long double end,const double* area)
    {
      const long double left=start/spec.timeStep, right=end/spec.timeStep;
      if (right<0.L || left>=spec.nt) return;
      // A sub-bin impulse has a known integrated field even when its arrival
      // width is below floating-point resolution at the requested clock origin.
      if (right==left)
        {
          const auto bin=static_cast<std::size_t>(left);
          for (unsigned d=0;d<6;++d) output[6*bin+d]+=area[d]/spec.timeStep;
          return;
        }
      const auto first=static_cast<std::size_t>(std::max(0.L,left));
      // A whole segment inside one bin has overlap/(right-left) exactly one.
      // Keep clipped segments on the general path, including the left edge.
      if (left>=0.L && right<=static_cast<long double>(first+1))
        {
          const double scale=1./spec.timeStep;
          for (unsigned d=0;d<6;++d) output[6*first+d]+=area[d]*scale;
          return;
        }
      const auto past=static_cast<std::size_t>(std::min(
          static_cast<long double>(spec.nt),std::ceil(right)));
      for (std::size_t i=first;i<past;++i)
        {
          const long double overlap=std::min(right,static_cast<long double>(i+1))-
                                    std::max(left,static_cast<long double>(i));
          const double scale=static_cast<double>(overlap/(right-left))/spec.timeStep;
          for (unsigned d=0;d<6;++d) output[6*i+d]+=area[d]*scale;
        }
    }
  }

  FiniteRadiationScreen::FiniteRadiationScreen(const RadiationScreenSpec& spec):spec_(spec)
  {
    if (!spec.nx || !spec.ny || !spec.nt ||
        !std::isfinite(spec.x0) || !std::isfinite(spec.y0) || !std::isfinite(spec.z) ||
        !std::isfinite(spec.dx) || !std::isfinite(spec.dy) || spec.dx<=0. || spec.dy<=0. ||
        !std::isfinite(spec.phaseOrigin) ||
        !std::isfinite(spec.x0+(spec.nx-1)*spec.dx) ||
        !std::isfinite(spec.y0+(spec.ny-1)*spec.dy))
      throw std::invalid_argument("Invalid finite radiation screen geometry, output, or phase origin");
    if (spec.nt && (!std::isfinite(spec.timeStart) || !std::isfinite(spec.timeStep) ||
                    !(spec.timeStep>0.) ||
                    !std::isfinite(spec.timeStart+spec.nt*spec.timeStep)))
      throw std::invalid_argument("Invalid finite radiation screen time bins");
    const std::size_t pixels=product(spec.nx,spec.ny);
    timeField_.resize(product(product(pixels,spec.nt),6));
  }

#ifdef APRL_HAS_GPU
  FiniteRadiationScreen::~FiniteRadiationScreen()=default;

  void FiniteRadiationScreen::syncHost() const
  {
    if (device_) device_->download(timeField_);
  }

  FiniteRadiationScreen::FiniteRadiationScreen(const FiniteRadiationScreen& other)
    :released_(other.released_),spec_(other.spec_)
  {
    other.syncHost();
    timeField_=other.timeField_;
  }

  FiniteRadiationScreen& FiniteRadiationScreen::operator=(const FiniteRadiationScreen& other)
  {
    if (this!=&other) *this=FiniteRadiationScreen(other);
    return *this;
  }

  FiniteRadiationScreen::FiniteRadiationScreen(FiniteRadiationScreen&& other) noexcept
    :released_(other.released_),spec_(std::move(other.spec_)),timeField_(std::move(other.timeField_)),
     device_(std::move(other.device_)),hostViewExposed_(other.hostViewExposed_)
  {
    other.released_=true;
  }

  FiniteRadiationScreen& FiniteRadiationScreen::operator=(FiniteRadiationScreen&& other)
  {
    if (this!=&other) {
      if (hostViewExposed_) other.syncHost();
      released_=other.released_;
      spec_=std::move(other.spec_);
      timeField_=std::move(other.timeField_);
      device_=std::move(other.device_);
      hostViewExposed_=hostViewExposed_ || other.hostViewExposed_;
      other.released_=true;
    }
    return *this;
  }
#endif

  const std::vector<double>& FiniteRadiationScreen::timeField() const
  {
#ifdef APRL_HAS_GPU
    syncHost();
    hostViewExposed_=true;
#endif
    return timeField_;
  }

  std::vector<double> FiniteRadiationScreen::releaseTimeField()
  {
#ifdef APRL_HAS_GPU
    syncHost();
    device_.reset();
#endif
    released_=true;
    std::vector<double> result;
    result.swap(timeField_);
    return result;
  }

  std::size_t FiniteRadiationScreen::storageBytes() const
  {
    return sizeof(double)*(timeField_.capacity()+
                           spec_.frequenciesHz.capacity());
  }

  void FiniteRadiationScreen::accumulate(const std::vector<RadiationSegment>& segments)
  {
    if (released_) throw std::logic_error("Finite radiation screen already finalized");
    std::vector<Source> sources;
    sources.reserve(segments.size());
    std::vector<radiation::Clock> clocks;
    clocks.reserve(segments.size());
    for (const auto& segment:segments)
      {
        if (!std::isfinite(segment.t0) || !std::isfinite(segment.t1) ||
            !std::isfinite(segment.charge) || segment.t1<segment.t0)
          throw std::invalid_argument("Invalid lab time or charge in a radiation segment");
        for (unsigned i=0;i<3;++i)
          if (!std::isfinite(segment.x0[i]) || !std::isfinite(segment.x1[i]) ||
              !std::isfinite(segment.u0[i]) || !std::isfinite(segment.u1[i]))
            throw std::invalid_argument("Nonfinite lab state in a radiation segment");
        if (segment.u0==segment.u1 || segment.charge==0.) continue;
        if (segment.t1==segment.t0)
          throw std::invalid_argument("Accelerated radiation segment has zero lab duration");
        Source s;
        s.charge=segment.charge;
        for (unsigned i=0;i<3;++i)
          {
            s.x0.v[i]=segment.x0[i]; s.x1.v[i]=segment.x1[i];
            s.u0.v[i]=segment.u0[i]; s.u1.v[i]=segment.u1[i];
            s.midpoint.v[i]=.5*segment.x0[i]+.5*segment.x1[i];
            s.du.v[i]=segment.u1[i]-segment.u0[i];
          }
        s.gamma0=std::sqrt(1.+radiation::dot(s.u0,s.u0));
        s.gamma1=std::sqrt(1.+radiation::dot(s.u1,s.u1));
        if (!std::isfinite(s.gamma0) || !std::isfinite(s.gamma1))
          throw std::invalid_argument("Proper velocity outside the radiation kernel's numeric range");
        for (unsigned i=0;i<3;++i)
          s.meanBeta.v[i]=(segment.u0[i]+segment.u1[i])/(s.gamma0+s.gamma1);
        radiation::Clock clock={baseTime(segment.t0,spec_.z-segment.x0[2],spec_.timeStart),
                                baseTime(segment.t1,spec_.z-segment.x1[2],spec_.timeStart)};
        clocks.push_back(clock);
        s.base0=static_cast<double>(clock.base0);
        s.base1=static_cast<double>(clock.base1);
        s.tail0=static_cast<double>(clock.base0-s.base0);
        s.tail1=static_cast<double>(clock.base1-s.base1);
        sources.push_back(s);
      }
    if (sources.empty()) return;

    const auto pixels=spec_.nx*spec_.ny;
#ifdef APRL_HAS_GPU
    if (gpu::enabled()) {
      if (!device_) device_.reset(new gpu::ScreenAccumulator);
      if (device_->accumulate(spec_,sources,clocks,timeField_)) {
        if (hostViewExposed_) syncHost();
        return;
      }
    }
    // A switched backend or a screen too large for the smallest GPU batch
    // continues from the last committed time bins in the original CPU code.
    if (device_) {
      syncHost();
      device_.reset();
    }
#endif
    int invalid=0;
    #pragma omp parallel for schedule(static) reduction(|:invalid)
    for (std::size_t p=0;p<pixels;++p)
      {
        const double x=spec_.x0+(p%spec_.nx)*spec_.dx;
        const double y=spec_.y0+(p/spec_.nx)*spec_.dy;
        for (std::size_t i=0; i<sources.size(); ++i)
          {
            const auto& s=sources[i];
            double area[6];
            if (!radiation::areaAt(s,x,y,spec_.z,area)) { invalid|=1; continue; }
            const long double first=clocks[i].base0+radiation::transverseDelay(s.x0,x,y,spec_.z);
            const long double last=clocks[i].base1+radiation::transverseDelay(s.x1,x,y,spec_.z);
            if (!std::isfinite(first) || !std::isfinite(last)) { invalid|=4; continue; }
            if (last<first) { invalid|=2; continue; }
            addTimeBins(&timeField_[6*p*spec_.nt],spec_,first,last,area);
          }
      }
    if (invalid&1) throw std::domain_error("Finite radiation screen intersects a source midpoint");
    if (invalid&4) throw std::domain_error("Nonfinite finite-screen arrival time");
    if (invalid&2) throw std::domain_error("Noncausal lab segment arrival at finite radiation screen");
  }
}
