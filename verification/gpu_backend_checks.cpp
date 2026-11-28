#include "eb_cpml.h"
#include "gpu_reference.h"
#include "finite_radiation_screen.h"
#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "gpu_deposit.h"
#include "longitudinal_shape.h"
#include "source_coupling_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace aprl;

void require(bool ok, const std::string& why)
{
  if (!ok) throw std::runtime_error(why);
}

void selectGpu(bool on)
{
  require(setenv("APRL_USE_GPU", on ? "1" : "0", 1) == 0,
          "Cannot select APRL runtime backend");
}

std::array<YeeComponent*, 6> fields(EBFieldGrid& grid)
{
  return {{&grid.ex(), &grid.ey(), &grid.ez(), &grid.bx(), &grid.by(), &grid.bz()}};
}

void seed(YeeComponent& component, double phase, double scale)
{
  for (std::size_t k = 0; k < component.nz(); ++k)
    for (std::size_t j = 0; j < component.ny(); ++j)
      for (std::size_t i = 0; i < component.nx(); ++i) {
        const double a = phase + 0.27*i - 0.43*j + 0.31*k;
        component(i,j,k) = scale * (std::sin(a) + 0.4*std::cos(a + 0.023*i*k));
      }
}

void prepareFields(EBFieldGrid& grid, unsigned haloMask)
{
  auto all = fields(grid);
  for (std::size_t c = 0; c < all.size(); ++c)
    seed(*all[c], 1.19*c, c < 3 ? 1.0 : 1.0/SI::c);

  if (haloMask) {
    EBCPMLParameters p;
    p.cells[0] = 3;
    p.cells[1] = 2;
    const std::size_t offset = (haloMask & 1) ? grid.geometry().nz : 0;
    const std::size_t upper = (haloMask & 2) ? grid.geometry().nz : 0;
    grid.setBoundary(std::unique_ptr<EBBoundaryOperator>(new EBConvolutionalPML(
      grid.geometry(), offset + grid.geometry().nz + upper, offset, p,
      !(haloMask & 1), !(haloMask & 2))));
  }
}

void setCurrent(EBFieldGrid& grid, unsigned step)
{
  const double scale = 0.37 * SI::epsilon0 / grid.geometry().dt;
  seed(grid.jx(), 0.77*step, scale);
  seed(grid.jy(), 0.77*step + 1.1, scale);
  seed(grid.jz(), 0.77*step - 1.4, scale);
}

EBElectricHaloView makeHalos(EBFieldGrid& grid, unsigned mask, unsigned step,
                             std::array<std::vector<double>, 6>& storage)
{
  const auto all = fields(grid);
  EBElectricHaloView halo;
  const double** face[] = {&halo.lowerEx, &halo.lowerEy, &halo.lowerEz,
                           &halo.upperEx, &halo.upperEy, &halo.upperEz};
  for (std::size_t f = 0; f < storage.size(); ++f) {
    if (!(mask & (1u << (f/3)))) continue;
    const YeeComponent& component = *all[f%3];
    auto& values = storage[f];
    values.resize(component.nx()*component.ny());
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = std::sin(0.13*i + 1.13*f - 0.48*step);
    *face[f] = values.data();
  }
  return halo;
}

double relativePeakError(const double* cpu, const double* device, std::size_t count,
                         const std::string& where)
{
  double referencePeak = 0.0, differencePeak = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    require(std::isfinite(cpu[i]) && std::isfinite(device[i]), where + " nonfinite value");
    referencePeak = std::max(referencePeak, std::abs(cpu[i]));
    differencePeak = std::max(differencePeak, std::abs(device[i] - cpu[i]));
  }
  const double relative = differencePeak == 0.0 ? 0.0 : differencePeak/referencePeak;
  if (!(relative <= 3e-12)) {
    std::cerr << where << " relative peak error " << relative << '\n';
    throw std::runtime_error("CPU and GPU results differ");
  }
  return relative;
}

void checkFields(unsigned haloMask)
{
  const double dz = 2e-6;
  const EBGridGeometry geometry(19, 11, 7, 3e-6, 2.5e-6, dz, dz/SI::c,
                                EBMaxwellSolver::CowanZ);
  selectGpu(false);
  EBFieldGrid cpu(geometry), device(geometry);
  prepareFields(cpu, haloMask);
  prepareFields(device, haloMask);
  const auto left = fields(cpu), right = fields(device);
  const char* names[] = {"Ex","Ey","Ez","Bx","By","Bz"};
  std::array<double,6> worst{};
  double historyError = 0.0;
  const std::string which = "Cowan z-halo mask " + std::to_string(haloMask);
  for (unsigned step = 0; step < 5; ++step) {
    setCurrent(cpu, step);
    setCurrent(device, step);
    std::array<std::vector<double>,6> planes;
    const auto halo = makeHalos(cpu, haloMask, step, planes);
    for (unsigned half = 0; half < 2; ++half) {
      const std::string phase = which + " step " + std::to_string(step) +
                                (half == 0 ? " Faraday " : " Ampere ");
      const auto advance = [&](EBFieldGrid& grid) {
        if (half == 0) grid.advanceMagnetic(halo);
        else grid.advanceElectric();
      };
      selectGpu(false);
      const auto before = gpu::launchCount();
      advance(cpu);
      require(gpu::launchCount() == before, phase + "CPU issued device kernel");
      selectGpu(true);
      advance(device);
      require(gpu::launchCount() > before, phase + "device kernel was not issued");
      for (std::size_t c = 0; c < worst.size(); ++c)
        worst[c] = std::max(worst[c], relativePeakError(left[c]->data(), right[c]->data(),
                                                        left[c]->size(), phase + names[c]));
      if (haloMask) {
        const auto& a = static_cast<const EBConvolutionalPML&>(cpu.boundary());
        const auto& b = static_cast<const EBConvolutionalPML&>(device.boundary());
        for (std::size_t h = 0; h < a.checkpointHistoryCount(); ++h) {
          const auto& host = a.checkpointHistory(h);
          const auto& other = b.checkpointHistory(h);
          require(host.size() == other.size(), "Inconsistent CPML history sizes");
          historyError = std::max(historyError, relativePeakError(host.data(), other.data(),
                       host.size(), phase + "CPML history " + std::to_string(h)));
        }
      }
    }
  }
  std::cout << which;
  for (std::size_t c = 0; c < worst.size(); ++c)
    std::cout << " " << names[c] << "=" << worst[c];
  std::cout << " CPML_history=" << historyError << '\n';
}

void checkGather()
{
  using namespace source_coupling_math;
  const EBGridGeometry geometry(18,17,19,.125,.25,.5,.03/SI::c);
  EBFieldGrid grid(geometry);
  auto lattices=fields(grid);
  for (unsigned a=0;a<6;++a) seed(*lattices[a],1.19*a,1./(1.+a));
  Electric old=copyElectric(grid);
  for (unsigned a=0;a<3;++a) seed(old[a],.57*a-1.1,.67);

  Vec origin;
  origin[0]=-.5; origin[1]=-1.; origin[2]=2.;
  const double h[3]={geometry.dx,geometry.dy,geometry.dz};
  const std::size_t count=1027;
  std::vector<gpu::GatherChord> chords(count);
  std::vector<gpu::GatherFields> reference(count),observed(count);
  const NativeHalo halo;
  for (std::size_t n=0;n<count;++n) {
    auto& q=chords[n];
    Vec begin(0.),end(0.),middle(0.);
    for (int d=0;d<3;++d) {
      const double cell=4.+((n/(d+1)+d)%7);
      // Include zero motion, opposite signs, grazing a cell face and
      // coincident versus distinct crossing times in different dimensions.
      const double fraction=n%5==0 ? .5 : ((n*(d+7))%32)/32.;
      const double delta=n%5==0 ? .875 : (static_cast<int>((n*(d+3))%33)-16)/16.;
      begin[d]=origin[d]+h[d]*(cell+fraction);
      end[d]=begin[d]+h[d]*delta;
      middle[d]=.5*(begin[d]+end[d]);
      q.start[d]=(begin[d]-origin[d])/h[d];
      q.delta[d]=(end[d]-begin[d])/h[d];
      q.middle[d]=(middle[d]-origin[d])/h[d];
    }
    auto& expected=reference[n];
    longitudinal_shape::weights(geometry,origin,begin,end,
      [&](unsigned a,long long i,long long j,long long k,double w) {
        expected.electric[a]+=.5*w*((*lattices[a])(i,j,k)+old[a](i,j,k));
      },longitudinal_shape::Shape::LinearBinomial3,true);
    const Vec b=binomialXZMagneticSample(grid,origin,middle,halo);
    for (int a=0;a<3;++a) expected.magnetic[a]=b[a];
  }
  const gpu::GatherBox box={{1,1,1},{14,13,15}};
  const auto before=gpu::launchCount();
  require(gpu::gatherBinomialXZ(grid,old.data(),box,chords.data(),observed.data(),count),
          "Interior chord gather was skipped");
  require(gpu::launchCount()>before,"Interior chord gather did not launch a kernel");
  double peak=0.;
  std::size_t exact=0;
  for (std::size_t n=0;n<count;++n) {
    for (unsigned a=0;a<3;++a) {
      const double de=std::abs(reference[n].electric[a]-observed[n].electric[a]);
      const double db=std::abs(reference[n].magnetic[a]-observed[n].magnetic[a]);
      require(de<=2e-14 && db<=2e-14,"Incorrect signed binomial gather");
      peak=std::max(peak,std::max(de,db));
      exact+=(de==0.)+(db==0.);
    }
  }
  std::cout<<"Binomial gather chords="<<count<<" exact components="<<exact
           <<"/"<<6*count<<" maximum absolute error="<<peak<<'\n';
}

void checkPotentials()
{
  const double x[] = {-1.11, 0.77, -0.62, 0.11}, y[] = {0.15, -0.5, 0.77, 0.43};
  const double z[] = {0.53, 0.24, -0.62, -0.88}, q[] = {2.0, -2.7, -0.74, 1.11};
  selectGpu(true);
  auto context = gpu::ReferencePotentials::create(x,y,z,q,4);
  require(static_cast<bool>(context), "GPU reference potential backend unavailable");
  double largest = 0.0;
  bool sawPositive = false, sawNegative = false;
  for (unsigned count : {3u, 259u, 7u}) {
    std::vector<gpu::ReferencePoint> targets(count);
    std::vector<double> result(count, std::numeric_limits<double>::quiet_NaN());
    for (unsigned i = 0; i < count; ++i)
      targets[i] = {-1.3 + 0.033*(i % 79), 0.12 + 0.002*i, 0.51 - 0.003*i};
    const auto before = gpu::launchCount();
    context->evaluate(targets.data(), count, result.data());
    require(gpu::launchCount() > before, "No Coulomb kernel launch");
    for (unsigned i = 0; i < count; ++i) {
      long double expected = 0.0L, scale = 0.0L;
      for (unsigned s = 0; s < 4; ++s) {
        const long double dx = static_cast<long double>(targets[i].x) - x[s];
        const long double dy = static_cast<long double>(targets[i].y) - y[s];
        const long double dz = static_cast<long double>(targets[i].z) - z[s];
        const long double term = q[s]/std::sqrt(dx*dx + dy*dy + dz*dz);
        expected += term;
        scale += std::abs(term);
      }
      const double error = static_cast<double>(std::abs(result[i] - expected)/scale);
      require(std::isfinite(error) && error <= 5e-14, "Incorrect signed Coulomb potential");
      largest = std::max(largest, error);
      sawPositive |= expected > 0.0L;
      sawNegative |= expected < 0.0L;
    }
  }
  require(sawPositive && sawNegative, "Coulomb targets must span both signs");
  std::cout << "Signed Coulomb potential maximum normalized error=" << largest << '\n';
}

void checkDeposit()
{
  using Vec = FieldVector<Double>;
  constexpr int nx=12, ny=11, nz=10, depth=3;
  const EBGridGeometry geometry(nx,ny,nz,0.6,1.3,0.25,0.035);
  Vec origin; origin[0]=0.18; origin[1]=-0.11; origin[2]=0.52;
  for (unsigned mask=0; mask<5; ++mask) {
    const bool lower=(mask&1)!=0, upper=(mask&2)!=0;
    std::array<std::vector<double>,3> native[3], actual[3];
    gpu::DepositComponent current[3];
    for (int a=0;a<3;++a) {
      const int width=nx+(a!=0), height=ny+(a!=1), planes=nz+(a!=2);
      for (int region=0;region<3;++region) {
        auto& values=native[a][region];
        values.resize(width*height*(region==0?planes:depth));
        for (std::size_t i=0;i<values.size();++i)
          values[i]=static_cast<double>(static_cast<int>(i%37)-18)/71.;
        for (std::size_t i=0;i<values.size();i+=29) values[i]=-0.0;
        actual[a][region]=values;
      }
      current[a]={actual[a][0].data(),actual[a][1].data(),actual[a][2].data(),
                  width,height,planes};
    }

    std::vector<gpu::DepositSegment> batch;
    for (unsigned n=0;n<2049;++n) {
      const double f=(n%29)/31.;
      const double cx=mask==4?5.+0.5*f:((n%13==0)?0.0:((n%17==0)?nx:5.+0.5*f));
      const double cy=mask==4?4.+0.3*f:((n%19==0)?ny:4.+0.3*f);
      const double cz=mask==4?3.+f:((n%11==0)?nz+0.2:((n%7==0)?-0.45:3.+f));
      Vec a,b;
      a[0]=origin[0]+geometry.dx*cx; a[1]=origin[1]+geometry.dy*cy;
      a[2]=origin[2]+geometry.dz*cz;
      b[0]=a[0]+(cx==nx?-0.25:(n%5==0?0.:0.38))*geometry.dx;
      b[1]=a[1]+(cy==ny?-0.35:0.21)*geometry.dy;
      b[2]=a[2]+(n%3==0?-0.82:0.71)*geometry.dz;
      const double charge=(n%2==0?1.:-1.)*(1.+f);
      gpu::DepositSegment seg;
      for (int d=0;d<3;++d)
        seg.scale[d]=charge*(b[d]-a[d])/(geometry.dx*geometry.dy*geometry.dz*geometry.dt);
      double cuts[64];
      const unsigned nCuts=longitudinal_shape::orbitCuts(geometry,origin,a,b,seg.start,seg.delta,cuts);
      for (unsigned s=1;s<nCuts;++s) if (cuts[s]>cuts[s-1]) {
        seg.first=cuts[s-1]; seg.last=cuts[s];
        const double mid=(seg.first+seg.last)*0.5;
        for (int d=0;d<3;++d) seg.cell[d]=static_cast<int>(std::floor(seg.start[d]+mid*seg.delta[d]));
        if (seg.cell[0]==nx) --seg.cell[0];
        if (seg.cell[1]==ny) --seg.cell[1];
        batch.push_back(seg);
      }

      longitudinal_shape::weights(geometry,origin,a,b,[&](unsigned d,long long x,
          long long y,long long z,double weight) {
        const auto& c=current[d];
        if (seg.scale[d]==0. || x<0 || x>=c.nx) return;
        require(y>=0 && y<c.ny,"Deposit fixture y outside native grid");
        int region=0;
        if (z<0) { if (!lower) return; region=1; z+=depth; }
        else if (z>=c.nz) { if (!upper) return; region=2; z-=c.nz; }
        native[d][region].at((z*c.ny+y)*c.nx+x)+=seg.scale[d]*weight;
      },longitudinal_shape::Shape::LinearBinomial3,true);
    }
    selectGpu(true);
    const auto before=gpu::launchCount();
    const std::size_t split=batch.size()/3;
    gpu::depositBinomialXZ(batch.data(),split,current,nx,ny,depth,lower,upper);
    gpu::depositBinomialXZ(batch.data()+split,batch.size()-split,current,nx,ny,depth,lower,upper);
    require(gpu::launchCount()>before,"No batched shaped current kernel launch");
    for (unsigned a=0;a<3;++a) for (unsigned region=0;region<3;++region)
      require(std::memcmp(native[a][region].data(),actual[a][region].data(),
                          native[a][region].size()*sizeof(double))==0,
              "Ordered shaped current differs from native face sum");
    std::cout << "Ordered shaped current collar mask=" << mask << " segments="
              << batch.size() << " signed face current matches CPU" << '\n';
  }
}

void checkLargePotentials()
{
  // Odd extents exercise an unpaired final source and a partial target block.
  const std::size_t sourceCount = 65539, targetCount = 257;
  std::vector<double> x(sourceCount), y(sourceCount), z(sourceCount), q(sourceCount);
  for (std::size_t s = 0; s < sourceCount; ++s) {
    const double sign = (s % 2 == 0) ? 1.0 : -1.0;
    x[s] = sign + 0.5 * ((s * 67 % 997) / 997.0 - 0.5);
    y[s] = (s * 71 % 991) / 991.0 - 0.5;
    z[s] = (s * 79 % 983) / 983.0 - 0.5;
    q[s] = sign * (0.75 + (s * 83 % 977) / 977.0);
  }
  std::vector<gpu::ReferencePoint> targets(targetCount);
  for (std::size_t i = 0; i < targetCount; ++i)
    targets[i] = {-2.0 + 4.0*i/(targetCount - 1), 0.8 + 0.001*(i % 19),
                  -0.2 + 0.007*(i % 43)};

  selectGpu(true);
  auto context = gpu::ReferencePotentials::create(x.data(), y.data(), z.data(), q.data(), sourceCount);
  require(static_cast<bool>(context), "GPU large-source potential backend unavailable");
  std::vector<double> result(targetCount, std::numeric_limits<double>::quiet_NaN());
  const auto before = gpu::launchCount();
  context->evaluate(targets.data(), targetCount, result.data());
  require(gpu::launchCount() > before, "No large-source Coulomb kernel launch");

  long double minReference = 0.0L, maxReference = 0.0L, maxError = 0.0L;
  for (std::size_t i = 0; i < targetCount; ++i) {
    require(std::isfinite(result[i]), "Nonfinite large-source Coulomb potential");
    long double reference = 0.0L;
    for (std::size_t s = 0; s < sourceCount; ++s) {
      const long double dx = static_cast<long double>(targets[i].x) - x[s];
      const long double dy = static_cast<long double>(targets[i].y) - y[s];
      const long double dz = static_cast<long double>(targets[i].z) - z[s];
      reference += q[s] / std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    minReference = std::min(minReference, reference);
    maxReference = std::max(maxReference, reference);
    maxError = std::max(maxError, std::abs(result[i] - reference));
  }
  require(minReference < 0.0L && maxReference > 0.0L, "Large-source potentials must span both signs");
  const long double normalized = maxError / std::max(-minReference, maxReference);
  std::cout << "Large signed Coulomb potential sources=" << sourceCount << " targets=" << targetCount
            << " maximum absolute error / reference peak=" << normalized << '\n';
  require(normalized <= 3e-13L, "Incorrect large-source Coulomb potential");
}
void checkScreenClock()
{
  RadiationScreenSpec spec;
  spec.nx=7; spec.ny=5; spec.dx=2.e-7; spec.dy=3.e-7;
  spec.x0=-3*spec.dx; spec.y0=-2*spec.dy; spec.z=1.e-4;
  spec.timeStep=1.e-15; spec.nt=48;
  spec.timeStart=spec.z/299792458.;
  std::vector<RadiationSegment> path;
  for (int i=0;i<2050;++i) {
    RadiationSegment s{};
    const double displacement=(i%5)*1.e-8;
    s.x0={{displacement,-displacement,0.}};
    s.x1={{displacement,-displacement,0.}};
    s.t0=spec.timeStep*((i%115)/2.-4.);
    // Include clipped hits at either end, repeated single-bin and multi-bin hits.
    s.t1=s.t0+spec.timeStep*(i%3==0 ? 4.2 : .12);
    s.u0={{0.,0.,1200.}};
    s.u1={{.0001*(i%7+1),-.0002,1200.}};
    s.charge=i%2 ? 1.e-19 : -8.e-20;
    path.push_back(s);
  }
  selectGpu(false);
  FiniteRadiationScreen reference(spec); reference.accumulate(path); reference.accumulate(path);
  selectGpu(true);
  FiniteRadiationScreen onCard(spec); onCard.accumulate(path); onCard.accumulate(path);
  const auto& out=onCard.timeField();
  require(out==reference.timeField(),"Signed radiation field or arrival clock changed");
  require(std::any_of(out.begin(),out.end(),[](double x){return x!=0.;}),"Empty radiation screen check");
  auto extreme=path[0];
  extreme.x0[0]=-1.e200;
  extreme.x1[0]=1.e200;
  for (bool device : {false,true}) {
    selectGpu(device);
    FiniteRadiationScreen check(spec);
    bool rejected=false;
    try { check.accumulate({extreme}); }
    catch (const std::domain_error&) { rejected=true; }
    require(rejected,"Nonfinite screen arrival was accepted");
  }
  std::cout<<"Radiation clock reference matches in "<<out.size()<<" signed components\n";
}

} // namespace

int main()
{
  try {
    std::cout << std::scientific << std::setprecision(6);
    selectGpu(true);
    require(aprl::gpu::enabled(), "Device execution was not enabled");
    std::cout << aprl::gpu::configureForRank(0) << '\n';
    for (unsigned mask = 0; mask < 4; ++mask) checkFields(mask);
    checkGather();
    checkDeposit();
    checkPotentials();
    checkLargePotentials();
    checkScreenClock();
    std::cout << "GPU launches=" << aprl::gpu::launchCount() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
