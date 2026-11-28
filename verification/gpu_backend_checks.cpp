#include "eb_cpml.h"
#include "gpu_reference.h"
#include "gpu_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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
} // namespace

int main()
{
  try {
    std::cout << std::scientific << std::setprecision(6);
    selectGpu(true);
    require(aprl::gpu::enabled(), "Device execution was not enabled");
    std::cout << aprl::gpu::configureForRank(0) << '\n';
    for (unsigned mask = 0; mask < 4; ++mask) checkFields(mask);
    checkPotentials();
    std::cout << "GPU launches=" << aprl::gpu::launchCount() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
