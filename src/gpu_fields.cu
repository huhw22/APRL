#include "gpu_fields.h"
#include "gpu_runtime.h"
#include "eb_field.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace aprl
{
namespace gpu
{
namespace
{
  // Views preserve the independent stagger and x-contiguous layout of each
  // native component. Kernel arguments contain only dimensions and pointers.
  struct Lattice
  {
    double* values;
    std::ptrdiff_t nx, ny, nz;

    __host__ __device__ std::size_t count() const { return nx * ny * nz; }
    __device__ std::ptrdiff_t index(std::ptrdiff_t i, std::ptrdiff_t j,
                                    std::ptrdiff_t k) const
    {
      return (k * ny + j) * nx + i;
    }
    __device__ std::ptrdiff_t stride(int axis) const
    {
      return axis == 0 ? 1 : (axis == 1 ? nx : nx * ny);
    }
  };

  struct FieldWorkspace
  {
    Buffer<double> e[3], b[3];
    Buffer<double> scratch[3]; // padded E during Faraday, J during Ampere
    Buffer<double> lower[3], upper[3];
  };

  FieldWorkspace& workspace()
  {
    // Many replay grids may pass through the same rank. Their host storage
    // remains authoritative and they reuse one set of device allocations.
    static thread_local FieldWorkspace storage;
    return storage;
  }

  Lattice copyToDevice(const YeeComponent& field, Buffer<double>& buffer)
  {
    buffer.upload(field.data(), field.size());
    return {buffer.data(), static_cast<std::ptrdiff_t>(field.nx()),
            static_cast<std::ptrdiff_t>(field.ny()),
            static_cast<std::ptrdiff_t>(field.nz())};
  }

  const double* copyPlane(const double* plane, std::size_t count, Buffer<double>& buffer)
  {
    if (!plane) return nullptr;
    buffer.upload(plane, count);
    return buffer.data();
  }

  const unsigned int threads = 256;
  unsigned int blocks(std::size_t count)
  {
    return static_cast<unsigned int>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
  }

  __device__ std::size_t firstCell()
  {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  }
  __device__ std::size_t cellStride()
  {
    return static_cast<std::size_t>(blockDim.x) * gridDim.x;
  }

  __device__ void reflect(std::ptrdiff_t& p, std::ptrdiff_t n, bool normal, double& sign)
  {
    if (p >= 0 && p < n) return;
    if (normal) p = (p < 0) ? 0 : n - 1;
    else
      {
        p = (p < 0) ? -p : 2 * (n - 1) - p;
        sign = -sign;
      }
  }

  // Generate the one-cell extension once. The transverse PEC signs apply
  // to MPI/physical z planes as well, including the four edges of each plane.
  __global__ void padElectric(Lattice native, Lattice padded, int axis,
                              const double* lower, const double* upper)
  {
    for (std::size_t n = firstCell(); n < padded.count(); n += cellStride())
      {
        std::ptrdiff_t i = static_cast<std::ptrdiff_t>(n % padded.nx) - 1;
        const std::ptrdiff_t row = n / padded.nx;
        std::ptrdiff_t j = row % padded.ny - 1;
        std::ptrdiff_t k = row / padded.ny - 1;
        double sign = 1.;
        reflect(i, native.nx, axis == 0, sign);
        reflect(j, native.ny, axis == 1, sign);
        const double* plane = k < 0 ? lower : (k >= native.nz ? upper : nullptr);
        if (plane)
          padded.values[n] = sign * plane[j * native.nx + i];
        else
          {
            reflect(k, native.nz, axis == 2, sign);
            padded.values[n] = sign * native.values[native.index(i, j, k)];
          }
      }
  }

  Lattice padComponent(const Lattice& native, int axis, const double* lower,
                       const double* upper, FieldWorkspace& storage)
  {
    const std::ptrdiff_t limit = std::numeric_limits<std::ptrdiff_t>::max();
    if (native.nx > limit - 2 || native.ny > limit - 2 || native.nz > limit - 2 ||
        native.nx + 2 > limit / (native.ny + 2) / (native.nz + 2))
      throw std::overflow_error("GPU padded E component size overflows ptrdiff_t");
    Lattice padded = {nullptr, native.nx + 2, native.ny + 2, native.nz + 2};
    storage.scratch[axis].resize(padded.count());
    padded.values = storage.scratch[axis].data();
    const std::size_t planeSize = native.nx * native.ny;
    const double* lo = copyPlane(lower, planeSize, storage.lower[axis]);
    const double* hi = copyPlane(upper, planeSize, storage.upper[axis]);
    padElectric<<<blocks(padded.count()), threads>>>(native, padded, axis, lo, hi);
    checkLaunch("Cowan E halo extension");
    return padded;
  }

  struct CowanWeights { double alpha[3], beta[3], delta[3]; };

  template<int axis>
  __device__ double smooth(const Lattice& padded, const double* centre, const CowanWeights& w)
  {
    const int a = (axis + 1) % 3, b = (axis + 2) % 3;
    const std::ptrdiff_t sa = padded.stride(a), sb = padded.stride(b);
    double result = w.alpha[axis] * centre[0];
    // Match the signed scalar CPU stencil's accumulation order at all sites.
    for (int dir = -1; dir <= 1; dir += 2)
      {
        result += w.beta[a] * centre[dir * sa];
        result += w.beta[b] * centre[dir * sb];
      }
    for (int da = -1; da <= 1; da += 2)
      for (int db = -1; db <= 1; db += 2)
        result += w.delta[axis] * centre[da * sa + db * sb];
    return result;
  }

  template<int axis>
  __device__ double forwardDifference(const Lattice& padded, std::ptrdiff_t i,
                                      std::ptrdiff_t j, std::ptrdiff_t k, const CowanWeights& w)
  {
    const double* c = padded.values + padded.index(i + 1, j + 1, k + 1);
    return smooth<axis>(padded, c + padded.stride(axis), w) - smooth<axis>(padded, c, w);
  }

  template<int axis>
  __global__ void faraday(Lattice output, Lattice positive, Lattice negative,
                          double dtOverA, double dtOverB, CowanWeights w)
  {
    const int a = (axis + 1) % 3, b = (axis + 2) % 3;
    for (std::size_t n = firstCell(); n < output.count(); n += cellStride())
      {
        const std::ptrdiff_t i = n % output.nx, row = n / output.nx;
        const std::ptrdiff_t j = row % output.ny, k = row / output.ny;
        output.values[n] -= dtOverA * forwardDifference<a>(positive, i, j, k, w)
                          - dtOverB * forwardDifference<b>(negative, i, j, k, w);
      }
  }

  template<int axis>
  __global__ void ampere(Lattice output, Lattice positive, Lattice negative,
                         const double* current, double curlA, double curlB, double currentScale)
  {
    const int a = (axis + 1) % 3, b = (axis + 2) % 3;
    for (std::size_t n = firstCell(); n < output.count(); n += cellStride())
      {
        const std::ptrdiff_t i = n % output.nx, row = n / output.nx;
        const std::ptrdiff_t j = row % output.ny, k = row / output.ny;
        // The boundary callback and slab exchange own both transverse ends.
        if ((axis != 0 && (i == 0 || i == output.nx - 1)) ||
            (axis != 1 && (j == 0 || j == output.ny - 1)) ||
            (axis != 2 && (k == 0 || k == output.nz - 1))) continue;
        const double* p = positive.values + positive.index(i, j, k);
        const double* q = negative.values + negative.index(i, j, k);
        output.values[n] += curlA * (p[0] - p[-positive.stride(a)])
                          - curlB * (q[0] - q[-negative.stride(b)])
                          - currentScale * current[n];
      }
  }
}

void advanceMagneticCowan(EBFieldGrid& fields, const EBElectricHaloView& halo)
{
  FieldWorkspace& storage = workspace();
  const YeeComponent* ef[] = {&fields.ex(), &fields.ey(), &fields.ez()};
  YeeComponent* bf[] = {&fields.bx(), &fields.by(), &fields.bz()};
  const double* lo[] = {halo.lowerEx, halo.lowerEy, halo.lowerEz};
  const double* hi[] = {halo.upperEx, halo.upperEy, halo.upperEz};
  const EBCowanCoefficients& c = fields.cowanCoefficients();
  CowanWeights w = {{c.alpha[0],c.alpha[1],c.alpha[2]}, {c.beta[0],c.beta[1],c.beta[2]},
                    {c.deltaYZ,c.deltaZX,c.deltaXY}};
  Lattice e[3], b[3];
  for (int d = 0; d < 3; ++d)
    {
      Lattice native = copyToDevice(*ef[d], storage.e[d]);
      e[d] = padComponent(native, d, lo[d], hi[d], storage);
      b[d] = copyToDevice(*bf[d], storage.b[d]);
    }
  const EBGridGeometry& g = fields.geometry();
  const double tx = g.dt / g.dx, ty = g.dt / g.dy, tz = g.dt / g.dz;
  faraday<0><<<blocks(b[0].count()), threads>>>(b[0], e[2], e[1], ty, tz, w);
  checkLaunch("Cowan Bx");
  faraday<1><<<blocks(b[1].count()), threads>>>(b[1], e[0], e[2], tz, tx, w);
  checkLaunch("Cowan By");
  faraday<2><<<blocks(b[2].count()), threads>>>(b[2], e[1], e[0], tx, ty, w);
  checkLaunch("Cowan Bz");
  for (int d = 0; d < 3; ++d) storage.b[d].download(bf[d]->data(), bf[d]->size());
}

void advanceAmpere(EBFieldGrid& fields, double curlX, double curlY, double curlZ, double currentScale)
{
  FieldWorkspace& storage = workspace();
  YeeComponent* ef[] = {&fields.ex(), &fields.ey(), &fields.ez()};
  const YeeComponent* bf[] = {&fields.bx(), &fields.by(), &fields.bz()};
  const YeeComponent* jf[] = {&fields.jx(), &fields.jy(), &fields.jz()};
  Lattice e[3], b[3], j[3];
  for (int d = 0; d < 3; ++d)
    {
      e[d] = copyToDevice(*ef[d], storage.e[d]);
      b[d] = copyToDevice(*bf[d], storage.b[d]);
      j[d] = copyToDevice(*jf[d], storage.scratch[d]);
    }
  ampere<0><<<blocks(e[0].count()), threads>>>(e[0], b[2], b[1], j[0].values, curlY, curlZ, currentScale);
  checkLaunch("Ampere Ex");
  ampere<1><<<blocks(e[1].count()), threads>>>(e[1], b[0], b[2], j[1].values, curlZ, curlX, currentScale);
  checkLaunch("Ampere Ey");
  ampere<2><<<blocks(e[2].count()), threads>>>(e[2], b[1], b[0], j[2].values, curlX, curlY, currentScale);
  checkLaunch("Ampere Ez");
  for (int d = 0; d < 3; ++d) storage.e[d].download(ef[d]->data(), ef[d]->size());
}
}
}
