#include "gpu_fields.h"
#include "gpu_runtime.h"
#include "eb_field.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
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
    Buffer<CPMLPlane> planes;
    Buffer<double> history;
    const EBFieldGrid* preparedGrid = nullptr;
    std::uint64_t revision = 0;
  };

  FieldWorkspace& workspace()
  {
    // Many replay grids may pass through the same rank. Their host storage
    // remains accessible and they reuse one set of device allocations.
    // Ordinary field calls invalidate the preceding paired-step token.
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
  __global__ void correctMagneticCPML(Lattice b,Lattice paddedE,const CPMLPlane* planes,
                                      double* history,std::size_t count,double scale,
                                      CowanWeights weights) {
    const std::size_t crossSection=axis==0 ? b.ny*b.nz : (axis==1 ? b.nx*b.nz : b.nx*b.ny);
    for (std::size_t n=firstCell();n<count;n+=cellStride()) {
      const CPMLPlane c=planes[n/crossSection];
      const std::size_t cross=n%crossSection;
      const std::ptrdiff_t i=axis==0 ? c.index : cross%b.nx;
      const std::ptrdiff_t j=axis==1 ? c.index : (axis==0 ? cross%b.ny : cross/b.nx);
      const std::ptrdiff_t k=axis==2 ? c.index : cross/(axis==0 ? b.ny : b.nx);
      const double difference=forwardDifference<axis>(paddedE,i,j,k,weights);
      const double next=c.decay*history[n]+c.drive*difference;
      history[n]=next;
      b.values[b.index(i,j,k)]+=scale*(c.inverseKappaMinusOne*difference+next);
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
                          - currentScale * (current ? current[n] : 0.);
      }
  }
  CowanWeights cowanCurl(EBFieldGrid& fields, const EBElectricHaloView& halo,FieldWorkspace& storage,
                         Lattice (&electric)[3],Lattice (&padded)[3],Lattice (&magnetic)[3]) {
    storage.preparedGrid=nullptr;
    const YeeComponent* ef[]={&fields.ex(),&fields.ey(),&fields.ez()};
    const YeeComponent* bf[]={&fields.bx(),&fields.by(),&fields.bz()};
    const double* lo[]={halo.lowerEx,halo.lowerEy,halo.lowerEz};
    const double* hi[]={halo.upperEx,halo.upperEy,halo.upperEz};
    const auto& c=fields.cowanCoefficients();
    CowanWeights w={{c.alpha[0],c.alpha[1],c.alpha[2]}, {c.beta[0],c.beta[1],c.beta[2]},
                    {c.deltaYZ,c.deltaZX,c.deltaXY}};
    for (int d=0;d<3;++d) {
      electric[d]=copyToDevice(*ef[d],storage.e[d]);
      padded[d]=padComponent(electric[d],d,lo[d],hi[d],storage);
      magnetic[d]=copyToDevice(*bf[d],storage.b[d]);
    }
    const auto& g=fields.geometry();
    const double tx=g.dt/g.dx,ty=g.dt/g.dy,tz=g.dt/g.dz;
    faraday<0><<<blocks(magnetic[0].count()),threads>>>(magnetic[0],padded[2],padded[1],ty,tz,w);
    checkLaunch("Cowan Bx");
    faraday<1><<<blocks(magnetic[1].count()),threads>>>(magnetic[1],padded[0],padded[2],tz,tx,w);
    checkLaunch("Cowan By");
    faraday<2><<<blocks(magnetic[2].count()),threads>>>(magnetic[2],padded[1],padded[0],tx,ty,w);
    checkLaunch("Cowan Bz");
    return w;
  }

  void copyMagneticToHost(EBFieldGrid& fields,FieldWorkspace& storage) {
    YeeComponent* bf[]={&fields.bx(),&fields.by(),&fields.bz()};
    for (int d=0;d<3;++d) storage.b[d].download(bf[d]->data(),bf[d]->size());
  }

  void copyElectricToHost(EBFieldGrid& fields,FieldWorkspace& storage) {
    YeeComponent* ef[]={&fields.ex(),&fields.ey(),&fields.ez()};
    for (int d=0;d<3;++d) storage.e[d].download(ef[d]->data(),ef[d]->size());
  }

  void electricCurl(const Lattice (&e)[3],const Lattice (&b)[3],const double* const (&j)[3],
                    double curlX,double curlY,double curlZ,double currentScale) {
    ampere<0><<<blocks(e[0].count()), threads>>>(e[0],b[2],b[1],j[0],curlY,curlZ,currentScale);
    checkLaunch("Ampere Ex");
    ampere<1><<<blocks(e[1].count()), threads>>>(e[1],b[0],b[2],j[1],curlZ,curlX,currentScale);
    checkLaunch("Ampere Ey");
    ampere<2><<<blocks(e[2].count()), threads>>>(e[2],b[1],b[0],j[2],curlX,curlY,currentScale);
    checkLaunch("Ampere Ez");
  }

  template<int axis>
  void applyCPMLTerm(const MagneticCPMLTerm& term,Lattice b,Lattice paddedE,
                     double scale,CowanWeights weights,FieldWorkspace& storage,
                     const CPMLPlane* residentPlanes,double* residentHistory) {
    if (!term.historySize) return;
    if (!residentHistory) {
      storage.planes.upload(term.planes,term.planeCount);
      storage.history.upload(term.history,term.historySize);
      residentHistory=storage.history.data();
      residentPlanes=storage.planes.data();
    }
    correctMagneticCPML<axis><<<blocks(term.historySize),threads>>>(b,paddedE,residentPlanes,
      residentHistory,term.historySize,scale,weights);
    checkLaunch("Cowan magnetic CPML");
    if (residentHistory==storage.history.data()) storage.history.download(term.history,term.historySize);
  }
  __global__ void shiftMagneticHistory(double* values,std::size_t columns,std::size_t row,
                                       std::size_t layers) {
    // Each column has one owner. Descending z uses the old sample exactly
    // once and leaves the new single-rank inlet history zero.
    for (std::size_t column=firstCell();column<columns;column+=cellStride()) {
      double* base=values+(column/row)*row*layers+column%row;
      for (std::size_t k=layers-1;k>0;--k) base[k*row]=base[(k-1)*row];
      base[0]=0.;
    }
  }
}

struct MagneticCPMLMemory::Storage {
  Buffer<CPMLPlane> planes[6];
  Buffer<double> history[6];
  bool loaded=false;

  bool prepare(const MagneticCPMLTerm (&terms)[6]) {
    if (loaded) return true;
    auto remaining=availableDeviceBytes();
    for (const auto& term:terms) {
      if (term.historySize>remaining/sizeof(double)) return false;
      remaining-=term.historySize*sizeof(double);
      if (term.planeCount>remaining/sizeof(CPMLPlane)) return false;
      remaining-=term.planeCount*sizeof(CPMLPlane);
    }
    // Device availability can change after the budget query. None of the
    // histories have advanced yet, so a partial allocation may be discarded.
    try {
      for (unsigned i=0;i<6;++i) {
        planes[i].resize(terms[i].planeCount);
        history[i].resize(terms[i].historySize);
      }
    } catch (const std::bad_alloc&) {
      for (unsigned i=0;i<6;++i) {
        planes[i].clear();
        history[i].clear();
      }
      return false;
    }
    for (unsigned i=0;i<6;++i) {
      planes[i].upload(terms[i].planes,terms[i].planeCount);
      history[i].upload(terms[i].history,terms[i].historySize);
    }
    loaded=true;
    return true;
  }
};

MagneticCPMLMemory::MagneticCPMLMemory() : storage_(new Storage) {}
MagneticCPMLMemory::~MagneticCPMLMemory()=default;
bool MagneticCPMLMemory::resident() const { return storage_->loaded; }
void MagneticCPMLMemory::download(unsigned term,double* host,std::size_t count) const {
  if (storage_->loaded) storage_->history[term].download(host,count);
}
bool MagneticCPMLMemory::shiftWindow(unsigned term,std::size_t row,std::size_t layers) {
  if (!storage_->loaded) return false;
  const std::size_t count=storage_->history[term].capacity();
  if (count) {
    if (!row || !layers || count%layers || (count/layers)%row)
      throw std::logic_error("Invalid resident CPML history layer layout");
    const auto columns=count/layers;
    shiftMagneticHistory<<<blocks(columns),threads>>>(storage_->history[term].data(),columns,row,layers);
    checkLaunch("move magnetic CPML history by one z plane");
  }
  return true;
}

void advanceMagneticCowan(EBFieldGrid& fields,const EBElectricHaloView& halo) {
  auto& storage=workspace();
  Lattice e[3],padded[3],b[3];
  cowanCurl(fields,halo,storage,e,padded,b);
  copyMagneticToHost(fields,storage);
}

std::uint64_t prepareCowanVacuumCurl(EBFieldGrid& fields,const EBElectricHaloView& halo,
                                     const MagneticCPMLTerm (&terms)[6],MagneticCPMLMemory* histories) {
  auto& storage=workspace();
  Lattice e[3],padded[3],b[3];
  const auto weights=cowanCurl(fields,halo,storage,e,padded,b);
  // If the cap cannot fit this optional CPML workspace, the ordinary
  // magnetic path starts again from untouched host fields and histories.
  auto* resident=(histories && histories->storage_->prepare(terms)) ? histories->storage_.get() : nullptr;
  std::size_t maxPlanes=0,maxHistory=0;
  for (const auto& t:terms) {
    maxPlanes=std::max(maxPlanes,t.planeCount);
    maxHistory=std::max(maxHistory,t.historySize);
  }
  const auto planeBytes=(maxPlanes-std::min(maxPlanes,storage.planes.capacity()))*sizeof(CPMLPlane);
  const auto historyBytes=(maxHistory-std::min(maxHistory,storage.history.capacity()))*sizeof(double);
  if (!resident && (planeBytes || historyBytes)) {
    const auto freeBytes=availableDeviceBytes();
    if (planeBytes>freeBytes || historyBytes>freeBytes-planeBytes) return 0;
    try {
      storage.planes.resize(maxPlanes);
      storage.history.resize(maxHistory);
    } catch (const std::bad_alloc&) {
      storage.planes.clear();
      storage.history.clear();
      return 0;
    }
  }
  const auto& g=fields.geometry();
  const double tx=g.dt/g.dx,ty=g.dt/g.dy,tz=g.dt/g.dz;
  const CPMLPlane* planes[6]={};
  double* history[6]={};
  if (resident) for (unsigned i=0;i<6;++i) {
    planes[i]=resident->planes[i].data();
    history[i]=resident->history[i].data();
  }
  // Native CPML term order fixes the rounding of the two corrections in corners.
  applyCPMLTerm<1>(terms[0],b[0],padded[2],-ty,weights,storage,planes[0],history[0]);
  applyCPMLTerm<2>(terms[1],b[0],padded[1], tz,weights,storage,planes[1],history[1]);
  applyCPMLTerm<2>(terms[2],b[1],padded[0],-tz,weights,storage,planes[2],history[2]);
  applyCPMLTerm<0>(terms[3],b[1],padded[2], tx,weights,storage,planes[3],history[3]);
  applyCPMLTerm<0>(terms[4],b[2],padded[1],-tx,weights,storage,planes[4],history[4]);
  applyCPMLTerm<1>(terms[5],b[2],padded[0], ty,weights,storage,planes[5],history[5]);
  copyMagneticToHost(fields,storage);

  const double curl=g.dt/(SI::mu0*SI::epsilon0);
  const double* zeroCurrent[3]={nullptr,nullptr,nullptr};
  electricCurl(e,b,zeroCurrent,curl/g.dx,curl/g.dy,curl/g.dz,g.dt/SI::epsilon0);
  // The old host E is still available for the conservative field snapshot.
  // A later unrelated field update in the same thread invalidates this token.
  storage.preparedGrid=&fields;
  if (++storage.revision==0) ++storage.revision;
  return storage.revision;
}

bool installCowanVacuumCurl(EBFieldGrid& fields,std::uint64_t token) {
  if (!token) return false;
  auto& storage=workspace();
  if (storage.preparedGrid!=&fields || token!=storage.revision) return false;
  copyElectricToHost(fields,storage);
  storage.preparedGrid=nullptr;
  return true;
}

void advanceAmpere(EBFieldGrid& fields,double curlX,double curlY,double curlZ,double currentScale) {
  auto& storage=workspace();
  storage.preparedGrid=nullptr;
  const YeeComponent* ef[]={&fields.ex(),&fields.ey(),&fields.ez()};
  const YeeComponent* bf[]={&fields.bx(),&fields.by(),&fields.bz()};
  const YeeComponent* jf[]={&fields.jx(),&fields.jy(),&fields.jz()};
  Lattice e[3],b[3];
  const double* j[3];
  for (int d=0;d<3;++d) {
    e[d]=copyToDevice(*ef[d],storage.e[d]);
    b[d]=copyToDevice(*bf[d],storage.b[d]);
    j[d]=copyToDevice(*jf[d],storage.scratch[d]).values;
  }
  electricCurl(e,b,j,curlX,curlY,curlZ,currentScale);
  copyElectricToHost(fields,storage);
}
}
}
