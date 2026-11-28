#include "eb_cpml.h"
#include "gpu_reference.h"
#include "finite_radiation_screen.h"
#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "gpu_fields.h"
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
#include <utility>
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

// Access the coupled operator independently of the moving-window controller.
class TestPairedPML : public EBConvolutionalPML {
public:
  using EBConvolutionalPML::EBConvolutionalPML;
  using EBConvolutionalPML::prepareGpuVacuumCurl;
  using EBConvolutionalPML::prepareGpuElectricResponse;
  using EBConvolutionalPML::hasGpuElectricResponse;
  using EBConvolutionalPML::hasResidentElectricBoundary;
  using EBConvolutionalPML::applyResidentElectricBoundary;
  using EBConvolutionalPML::undoResidentElectricBoundary;
  using EBConvolutionalPML::applyGpuElectricResponse;
  using EBConvolutionalPML::shiftGpuHistory;
};

void checkPairedCowan() {
  const EBGridGeometry g(19,11,9,3.e-6,2.5e-6,2.e-6,2.e-6/SI::c,EBMaxwellSolver::CowanZ);
  EBFieldGrid cpu(g),device(g);
  EBCPMLParameters p;
  p.cells[0]=3; p.cells[1]=2; p.cells[2]=2;
  for (auto* grid : {&cpu,&device}) {
    prepareFields(*grid,0);
    std::unique_ptr<TestPairedPML> pml(new TestPairedPML(g,g.nz,0,p,true,true));
    for (std::size_t h=0;h<pml->checkpointHistoryCount();++h) {
      std::vector<double> history(pml->checkpointHistorySize(h));
      for (std::size_t n=0;n<history.size();++n)
        history[n]=std::sin(.09*n+.61*h)*(h<6 ? .11 : .11/SI::c);
      pml->restoreCheckpointHistory(h,history);
    }
    grid->setBoundary(std::move(pml));
  }
  auto& gpuPML=static_cast<TestPairedPML&>(device.boundary());
  auto& cpuPML=static_cast<TestPairedPML&>(cpu.boundary());
  const std::vector<double>* heldHistory=nullptr;
  auto left=fields(cpu),right=fields(device);
  std::size_t values=0,exact=0;
  const auto check=[&](const double* a,const double* b,std::size_t n) {
    relativePeakError(a,b,n,"paired Cowan fields/CPML");
    values+=n;
    for (std::size_t i=0;i<n;++i) if (a[i]==b[i]) ++exact;
  };
  for (unsigned step=0;step<5;++step) {
    // Include a nonzero triangular corner, both outer E halo planes, and
    // native histories restored on the host before a subsequent step.
    std::array<std::vector<double>,6> planes;
    const auto halo=makeHalos(cpu,step%4,step,planes);
    selectGpu(false);
    cpu.advanceMagnetic(halo);
    selectGpu(true);
    const auto token=gpuPML.prepareGpuVacuumCurl(device,halo);
    require(token!=0,"Paired GPU field step was skipped");
    for (unsigned d=0;d<6;++d) check(left[d]->data(),right[d]->data(),left[d]->size());
    selectGpu(false);
    cpu.advanceElectric();
    selectGpu(true);
    if (step==2) {
      EBFieldGrid unrelated(g);
      unrelated.advanceMagnetic();
      require(!gpu::installCowanVacuumCurl(device,token),"Overwritten field workspace was accepted");
      device.advanceElectric();
    } else {
      require(gpu::installCowanVacuumCurl(device,token),"Missing paired electric curl");
      require(!gpu::installCowanVacuumCurl(device,token),"Reused paired electric curl");
      device.boundary().afterElectricUpdate(device);
    }
    for (unsigned d=0;d<6;++d) check(left[d]->data(),right[d]->data(),left[d]->size());
    for (std::size_t h=0;h<cpuPML.checkpointHistoryCount();++h) {
      const auto a=cpuPML.copyCheckpointHistory(h);
      const auto b=gpuPML.copyCheckpointHistory(h);
      check(a.data(),b.data(),a.size());
      if (h==0 && heldHistory) check(a.data(),heldHistory->data(),a.size());
    }
    if (step==0 || step==2) {
      for (unsigned h : {0u,3u,4u,5u}) {
        const auto& component=*left[3+h/2];
        const auto layers=component.nz(),row=(h==3 || h==4) ? component.ny() : component.nx();
        auto& values=cpuPML.checkpointHistory(h);
        for (std::size_t first=0;first<values.size();first+=layers*row) {
          std::copy_backward(values.begin()+first,values.begin()+first+(layers-1)*row,
                             values.begin()+first+layers*row);
          std::fill_n(values.begin()+first,row,0.);
        }
        require(gpuPML.shiftGpuHistory(h,row,layers),"Missing resident transverse CPML history");
        const auto shifted=gpuPML.copyCheckpointHistory(h);
        check(values.data(),shifted.data(),shifted.size());
      }
    }
    if (step==1) {
      auto changed=cpuPML.copyCheckpointHistory(0);
      for (auto& value:changed) value*=.875;
      cpuPML.restoreCheckpointHistory(0,changed);
      gpuPML.restoreCheckpointHistory(0,changed);
    }
    if (step==3) {
      const auto& readOnlyPML=gpuPML;
      heldHistory=&readOnlyPML.checkpointHistory(0);
      require(!gpuPML.shiftGpuHistory(0,1,1),"Escaped host CPML reference lost coherence");
    }
  }
  std::cout<<"Paired Cowan both curls and restored CPML histories exact values="<<exact<<"/"<<values<<'\n';
}

void checkPairedElectricCPML() {
  const EBGridGeometry g(19,11,9,3.e-6,2.5e-6,2.e-6,2.e-6/SI::c,EBMaxwellSolver::CowanZ);
  EBFieldGrid cpu(g),device(g);
  EBCPMLParameters p;
  p.cells[0]=3; p.cells[1]=2;
  for (auto grid:{&cpu,&device}) {
    prepareFields(*grid,0);
    std::unique_ptr<TestPairedPML> pml(new TestPairedPML(g,g.nz,0,p,false,false));
    for (unsigned h=6;h<12;++h) {
      auto v=pml->copyCheckpointHistory(h);
      for (std::size_t i=0;i<v.size();++i) v[i]=std::sin(.09*i+.61*h)/SI::c;
      pml->restoreCheckpointHistory(h,v);
    }
    grid->setBoundary(std::move(pml));
  }
  auto& native=static_cast<TestPairedPML&>(cpu.boundary());
  auto& paired=static_cast<TestPairedPML&>(device.boundary());
  auto left=fields(cpu),right=fields(device);
  const auto checkE=[&]() {
    for (unsigned c=0;c<3;++c)
      relativePeakError(left[c]->data(),right[c]->data(),left[c]->size(),"paired electric CPML");
  };
  for (unsigned step=0;step<4;++step) {
    std::array<std::vector<double>,6> planes;
    const auto halo=makeHalos(cpu,3,step,planes);
    selectGpu(false); cpu.advanceMagnetic(halo);
    selectGpu(true);
    const auto token=paired.prepareGpuVacuumCurl(device,halo);
    paired.prepareGpuElectricResponse(device,token);
    require(paired.hasGpuElectricResponse()==(step!=3),"Electric CPML reference eligibility");
    require(gpu::installCowanVacuumCurl(device,token),"Missing paired vacuum field");
    for (unsigned c=0;c<3;++c)
      std::copy_n(right[c]->data(),right[c]->size(),left[c]->data());
    if (step!=3) {
      std::array<std::vector<double>,6> previous;
      for (unsigned t=0;t<6;++t) previous[t]=native.copyCheckpointHistory(6+t);
      native.afterElectricUpdate(cpu);
      paired.applyGpuElectricResponse(device,false);
      checkE();
      for (unsigned t=0;t<6;++t) {
        const auto beforeCommit=paired.copyCheckpointHistory(6+t);
        relativePeakError(beforeCommit.data(),previous[t].data(),beforeCommit.size(),"preview history advanced");
        native.restoreCheckpointHistory(6+t,previous[t]);
      }
    }
    // Change the field between preview and commit, as a converged current does.
    for (unsigned c=0;c<3;++c) {
      seed(*left[c],.23*c+step,1.2);
      seed(*right[c],.23*c+step,1.2);
    }
    native.afterElectricUpdate(cpu);
    if (step==3) paired.afterElectricUpdate(device);
    else paired.applyGpuElectricResponse(device,true);
    checkE();
    for (unsigned t=0;t<6;++t) {
      auto v=native.copyCheckpointHistory(6+t);
      const auto u=paired.copyCheckpointHistory(6+t);
      relativePeakError(v.data(),u.data(),v.size(),"committed electric CPML history");
      if (step>=2 || v.empty()) continue;
      const auto& e=*left[t/2];
      const auto axis=(t/2+1+t%2)%3;
      const auto row=axis==0 ? e.ny() : e.nx();
      require(paired.shiftGpuHistory(6+t,row,e.nz()),"Missing resident electric history");
      for (std::size_t first=0;first<v.size();first+=e.nz()*row) {
        std::copy_backward(v.begin()+first,v.begin()+first+(e.nz()-1)*row,v.begin()+first+e.nz()*row);
        std::fill_n(v.begin()+first,row,0.);
      }
      native.restoreCheckpointHistory(6+t,v);
    }
    if (step==2) {
      auto& escaped=paired.checkpointHistory(10);
      auto changed=native.copyCheckpointHistory(10);
      escaped[1]=changed[1]=-.031/SI::c;
      native.restoreCheckpointHistory(10,changed);
    }
  }
  std::cout<<"Paired electric CPML preview, current-corrected commit, remap and host view agree\n";
}

// Exercise the exact preview subtraction at corners and in a thin domain
// where opposite preview bands overlap. Include a nonzero moving inlet.
void checkResidentElectric(unsigned ny) {
  const EBGridGeometry g(19,ny,9,3.e-6,2.5e-6,2.e-6,2.e-6/SI::c,EBMaxwellSolver::CowanZ);
  EBCPMLParameters p; p.cells[0]=3;p.cells[1]=2;
  std::array<std::vector<double>,3> expected,preview;
  for (unsigned mode=0;mode<2;++mode) {
    EBFieldGrid f(g);prepareFields(f,0);
    TestPairedPML boundary(g,g.nz,0,p,false,false);
    for (unsigned h=0;h<12;++h) {
      auto v=boundary.copyCheckpointHistory(h);
      for (std::size_t i=0;i<v.size();++i) v[i]=std::sin(i*.031+h)*(h<6 ? .01 : .01/SI::c);
      boundary.restoreCheckpointHistory(h,v);
    }
    std::array<std::vector<double>,6> planes;
    const auto halo=makeHalos(f,3,0,planes);
    const gpu::MagneticHostBox box={{1,1,0},{7,6,5}};
    const auto token=boundary.prepareGpuVacuumCurl(f,halo,mode ? &box : nullptr,mode);
    boundary.prepareGpuElectricResponse(f,token);
    require(boundary.hasResidentElectricBoundary(f)==bool(mode),"Unexpected E residency");
    gpu::finishElectricPreparation(f,token);
    require(gpu::installCowanVacuumCurl(f,token),"Missing vacuum E");
    auto all=fields(f);
    auto inlet=[&]() {
      for (unsigned a=0;a<2;++a) for (std::size_t i=0;i<all[a]->nx()*all[a]->ny();++i)
        all[a]->data()[i]=.51+.002*i+a;
    };
    if (!mode) {
      std::array<std::vector<double>,3> before;
      for (unsigned a=0;a<3;++a) before[a].assign(all[a]->data(),all[a]->data()+all[a]->size());
      boundary.applyGpuElectricResponse(f,false);inlet();
      for (unsigned a=0;a<3;++a) {
        preview[a].assign(all[a]->data(),all[a]->data()+all[a]->size());
        for (std::size_t i=0;i<all[a]->size();++i)
          all[a]->data()[i]-=preview[a][i]-before[a][i];
      }
      boundary.applyGpuElectricResponse(f,true);inlet();
    } else {
      inlet();boundary.applyResidentElectricBoundary(f,true);
      for (unsigned a=0;a<3;++a) for (auto k=box.first[2];k<box.end[2];++k)
        for (auto j=box.first[1];j<box.end[1];++j) for (auto i=box.first[0];i<box.end[0];++i) {
          const auto index=(k*all[a]->ny()+j)*all[a]->nx()+i;
          require(all[a]->data()[index]==preview[a][index],"Host candidate differs from boundary preview");
        }
      boundary.undoResidentElectricBoundary(f);inlet();boundary.applyResidentElectricBoundary(f,false);
    }
    for (unsigned a=0;a<3;++a) {
      auto& c=*all[a];const auto n=c.nx()*c.ny();
      std::vector<double> entry(n,.23+a);
      if (!mode) {
        std::copy_backward(c.data(),c.data()+c.size()-n,c.data()+c.size());
        std::copy(entry.begin(),entry.end(),c.data());
      } else require(gpu::shiftCowanElectric(f,a,entry.data(),true,p.cells[0],p.cells[1]),
                     "Resident E shift was skipped");
    }
    // Model the host charge match at the central aperture using all retained
    // Yee components. Only the newly inserted normal component is changed.
    for (std::size_t j=p.cells[1]+1;j<g.ny-p.cells[1];++j)
      for (std::size_t i=p.cells[0]+1;i<g.nx-p.cells[0];++i)
        f.ez()(i,j,0)=f.ez()(i,j,1)+.125*(f.ex()(i,j,1)-f.ey()(i,j,1));
    if (mode) {gpu::installCowanNormalInlet(f);gpu::materializeCowanMagnetic(f);}
    for (unsigned a=0;a<3;++a) {
      const auto& c=*all[a];
      if (!mode) expected[a].assign(c.data(),c.data()+c.size());
      else require(!std::memcmp(c.data(),expected[a].data(),c.size()*sizeof(double)),
                   "Resident E window shift, boundary or inlet differs");
    }
  }
}

void checkResidentMagnetic() {
  const EBGridGeometry g(19,11,9,3.e-6,2.5e-6,2.e-6,2.e-6/SI::c,EBMaxwellSolver::CowanZ);
  const gpu::MagneticHostBox boxes[]={{{2,3,4},{5,6,7}},{{16,8,6},{20,12,10}}};
  std::vector<double> expected[2][3];
  selectGpu(true);
  for (unsigned mode=0;mode<2;++mode) {
    EBFieldGrid grid(g);
    prepareFields(grid,0);
    auto all=fields(grid);
    gpu::MagneticCPMLMemory histories;
    const gpu::MagneticCPMLTerm terms[6]={};
    for (unsigned step=0;step<2;++step) {
      std::array<std::vector<double>,6> planes;
      auto halo=makeHalos(grid,3,step,planes);
      const auto before=gpu::resourceUsage();
      const auto token=gpu::prepareCowanVacuumCurl(grid,halo,terms,&histories,mode ? &boxes[step] : nullptr);
      require(token!=0,"Missing vacuum update during magnetic residency test");
      const auto after=gpu::resourceUsage();
      std::size_t samples=0;
      const double* resident[3]={};
      require(gpu::residentCowanMagnetic(grid,resident)==bool(mode),"Incorrect magnetic grid ownership");
      for (unsigned d=0;d<3;++d) {
        auto& b=*all[3+d];
        if (!mode) expected[step][d].assign(b.data(),b.data()+b.size());
        else {
          const auto& box=boxes[step];
          for (auto k=box.first[2];k<std::min(box.end[2],b.nz());++k)
            for (auto j=box.first[1];j<std::min(box.end[1],b.ny());++j)
              for (auto i=box.first[0];i<std::min(box.end[0],b.nx());++i) {
                ++samples;
                require(b(i,j,k)==expected[step][d][(k*b.ny()+j)*b.nx()+i],
                        "Host magnetic patch differs from full Yee component");
              }
        }
      }
      if (mode) require(after.downloadBytes-before.downloadBytes==samples*sizeof(double),
                        "Partial magnetic readback transferred unexpected samples");
      require(gpu::installCowanVacuumCurl(grid,token),"Missing paired electric response");
      if (step==0) for (unsigned d=0;d<3;++d) {
        auto& b=*all[3+d];
        const auto plane=b.nx()*b.ny();
        std::vector<double> inlet(plane);
        for (std::size_t i=0;i<plane;++i) inlet[i]=(i+d*.125)*1.e-11;
        if (mode)
          require(gpu::shiftCowanMagnetic(grid,d,inlet.data()),"Resident window shift was skipped");
        else {
          std::copy_backward(b.data(),b.data()+b.size()-plane,b.data()+b.size());
          std::copy(inlet.begin(),inlet.end(),b.data());
        }
      }
    }
    if (mode) {
      gpu::materializeCowanMagnetic(grid);
      for (unsigned d=0;d<3;++d) {
        const auto& b=*all[3+d];
        require(std::equal(b.data(),b.data()+b.size(),expected[1][d].begin()),
                "Rematerialized full magnetic field differs after window shift");
      }
    }
  }
  std::cout<<"Resident magnetic moving patches, window shift and full field agree exactly\n";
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

void checkDeposit(bool budgetTest=false)
{
  using Vec = FieldVector<Double>;
  constexpr int depth=3;
  Vec origin; origin[0]=0.18; origin[1]=-0.11; origin[2]=0.52;
  for (unsigned mask=0; mask<6; ++mask) {
    // In the normal run a 348-face patch and 32,767 segments exceed the
    // logical dense tile limit. An odd count gives unequal final tiles.
    // In the limited run the last patch alone exceeds the four MiB cap.
    const bool tiled=!budgetTest && mask==5;
    const bool forceHost=budgetTest && mask==5;
    const int nx=forceHost?68:12, ny=forceHost?68:11, nz=forceHost?68:10;
    const EBGridGeometry geometry(nx,ny,nz,0.6,1.3,0.25,0.035);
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
    const unsigned orbits=tiled ? 32767 : (forceHost ? 24 : (budgetTest ? 12001 : 2049));
    for (unsigned n=0;n<orbits;++n) {
      const double f=(n%29)/31.;
      const bool far=forceHost && (n%2);
      double cx=far ? nx-3. : mask==4?5.+0.5*f:((n%13==0)?0.0:((n%17==0)?nx:5.+0.5*f));
      double cy=far ? ny-3. : mask==4?4.+0.3*f:((n%19==0)?ny:4.+0.3*f);
      double cz=far ? nz-3. : mask==4?3.+f:((n%11==0)?nz+0.2:((n%7==0)?-0.45:3.+f));
      double dz=n%3==0?-0.82:0.71;
      if (tiled) {
        cx=3.2+n%3+0.05*f;
        cy=3.3+(n/3)%3+0.05*f;
        cz=3.5+(n/9)%3+0.05*f;
        dz=n%3==0?-0.22:0.21;
      }
      Vec a,b;
      a[0]=origin[0]+geometry.dx*cx; a[1]=origin[1]+geometry.dy*cy;
      a[2]=origin[2]+geometry.dz*cz;
      b[0]=a[0]+(cx==nx?-0.25:(n%5==0?0.:0.38))*geometry.dx;
      b[1]=a[1]+(cy==ny?-0.35:0.21)*geometry.dy;
      b[2]=a[2]+dz*geometry.dz;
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
    const auto beforeResources=gpu::resourceUsage();
    const std::size_t split=tiled ? 0 : batch.size()/3;
    gpu::depositBinomialXZ(batch.data(),split,current,nx,ny,depth,lower,upper);
    gpu::depositBinomialXZ(batch.data()+split,batch.size()-split,current,nx,ny,depth,lower,upper);
    if (tiled) {
      const auto after=gpu::resourceUsage();
      require(batch.size()==orbits, "Compact test chords crossed a cell");
      require(after.downloadBytes-beforeResources.downloadBytes==348*sizeof(double),
              "Compact test did not cover 348 native faces");
      // Each tagged tile emits its 64 slots, then folds them into current.
      require(gpu::launchCount()-before>=4,
              "Oversized compact patch launched "+std::to_string(gpu::launchCount()-before)+" kernels");
      require(after.downloads-beforeResources.downloads==1 && after.uploads-beforeResources.uploads==2,
              "Compact deposition tiles did not share a single current transfer");
    }
    require((gpu::launchCount()>before)==!forceHost,"Unexpected device or host deposit path");
    if (budgetTest && !forceHost) require(gpu::launchCount()-before>6,"Budget did not exercise adaptive contiguous deposits");
    for (unsigned a=0;a<3;++a) for (unsigned region=0;region<3;++region)
      require(std::memcmp(native[a][region].data(),actual[a][region].data(),
                          native[a][region].size()*sizeof(double))==0,
              "Ordered shaped current differs from native face sum");
    std::cout << "Ordered shaped current collar mask=" << mask << " segments="
              << batch.size() << " signed face current matches CPU" << '\n';
  }
}

void checkOrderedDepositGaps()
{
  constexpr int extent=8;
  const EBGridGeometry geometry(extent,extent,extent,1.,1.,1.,1.);
  FieldVector<Double> origin;
  for (int d=0;d<3;++d) origin[d]=0.;
  YeeComponent expected[3], actual[3];
  gpu::DepositComponent current[3];
  for (unsigned d=0;d<3;++d) {
    const int nx=extent+(d!=0), ny=extent+(d!=1), nz=extent+(d!=2);
    expected[d].resize(nx,ny,nz);
    expected[d].fill(-0.);
    actual[d]=expected[d];
    current[d]={actual[d].data(),nullptr,nullptr,nx,ny,nz};
  }

  // Only four of these chords touch the first cloud. Two entire 128-chord
  // groups miss it, while the final group contains only three chords.
  std::vector<gpu::DepositSegment> segments(515);
  const double large=std::ldexp(1.,55);
  for (std::size_t i=0;i<segments.size();++i) {
    const bool firstCloud=i==31 || i==64 || i==384 || i==514;
    auto& s=segments[i];
    s.cell[0]=3; s.cell[1]=firstCloud ? 2 : 5; s.cell[2]=3;
    s.start[0]=3.25; s.start[1]=s.cell[1]; s.start[2]=3.5;
    s.delta[0]=0.25;
    s.scale[0]=-1.;
    if (firstCloud) {
      s.scale[0]=1.;
      if (i==31) s.scale[0]=large;
      if (i==384) s.scale[0]=-large;
    }
    s.last=1.;
    FieldVector<Double> begin,end;
    for (int d=0;d<3;++d) {
      begin[d]=s.start[d];
      end[d]=begin[d]+s.delta[d];
    }
    longitudinal_shape::weights(geometry,origin,begin,end,
      [&](unsigned d,long long x,long long y,long long z,double weight) {
        if (d==0) expected[d](x,y,z)+=s.scale[d]*weight;
      },longitudinal_shape::Shape::LinearBinomial3,true);
  }
  require(expected[0](3,2,3)==3./16., "Fixture lost its order-sensitive cancellation");
  require(expected[0](3,3,3)==0. && !std::signbit(expected[0](3,3,3)),
          "Positive zero on the cloud edge must change the incoming negative zero");
  require(expected[0](3,4,3)==0. && std::signbit(expected[0](3,4,3)) &&
          expected[0](3,6,3)==0. && std::signbit(expected[0](3,6,3)),
          "Untouched faces and faces receiving only negative zero must retain negative zero");
  selectGpu(true);
  const auto before=gpu::launchCount();
  gpu::depositBinomialXZ(segments.data(),segments.size(),current,extent,extent,0,false,false);
  require(gpu::launchCount()>before,"Compact gapped deposit must run on device");
  for (unsigned d=0;d<3;++d)
    require(std::memcmp(actual[d].data(),expected[d].data(),expected[d].size()*sizeof(double))==0,
            "Ordered compact deposit changed signed zero or the order of current additions");
  std::cout<<"Ordered compact deposit preserves sparse face sums and signed zero\n";
}

void checkOrderedLowerHaloReuse()
{
  constexpr int extent=8,depth=4;
  const EBGridGeometry geometry(extent,extent,extent,1.,1.,1.,1.);
  FieldVector<Double> origin;
  for (int d=0;d<3;++d) origin[d]=0.;
  YeeComponent expected[3][2],actual[3][2]; // Interior and lower halo
  gpu::DepositComponent current[3];
  for (int d=0;d<3;++d) {
    const int nx=extent+(d!=0),ny=extent+(d!=1),nz=extent+(d!=2);
    for (int region=0;region<2;++region) {
      expected[d][region].resize(nx,ny,region ? depth : nz);
      expected[d][region].fill(-0.);
      actual[d][region]=expected[d][region];
    }
    current[d]={actual[d][0].data(),actual[d][1].data(),nullptr,nx,ny,nz};
  }
  selectGpu(true);
  std::vector<gpu::DepositSegment> segments(257);
  for (int pass=0;pass<2;++pass) {
    for (unsigned i=0;i<segments.size();++i) {
      auto& s=segments[i];
      s.cell[0]=s.cell[1]=3;
      s.cell[2]=(i+pass)%2 ? -3 : 1;
      const double charge=((i%5==0) != (pass==1)) ? -1. : 1.;
      FieldVector<Double> begin,end;
      for (unsigned d=0;d<3;++d) {
        s.start[d]=s.cell[d]+0.25;
        s.delta[d]=(pass && (i+d)%3==0) ? 0. : (d==1 ? -0.125 : 0.125);
        s.scale[d]=charge*s.delta[d];
        begin[d]=s.start[d]; end[d]=begin[d]+s.delta[d];
      }
      s.last=1.;
      longitudinal_shape::weights(geometry,origin,begin,end,
        [&](unsigned d,long long x,long long y,long long z,double weight) {
          if (s.scale[d]!=0.) expected[d][z<0](x,y,z<0 ? z+depth : z)+=s.scale[d]*weight;
        },longitudinal_shape::Shape::LinearBinomial3,true);
    }
    const auto launches=gpu::launchCount();
    const auto bytes=gpu::resourceUsage().downloadBytes;
    gpu::depositBinomialXZ(segments.data(),segments.size(),current,extent,extent,depth,true,false);
    require(gpu::launchCount()>launches && gpu::resourceUsage().downloadBytes-bytes==136*sizeof(double),
            "Lower-halo fixture must cover 136 native faces on device");
    require(expected[0][1](3,3,0)!=0. && expected[0][0](3,3,1)!=0.,
            "Lower-halo fixture must write the deepest halo and the physical domain");
    for (int d=0;d<3;++d) for (int region=0;region<2;++region) {
      const auto& ref=expected[d][region];
      require(std::memcmp(actual[d][region].data(),ref.data(),ref.size()*sizeof(double))==0,
              "Reused compact current scratch changed a lower halo or interior face");
    }
  }
  std::cout<<"Ordered compact deposit matches CPU through two lower-halo passes\n";
}

void checkLargePotentials(bool tightBudget=false)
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
  const auto launches=gpu::launchCount()-before;
  require(launches>0, "No large-source Coulomb kernel launch");

  if (tightBudget) {
    constexpr std::size_t limit=4*1024*1024;
    require(launches>10,"Limited reference terms did not split the sparse target table");
    context.reset();
    // Hold all remaining device bytes except the mandatory source, target
    // and output arrays. The direct kernel then needs no terms workspace.
    const auto mandatory=4*sizeof(double)*sourceCount+(sizeof(gpu::ReferencePoint)+sizeof(double))*targetCount;
    const auto fillerCount=(limit-mandatory)/(4*sizeof(double));
    require(fillerCount<=sourceCount,"Unexpected reference test geometry");
    const auto hold=gpu::ReferencePotentials::create(x.data(),y.data(),z.data(),q.data(),fillerCount);
    context=gpu::ReferencePotentials::create(x.data(),y.data(),z.data(),q.data(),sourceCount);
    std::vector<double> direct(targetCount);
    const auto directStart=gpu::launchCount();
    context->evaluate(targets.data(),targetCount,direct.data());
    require(gpu::launchCount()==directStart+1,"Tiny remaining reference budget did not select the direct kernel");
    require(std::memcmp(result.data(),direct.data(),targetCount*sizeof(double))==0,
            "Budget changed ordered signed Coulomb sums");
    const auto peak=gpu::resourceUsage().peakAllocated;
    require(peak<=limit,"Reference exceeded four MiB budget");
    std::cout<<"Bounded Coulomb tiles launched "<<launches<<" kernels, direct fallback 1, peak array bytes="<<peak<<'\n';
  }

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
  FiniteRadiationScreen onCard(spec);
  const auto before=gpu::resourceUsage();
  onCard.accumulate(path);
  const auto first=gpu::resourceUsage();
  onCard.accumulate(path);
  const auto second=gpu::resourceUsage();
  const auto fieldBytes=spec.nx*spec.ny*spec.nt*6*sizeof(double);
  require(first.uploadBytes-before.uploadBytes==second.uploadBytes-first.uploadBytes+fieldBytes,
          "Resident screen re-uploaded its full field during the second batch");
  const auto& out=onCard.timeField();
  const auto read=gpu::resourceUsage();
  require(read.downloadBytes-second.downloadBytes==fieldBytes,"Screen read did not fetch the latest field");
  require(out==reference.timeField(),"Signed radiation field or arrival clock changed");
  require(std::any_of(out.begin(),out.end(),[](double x){return x!=0.;}),"Empty radiation screen check");
  // The old API returns a live vector reference. Continue on both
  // backends and make sure even a previously returned view is current.
  selectGpu(false);
  reference.accumulate(path);
  onCard.accumulate(path);
  require(out==reference.timeField(),"Resident screen failed GPU-to-CPU transition");
  reference.accumulate(path);
  selectGpu(true);
  onCard.accumulate(path);
  require(out==reference.timeField(),"Previously exposed screen view became stale");
  // Copy before the first host read, interleave two independent device
  // owners, move-assign to an object with existing views, then finalize.
  FiniteRadiationScreen independent(spec);
  independent.accumulate(path);
  FiniteRadiationScreen copied=independent;
  copied.accumulate(path);
  FiniteRadiationScreen assigned(spec);
  const auto& assignedView=assigned.timeField();
  assigned=std::move(copied);
  selectGpu(false);
  FiniteRadiationScreen one(spec); one.accumulate(path);
  require(independent.releaseTimeField()==one.timeField(),"Independent screen lost or mixed batches");
  one.accumulate(path);
  require(assignedView==one.timeField() && assigned.releaseTimeField()==one.timeField(),
          "Screen copy, move or finalize changed the accumulated field");
  selectGpu(true);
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

void checkScreenBudget()
{
  const auto initial=gpu::resourceUsage().allocated;
  for (bool largePixel : {false,true}) {
    RadiationScreenSpec spec;
    spec.nx=largePixel ? 1 : 8; spec.ny=largePixel ? 1 : 8;
    spec.dx=spec.dy=2.e-7; spec.z=1.e-4;
    spec.nt=largePixel ? 131072 : 4096; spec.timeStep=1.e-15;
    spec.timeStart=spec.z/299792458.;
    RadiationSegment s{};
    s.x0=s.x1={{0.,0.,0.}};
    s.t0=2.e-15; s.t1=6.e-15; s.u0={{0.,0.,1200.}}; s.u1={{0.001,0.,1200.}};
    s.charge=1.e-19;
    const std::vector<RadiationSegment> path(5,s);
    selectGpu(false);
    FiniteRadiationScreen reference(spec);
    reference.accumulate(path); reference.accumulate(path);
    selectGpu(true);
    const auto launches=gpu::launchCount();
    FiniteRadiationScreen limited(spec);
    limited.accumulate(path); limited.accumulate(path);
    require((gpu::launchCount()>launches)==!largePixel,"Incorrect tiled or CPU budget fallback");
    require(limited.releaseTimeField()==reference.timeField(),"Budget fallback changed screen values");
    require(gpu::resourceUsage().allocated==initial,"Finalized screen retained device memory");
  }
  const auto peak=gpu::resourceUsage().peakAllocated;
  require(peak<=4*1024*1024,"Screen exceeded the process budget");
  std::cout<<"Tiled GPU and single-pixel CPU fallback exact; peak array bytes="<<peak<<'\n';
}

} // namespace

int main(int argc,char** argv)
{
  try {
    std::cout << std::scientific << std::setprecision(6);
    selectGpu(true);
    require(aprl::gpu::enabled(), "Device execution was not enabled");
    std::cout << aprl::gpu::configureForRank(0) << '\n';
    if (argc==2 && std::string(argv[1])=="--deposit-budget") {
      checkDeposit(true);
      const auto peak=gpu::resourceUsage().peakAllocated;
      require(peak<=4*1024*1024,"Deposit exceeded four MiB budget");
      std::cout<<"Ordered adaptive deposit peak array bytes="<<peak<<'\n';
      return 0;
    }
    if (argc==2 && std::string(argv[1])=="--screen-budget") { checkScreenBudget(); return 0; }
    if (argc==2 && std::string(argv[1])=="--reference-budget") { checkLargePotentials(true); return 0; }
    for (unsigned mask = 0; mask < 4; ++mask) checkFields(mask);
    checkPairedCowan();
    checkPairedElectricCPML();
    checkResidentMagnetic();
    checkResidentElectric(8);
    checkResidentElectric(15);
    checkGather();
    checkOrderedDepositGaps();
    checkOrderedLowerHaloReuse();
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
