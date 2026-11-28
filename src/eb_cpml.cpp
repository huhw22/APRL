#include "eb_cpml.h"
#include "compute_threads.h"
#ifdef APRL_HAS_GPU
#include "gpu_fields.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aprl
{
  namespace
  {
    struct CPMLPoint
    {
      Double inverseKappaMinusOne;
      Double decay;
      Double drive;
      bool active;

      CPMLPoint()
        : inverseKappaMinusOne(0.0), decay(0.0), drive(0.0),
          active(false)
      {}
    };

    struct CPMLProfile
    {
      unsigned int axis;
      std::vector<CPMLPoint> point;
      std::vector<std::size_t> activeIndices;

      CPMLProfile() : axis(0), point(), activeIndices() {}

      std::size_t memoryBytes() const
      {
        return point.capacity() * sizeof(CPMLPoint) +
          activeIndices.capacity() * sizeof(std::size_t);
      }
    };

    struct CPMLMemoryTerm
    {
      unsigned int axis;
      std::size_t dimensions[3];
      std::vector<std::size_t> baseByAxisIndex;
      std::vector<Double> history;

      CPMLMemoryTerm()
        : axis(0), baseByAxisIndex(), history()
      {
        dimensions[0] = dimensions[1] = dimensions[2] = 0;
      }

      CPMLMemoryTerm(unsigned int derivativeAxis,
                     const std::size_t shape[3],
                     const CPMLProfile& profile)
        : axis(derivativeAxis), baseByAxisIndex(), history()
      {
        for (unsigned int index = 0; index < 3; ++index)
          dimensions[index] = shape[index];
        if (profile.point.size() != dimensions[axis])
          throw std::invalid_argument(
            "CPML profile does not match its field component");
        const std::size_t missing = std::numeric_limits<std::size_t>::max();
        baseByAxisIndex.assign(dimensions[axis], missing);
        const std::size_t crossSection = axis == 0 ?
          dimensions[1] * dimensions[2] :
          (axis == 1 ? dimensions[0] * dimensions[2] :
                       dimensions[0] * dimensions[1]);
        history.assign(profile.activeIndices.size() * crossSection, 0.0);
        for (std::size_t ordinal = 0;
             ordinal < profile.activeIndices.size(); ++ordinal)
          baseByAxisIndex[profile.activeIndices[ordinal]] =
            ordinal * crossSection;
      }

      Double& value(std::size_t i, std::size_t j, std::size_t k)
      {
        const std::size_t axisIndex = axis == 0 ? i : (axis == 1 ? j : k);
        const std::size_t base = baseByAxisIndex[axisIndex];
        if (base == std::numeric_limits<std::size_t>::max())
          throw std::logic_error("Inactive CPML history was requested");
        const std::size_t crossIndex = axis == 0 ?
          k * dimensions[1] + j :
          (axis == 1 ? k * dimensions[0] + i :
                       j * dimensions[0] + i);
        return history[base + crossIndex];
      }

      std::size_t memoryBytes() const
      {
        return baseByAxisIndex.capacity() * sizeof(std::size_t) +
          history.capacity() * sizeof(Double);
      }
    };

    void componentShape(const EBGridGeometry& geometry, bool electric,
                        unsigned int component, std::size_t shape[3])
    {
      if (electric)
        {
          shape[0] = component == 0 ? geometry.nx : geometry.nx + 1;
          shape[1] = component == 1 ? geometry.ny : geometry.ny + 1;
          shape[2] = component == 2 ? geometry.nz : geometry.nz + 1;
        }
      else
        {
          shape[0] = component == 0 ? geometry.nx + 1 : geometry.nx;
          shape[1] = component == 1 ? geometry.ny + 1 : geometry.ny;
          shape[2] = component == 2 ? geometry.nz + 1 : geometry.nz;
        }
    }

    YeeComponent& electricComponent(EBFieldGrid& fields,
                                    unsigned int component)
    {
      if (component == 0) return fields.ex();
      if (component == 1) return fields.ey();
      return fields.ez();
    }

    YeeComponent& magneticComponent(EBFieldGrid& fields,
                                    unsigned int component)
    {
      if (component == 0) return fields.bx();
      if (component == 1) return fields.by();
      return fields.bz();
    }

    Double transformedCorrection(const CPMLPoint& coefficient,
                                 Double rawDifference,
                                 Double& history)
    {
      history = coefficient.decay * history +
                coefficient.drive * rawDifference;
      return coefficient.inverseKappaMinusOne * rawDifference + history;
    }

    template<typename Operation>
    void forActivePoints(const CPMLProfile& profile,
                         const std::size_t begin[3],
                         const std::size_t end[3],
                         Operation operation)
    {
      // Divide whole rows between workers.  In particular, assigning the
      // thin x layers to different workers would make them repeatedly write
      // adjacent cache lines of the same field row.
      if (profile.axis == 0)
        {
#ifdef APRL_HAS_OPENMP
#pragma omp parallel for collapse(2) if(computeThreadCount() > 1) num_threads(computeThreadCount()) schedule(static)
#endif
          for (std::size_t k = begin[2]; k < end[2]; ++k)
            for (std::size_t j = begin[1]; j < end[1]; ++j)
              for (std::size_t ordinal = 0;
                   ordinal < profile.activeIndices.size(); ++ordinal)
                {
                  const std::size_t i = profile.activeIndices[ordinal];
                  if (i >= begin[0] && i < end[0]) operation(i, j, k);
                }
        }
      else if (profile.axis == 1)
        {
#ifdef APRL_HAS_OPENMP
#pragma omp parallel for collapse(2) if(computeThreadCount() > 1) num_threads(computeThreadCount()) schedule(static)
#endif
          for (std::size_t k = begin[2]; k < end[2]; ++k)
            for (std::size_t ordinal = 0;
                 ordinal < profile.activeIndices.size(); ++ordinal)
              {
                const std::size_t j = profile.activeIndices[ordinal];
                if (j < begin[1] || j >= end[1]) continue;
                for (std::size_t i = begin[0]; i < end[0]; ++i)
                  operation(i, j, k);
              }
        }
      else
        {
#ifdef APRL_HAS_OPENMP
#pragma omp parallel for collapse(2) if(computeThreadCount() > 1) num_threads(computeThreadCount()) schedule(static)
#endif
          for (std::size_t ordinal = 0;
               ordinal < profile.activeIndices.size(); ++ordinal)
            for (std::size_t j = begin[1]; j < end[1]; ++j)
              {
                const std::size_t k = profile.activeIndices[ordinal];
                if (k < begin[2] || k >= end[2]) continue;
                for (std::size_t i = begin[0]; i < end[0]; ++i)
                  operation(i, j, k);
              }
        }
    }

    CPMLProfile makeProfile(unsigned int axis, bool electric,
                            const EBGridGeometry& geometry,
                            std::size_t globalNz,
                            std::size_t localZCellOffset,
                            const EBCPMLParameters& parameters)
    {
      CPMLProfile result;
      result.axis = axis;
      const std::size_t localCells = axis == 0 ? geometry.nx :
        (axis == 1 ? geometry.ny : geometry.nz);
      const std::size_t globalCells = axis == 2 ? globalNz : localCells;
      const std::size_t globalOffset = axis == 2 ? localZCellOffset : 0;
      const std::size_t count = localCells + (electric ? 1 : 0);
      result.point.resize(count);
      const std::size_t thicknessCells = parameters.cells[axis];
      if (thicknessCells == 0) return result;

      const Double thickness = static_cast<Double>(thicknessCells);
      const Double sigmaRateMaximum =
        parameters.maximumConductivityRate(axis, geometry);

      for (std::size_t localIndex = 0; localIndex < count; ++localIndex)
        {
          const Double position = static_cast<Double>(globalOffset +
            localIndex) + (electric ? 0.0 : 0.5);
          Double depth = 0.0;
          if (position < thickness)
            depth = (thickness - position) / thickness;
          const Double upperStart =
            static_cast<Double>(globalCells - thicknessCells);
          if (position > upperStart)
            depth = std::max(depth, (position - upperStart) / thickness);
          if (!(depth > 0.0)) continue;
          depth = std::min(1.0, depth);

          const Double graded = std::pow(depth, parameters.polynomialOrder);
          const Double sigmaRate = sigmaRateMaximum * graded;
          const Double kappa = 1.0 +
            (parameters.kappaMax - 1.0) * graded;
          const Double alphaRate = parameters.alphaFraction *
            sigmaRateMaximum * (1.0 - depth);
          CPMLPoint& coefficient = result.point[localIndex];
          coefficient.inverseKappaMinusOne = 1.0 / kappa - 1.0;
          coefficient.decay = std::exp(
            -(sigmaRate / kappa + alphaRate) * geometry.dt);
          const Double denominator = sigmaRate * kappa +
                                     alphaRate * kappa * kappa;
          coefficient.drive = denominator > 0.0 ?
            sigmaRate * (coefficient.decay - 1.0) / denominator : 0.0;
          coefficient.active = true;
          result.activeIndices.push_back(localIndex);
        }
      return result;
    }
  }

  EBCPMLParameters::EBCPMLParameters()
    : polynomialOrder(3.0), targetReflection(1.0e-8),
      kappaMax(8.0), alphaFraction(0.0)
  {
    cells[0] = cells[1] = cells[2] = 0;
  }

  bool EBCPMLParameters::enabled() const
  {
    return cells[0] > 0 || cells[1] > 0 || cells[2] > 0;
  }

  Double EBCPMLParameters::maximumConductivityRate(
      unsigned int axis, const EBGridGeometry& geometry) const
  {
    if (axis >= 3)
      throw std::out_of_range("CPML conductivity axis must be x, y, or z");
    if (cells[axis] == 0) return 0.0;
    const Double spacing = axis == 0 ? geometry.dx :
      (axis == 1 ? geometry.dy : geometry.dz);
    if (!(spacing > 0.0) || !std::isfinite(spacing) ||
        !(polynomialOrder > 0.0) ||
        !(targetReflection > 0.0 && targetReflection < 1.0))
      throw std::invalid_argument(
        "Cannot evaluate an invalid CPML conductivity profile");
    const Double thickness = static_cast<Double>(cells[axis]) * spacing;
    /* sigma_max/epsilon0 from the polynomial CPML estimate
     * sigma_max=-(m+1)ln(R)/(2 eta0 d), using 1/(eta0 epsilon0)=c. */
    return -(polynomialOrder + 1.0) * SI::c *
      std::log(targetReflection) / (2.0 * thickness);
  }

  struct EBConvolutionalPML::Impl
  {
    EBGridGeometry geometry;
    std::size_t globalNz;
    std::size_t localZCellOffset;
    EBCPMLParameters parameters;
    bool lowerZPhysical;
    bool upperZPhysical;
    CPMLProfile magneticProfile[3];
#ifdef APRL_HAS_GPU
    std::vector<gpu::CPMLPlane> magneticPlanes[3];
    std::unique_ptr<gpu::MagneticCPMLMemory> deviceHistory;
    bool magneticReferenceEscaped=false;
    std::vector<gpu::CPMLPlane> electricPlanes[3];
    std::unique_ptr<gpu::ElectricCPMLResponse> electricDeviceHistory;
    std::vector<double> electricCorrections;
    bool electricReferenceEscaped=false, electricPrepared=false;
#endif
    CPMLProfile electricProfile[3];
    std::unique_ptr<CPMLMemoryTerm> magneticTerm[3][3];
    std::unique_ptr<CPMLMemoryTerm> electricTerm[3][3];
    PerfectElectricConductorBoundary termination;

    Impl(const EBGridGeometry& geometryValue,
         std::size_t globalNzValue,
         std::size_t localZCellOffsetValue,
         const EBCPMLParameters& parametersValue,
         bool lowerZPhysicalValue,
         bool upperZPhysicalValue)
      : geometry(geometryValue), globalNz(globalNzValue),
        localZCellOffset(localZCellOffsetValue), parameters(parametersValue),
        lowerZPhysical(lowerZPhysicalValue),
        upperZPhysical(upperZPhysicalValue),
        termination(lowerZPhysicalValue, upperZPhysicalValue)
    {
      if (!parameters.enabled())
        throw std::invalid_argument(
          "CPML requires at least one nonzero boundary thickness");
      if (!(parameters.polynomialOrder > 0.0) ||
          !(parameters.targetReflection > 0.0 &&
            parameters.targetReflection < 1.0) ||
          !(parameters.kappaMax >= 1.0) ||
          !(parameters.alphaFraction >= 0.0) ||
          !std::isfinite(parameters.polynomialOrder) ||
          !std::isfinite(parameters.targetReflection) ||
          !std::isfinite(parameters.kappaMax) ||
          !std::isfinite(parameters.alphaFraction))
        throw std::invalid_argument("Invalid CPML grading parameters");
      const std::size_t globalCells[3] = {
        geometry.nx, geometry.ny, globalNz
      };
      for (unsigned int axis = 0; axis < 3; ++axis)
        if (parameters.cells[axis] > 0)
          {
            if (parameters.cells[axis] < 2)
              throw std::invalid_argument(
                "Each enabled CPML direction needs at least two cells");
            if (2 * parameters.cells[axis] >= globalCells[axis])
              throw std::invalid_argument(
                "Opposite CPML slabs must leave a non-PML interior");
          }
      const std::size_t zThickness = parameters.cells[2];
      if (zThickness > 0)
        {
          if (!lowerZPhysical && localZCellOffset < zThickness)
            throw std::invalid_argument(
              "The lower z CPML slab cannot span MPI ranks yet; reduce MPI ranks or CPML cells");
          if (!upperZPhysical && localZCellOffset + geometry.nz >
              globalNz - zThickness)
            throw std::invalid_argument(
              "The upper z CPML slab cannot span MPI ranks yet; reduce MPI ranks or CPML cells");
        }

      for (unsigned int axis = 0; axis < 3; ++axis)
        {
          magneticProfile[axis] = makeProfile(
            axis, false, geometry, globalNz, localZCellOffset, parameters);
#ifdef APRL_HAS_GPU
          for (auto index : magneticProfile[axis].activeIndices) {
            const auto& c=magneticProfile[axis].point[index];
            magneticPlanes[axis].push_back({index,c.inverseKappaMinusOne,c.decay,c.drive});
          }
#endif
          electricProfile[axis] = makeProfile(
            axis, true, geometry, globalNz, localZCellOffset, parameters);
#ifdef APRL_HAS_GPU
          for (auto index : electricProfile[axis].activeIndices) {
            const auto& c=electricProfile[axis].point[index];
            electricPlanes[axis].push_back({index,c.inverseKappaMinusOne,c.decay,c.drive});
          }
#endif
        }

      const unsigned int derivativePairs[6][2] = {
        {0, 1}, {0, 2}, {1, 2}, {1, 0}, {2, 0}, {2, 1}
      };
      for (unsigned int pair = 0; pair < 6; ++pair)
        {
          const unsigned int component = derivativePairs[pair][0];
          const unsigned int derivative = derivativePairs[pair][1];
          std::size_t shape[3];
          componentShape(geometry, false, component, shape);
          magneticTerm[component][derivative].reset(
            new CPMLMemoryTerm(
              derivative, shape, magneticProfile[derivative]));
          componentShape(geometry, true, component, shape);
          electricTerm[component][derivative].reset(
            new CPMLMemoryTerm(
              derivative, shape, electricProfile[derivative]));
        }
    }

    std::vector<Double>& historyAt(std::size_t index) {
      if (index>=12) throw std::out_of_range("CPML checkpoint history index is out of range");
      const unsigned comp=(index%6)/2;
      const unsigned axis=(comp+1+index%2)%3;
      return (index<6 ? magneticTerm[comp][axis] : electricTerm[comp][axis])->history;
    }
#ifdef APRL_HAS_GPU
    void materializeElectric() {
      if (!electricDeviceHistory) return;
      for (unsigned t=0;t<6;++t) {
        auto& host=historyAt(6+t);
        electricDeviceHistory->download(t,host.data(),host.size());
      }
      electricDeviceHistory.reset();
      electricPrepared=false;
    }
    void materializeMagnetic() {
      if (!deviceHistory) return;
      if (deviceHistory->resident()) for (unsigned i=0;i<6;++i) {
        auto& host=historyAt(i);
        deviceHistory->download(i,host.data(),host.size());
      }
      deviceHistory.reset();
    }
#endif
    std::size_t memoryBytes() const
    {
      std::size_t result = 0;
#ifdef APRL_HAS_GPU
      result+=electricCorrections.capacity()*sizeof(double);
#endif
      for (unsigned int axis = 0; axis < 3; ++axis)
        {
#ifdef APRL_HAS_GPU
          result += (magneticPlanes[axis].capacity()+electricPlanes[axis].capacity())*sizeof(gpu::CPMLPlane);
#endif
          result += magneticProfile[axis].memoryBytes();
          result += electricProfile[axis].memoryBytes();
          for (unsigned int derivative = 0; derivative < 3; ++derivative)
            {
              if (magneticTerm[axis][derivative])
                result += magneticTerm[axis][derivative]->memoryBytes();
              if (electricTerm[axis][derivative])
                result += electricTerm[axis][derivative]->memoryBytes();
            }
        }
      return result;
    }
  };

  EBConvolutionalPML::EBConvolutionalPML(
      const EBGridGeometry& localGeometry,
      std::size_t globalNz,
      std::size_t localZCellOffset,
      const EBCPMLParameters& parameters,
      bool lowerZPhysical,
      bool upperZPhysical)
    : impl_(new Impl(localGeometry, globalNz, localZCellOffset,
                     parameters, lowerZPhysical, upperZPhysical))
  {}

  EBConvolutionalPML::~EBConvolutionalPML() {}

#ifdef APRL_HAS_GPU
  std::uint64_t EBConvolutionalPML::prepareGpuVacuumCurl(
      EBFieldGrid& fields, const EBElectricHaloView& halo,const gpu::MagneticHostBox* hostBox,bool keepElectric) {
    gpu::MagneticCPMLTerm terms[6];
    for (unsigned component=0;component<3;++component) {
      for (unsigned side=0;side<2;++side) {
        const unsigned axis=(component+1+side)%3;
        const auto& planes=impl_->magneticPlanes[axis];
        auto& history=impl_->magneticTerm[component][axis]->history;
        terms[2*component+side]={planes.data(),planes.size(),history.data(),history.size()};
      }
    }
    if (!impl_->magneticReferenceEscaped && !impl_->deviceHistory)
      impl_->deviceHistory.reset(new gpu::MagneticCPMLMemory);
    keepElectric=keepElectric && !impl_->electricReferenceEscaped && !impl_->parameters.cells[2] &&
                 !impl_->lowerZPhysical && !impl_->upperZPhysical;
    return gpu::prepareCowanVacuumCurl(fields,halo,terms,impl_->deviceHistory.get(),hostBox,keepElectric);
  }
  void EBConvolutionalPML::prepareGpuElectricResponse(EBFieldGrid& fields,std::uint64_t token) {
    if (!token || impl_->electricReferenceEscaped || impl_->parameters.cells[2] ||
        impl_->lowerZPhysical || impl_->upperZPhysical) return;
    gpu::MagneticCPMLTerm terms[6];
    for (unsigned t=0;t<6;++t) {
      const unsigned axis=(t/2+1+t%2)%3;
      const auto& planes=impl_->electricPlanes[axis];
      auto& history=impl_->historyAt(6+t);
      terms[t]={planes.data(),planes.size(),history.data(),history.size()};
    }
    if (!impl_->electricDeviceHistory) {
      std::unique_ptr<gpu::ElectricCPMLResponse> pending(new gpu::ElectricCPMLResponse);
      if (!pending->prepare(fields,token,terms,impl_->electricCorrections,impl_->parameters.cells)) return;
      impl_->electricDeviceHistory=std::move(pending);
    } else if (!impl_->electricDeviceHistory->prepare(fields,token,terms,impl_->electricCorrections,impl_->parameters.cells)) {
      return;
    }
    impl_->electricPrepared=true;
  }
  bool EBConvolutionalPML::hasGpuElectricResponse() const { return impl_->electricPrepared; }
  bool EBConvolutionalPML::hasResidentElectricBoundary(const EBFieldGrid& f) const {
    return impl_->electricPrepared && impl_->electricDeviceHistory->onDevice(f);
  }
  void EBConvolutionalPML::applyResidentElectricBoundary(EBFieldGrid& f,bool preview) {
    impl_->electricDeviceHistory->applyBoundary(f,preview);
    if (!preview) {
      impl_->electricDeviceHistory->commit();
      impl_->electricPrepared=false;
    }
  }
  void EBConvolutionalPML::undoResidentElectricBoundary(EBFieldGrid& f) {
    impl_->electricDeviceHistory->undoBoundary(f);
  }
  void EBConvolutionalPML::applyGpuElectricResponse(EBFieldGrid& fields,bool commit) {
    if (hasResidentElectricBoundary(fields))
      throw std::logic_error("Resident electric boundary requires a device preview or commit");
    std::size_t offset=0;
    for (unsigned t=0;t<6;++t) {
      const unsigned comp=t/2, axis=(comp+1+t%2)%3;
      auto& term=*impl_->electricTerm[comp][axis];
      if (term.history.empty()) continue;
      const auto& profile=impl_->electricProfile[axis];
      auto& target=electricComponent(fields,comp);
      const auto nx=target.nx(),ny=target.ny();
      const std::size_t begin[3]={comp!=0,comp!=1,0};
      const std::size_t end[3]={nx-begin[0],ny-begin[1],target.nz()};
      const auto* corrections=impl_->electricCorrections.data()+offset;
      auto* values=target.data();
      forActivePoints(profile,begin,end,[&](std::size_t i,std::size_t j,std::size_t k) {
        const auto base=term.baseByAxisIndex[axis==0 ? i : j];
        const auto cross=axis==0 ? k*ny+j : k*nx+i;
        values[(k*ny+j)*nx+i]+=corrections[base+cross];
      });
      offset+=term.history.size();
    }
    impl_->termination.afterElectricUpdate(fields);
    if (commit) {
      impl_->electricDeviceHistory->commit();
      impl_->electricPrepared=false;
    }
  }
  bool EBConvolutionalPML::shiftGpuHistory(std::size_t index,std::size_t row,std::size_t layers) {
    if (index>=6 && index<12 && impl_->electricDeviceHistory) {
      impl_->electricDeviceHistory->shiftWindow(static_cast<unsigned>(index-6),row,layers);
      return true;
    }
    return index<6 && impl_->deviceHistory && impl_->deviceHistory->shiftWindow(
      static_cast<unsigned>(index),row,layers);
  }
#endif

  void EBConvolutionalPML::afterMagneticUpdate(
      EBFieldGrid& fields, const EBElectricHaloView& halo)
  {
#ifdef APRL_HAS_GPU
    gpu::materializeCowanMagnetic(fields);
    gpu::abandonCowanMagnetic(fields);
    impl_->materializeMagnetic();
#endif
    const EBGridGeometry& geometry = fields.geometry();
    const Double scale[3] = {
      geometry.dt / geometry.dx,
      geometry.dt / geometry.dy,
      geometry.dt / geometry.dz
    };

    const auto correctTerm = [&](unsigned int targetComponent,
                                 unsigned int sourceComponent,
                                 unsigned int derivativeAxis,
                                 Double sign)
    {
      CPMLProfile& profile = impl_->magneticProfile[derivativeAxis];
      if (profile.activeIndices.empty()) return;
      CPMLMemoryTerm& term =
        *impl_->magneticTerm[targetComponent][derivativeAxis];
      YeeComponent& target = magneticComponent(fields, targetComponent);
      const YeeComponent& source = electricComponent(fields, sourceComponent);
      const std::size_t begin[3] = {0, 0, 0};
      const std::size_t end[3] = {target.nx(), target.ny(), target.nz()};
      forActivePoints(profile, begin, end,
        [&](std::size_t i, std::size_t j, std::size_t k)
        {
          std::ptrdiff_t plus[3] = {
            static_cast<std::ptrdiff_t>(i),
            static_cast<std::ptrdiff_t>(j),
            static_cast<std::ptrdiff_t>(k)
          };
          ++plus[derivativeAxis];
          Double difference = 0.0;
          if (geometry.solver == EBMaxwellSolver::CowanZ)
            difference = fields.smoothedElectric(
              source, sourceComponent, derivativeAxis,
              plus[0], plus[1], plus[2], halo) -
              fields.smoothedElectric(
              source, sourceComponent, derivativeAxis,
              static_cast<std::ptrdiff_t>(i),
              static_cast<std::ptrdiff_t>(j),
              static_cast<std::ptrdiff_t>(k), halo);
          else
            difference = derivativeAxis == 0 ?
              source(i + 1, j, k) - source(i, j, k) :
              (derivativeAxis == 1 ?
                source(i, j + 1, k) - source(i, j, k) :
                source(i, j, k + 1) - source(i, j, k));
          Double& history = term.value(i, j, k);
          const Double correction = transformedCorrection(
            profile.point[derivativeAxis == 0 ? i :
              (derivativeAxis == 1 ? j : k)], difference, history);
          target(i, j, k) += sign * scale[derivativeAxis] * correction;
        });
    };

    correctTerm(0, 2, 1, -1.0);
    correctTerm(0, 1, 2,  1.0);
    correctTerm(1, 0, 2, -1.0);
    correctTerm(1, 2, 0,  1.0);
    correctTerm(2, 1, 0, -1.0);
    correctTerm(2, 0, 1,  1.0);
  }

  void EBConvolutionalPML::afterElectricUpdate(EBFieldGrid& fields)
  {
#ifdef APRL_HAS_GPU
    gpu::materializeCowanMagnetic(fields);
    impl_->materializeElectric();
#endif
    const EBGridGeometry& geometry = fields.geometry();
    const Double curlScale = geometry.dt /
      (SI::mu0 * SI::epsilon0);
    const Double scale[3] = {
      curlScale / geometry.dx,
      curlScale / geometry.dy,
      curlScale / geometry.dz
    };

    const auto correctTerm = [&](unsigned int targetComponent,
                                 unsigned int sourceComponent,
                                 unsigned int derivativeAxis,
                                 Double sign)
    {
      CPMLProfile& profile = impl_->electricProfile[derivativeAxis];
      if (profile.activeIndices.empty()) return;
      CPMLMemoryTerm& term =
        *impl_->electricTerm[targetComponent][derivativeAxis];
      YeeComponent& target = electricComponent(fields, targetComponent);
      const YeeComponent& source = magneticComponent(fields, sourceComponent);
      std::size_t begin[3] = {0, 0, 0};
      std::size_t end[3] = {target.nx(), target.ny(), target.nz()};
      if (targetComponent == 0)
        {
          begin[1] = 1;
          end[1] = geometry.ny;
          begin[2] = impl_->lowerZPhysical ? 1 : 0;
          end[2] = impl_->upperZPhysical ? geometry.nz : geometry.nz + 1;
        }
      else if (targetComponent == 1)
        {
          begin[0] = 1;
          end[0] = geometry.nx;
          begin[2] = impl_->lowerZPhysical ? 1 : 0;
          end[2] = impl_->upperZPhysical ? geometry.nz : geometry.nz + 1;
        }
      else
        {
          begin[0] = 1;
          end[0] = geometry.nx;
          begin[1] = 1;
          end[1] = geometry.ny;
        }
      forActivePoints(profile, begin, end,
        [&](std::size_t i, std::size_t j, std::size_t k)
        {
          const Double difference = derivativeAxis == 0 ?
            source(i, j, k) - source(i - 1, j, k) :
            (derivativeAxis == 1 ?
              source(i, j, k) - source(i, j - 1, k) :
              source(i, j, k) - source(i, j, k - 1));
          Double& history = term.value(i, j, k);
          const Double correction = transformedCorrection(
            profile.point[derivativeAxis == 0 ? i :
              (derivativeAxis == 1 ? j : k)], difference, history);
          target(i, j, k) += sign * scale[derivativeAxis] * correction;
        });
    };

    correctTerm(0, 2, 1,  1.0);
    correctTerm(0, 1, 2, -1.0);
    correctTerm(1, 0, 2,  1.0);
    correctTerm(1, 2, 0, -1.0);
    correctTerm(2, 1, 0,  1.0);
    correctTerm(2, 0, 1, -1.0);

    impl_->termination.afterElectricUpdate(fields);
  }

  std::size_t EBConvolutionalPML::memoryBytes() const
  {
    return impl_->memoryBytes();
  }

  std::size_t EBConvolutionalPML::checkpointHistoryCount() const
  {
    return 12;
  }

  std::size_t EBConvolutionalPML::checkpointHistorySize(std::size_t index) const {
    return impl_->historyAt(index).size();
  }

  std::vector<Double> EBConvolutionalPML::copyCheckpointHistory(std::size_t index) const {
    const auto& host=impl_->historyAt(index);
#ifdef APRL_HAS_GPU
    if (index>=6 && impl_->electricDeviceHistory) {
      std::vector<Double> values(host.size());
      impl_->electricDeviceHistory->download(static_cast<unsigned>(index-6),values.data(),values.size());
      return values;
    }
    if (index<6 && impl_->deviceHistory && impl_->deviceHistory->resident()) {
      std::vector<Double> values(host.size());
      impl_->deviceHistory->download(static_cast<unsigned>(index),values.data(),values.size());
      return values;
    }
#endif
    return host;
  }

  void EBConvolutionalPML::restoreCheckpointHistory(std::size_t index,const std::vector<Double>& values) {
    auto& host=impl_->historyAt(index);
    if (values.size()!=host.size()) throw std::invalid_argument("CPML checkpoint history size changed");
#ifdef APRL_HAS_GPU
    if (index<6) impl_->materializeMagnetic(); else impl_->materializeElectric();
#endif
    std::copy(values.begin(),values.end(),host.begin());
  }

  std::vector<Double>& EBConvolutionalPML::hostHistoryForRemap(std::size_t index) {
#ifdef APRL_HAS_GPU
    if (index<6) impl_->materializeMagnetic(); else impl_->materializeElectric();
#endif
    return impl_->historyAt(index);
  }

  std::vector<Double>& EBConvolutionalPML::checkpointHistory(std::size_t index) {
#ifdef APRL_HAS_GPU
    if (index<6) {
      impl_->materializeMagnetic();
      impl_->magneticReferenceEscaped=true;
    } else {
      impl_->materializeElectric();
      impl_->electricReferenceEscaped=true;
    }
#endif
    return impl_->historyAt(index);
  }

  const std::vector<Double>& EBConvolutionalPML::checkpointHistory(std::size_t index) const {
    // Either kind of returned reference may outlive the next update.
    return const_cast<EBConvolutionalPML*>(this)->checkpointHistory(index);
  }

  EBConvolutionalPML::NativeZHistoryLayout
  EBConvolutionalPML::nativeZHistoryLayout(std::size_t index) const
  {
    if (index >= checkpointHistoryCount())
      throw std::out_of_range("CPML native-z history index is out of range");
    if (impl_->parameters.cells[2] != 0)
      throw std::invalid_argument("Native-z history transport requires transverse-only CPML");
    const unsigned int pairs[6][2] = {
      {0, 1}, {0, 2}, {1, 2}, {1, 0}, {2, 0}, {2, 1}
    };
    const unsigned int component = pairs[index % 6][0];
    const unsigned int derivative = pairs[index % 6][1];
    const CPMLMemoryTerm& term = *(index < 6 ?
      impl_->magneticTerm[component][derivative] :
      impl_->electricTerm[component][derivative]);
    NativeZHistoryLayout result;
    result.layers = term.dimensions[2];
    result.nodeCentered = result.layers == impl_->geometry.nz + 1;
    if (result.layers != impl_->geometry.nz && !result.nodeCentered)
      throw std::logic_error("CPML native-z layer count does not match geometry");
    if (derivative == 2 && !term.history.empty())
      throw std::logic_error("Transverse-only CPML has longitudinal derivative history");
    if (term.history.size() % result.layers)
      throw std::logic_error("CPML native-z history has an invalid length");
    result.valuesPerPlane = term.history.size() / result.layers;
    return result;
  }

  std::vector<Double> EBConvolutionalPML::packNativeZHistory(
      std::size_t index) const
  {
    const NativeZHistoryLayout layout = nativeZHistoryLayout(index);
    const unsigned int derivative[6] = {1, 2, 2, 0, 0, 1};
#ifdef APRL_HAS_GPU
    if (index<6) impl_->materializeMagnetic(); else impl_->materializeElectric();
#endif
    const auto& history=impl_->historyAt(index);
    std::vector<Double> packed(history.size());
    if (packed.empty()) return packed;
    const unsigned int axis = derivative[index % 6];
    const unsigned int component[6] = {0, 0, 1, 1, 2, 2};
    std::size_t dimensions[3];
    componentShape(impl_->geometry, index >= 6, component[index % 6], dimensions);
    const std::size_t row = dimensions[axis == 0 ? 1 : 0];
    const std::size_t slots = layout.valuesPerPlane / row;
    if (slots * row != layout.valuesPerPlane)
      throw std::logic_error("CPML transverse history row length changed");
    for (std::size_t k = 0; k < layout.layers; ++k)
      for (std::size_t slot = 0; slot < slots; ++slot)
        std::copy_n(history.data() + (slot * layout.layers + k) * row,
                    row, packed.data() + k * layout.valuesPerPlane + slot * row);
    return packed;
  }

  void EBConvolutionalPML::restoreNativeZHistory(
      std::size_t index, const std::vector<Double>& packed)
  {
    const NativeZHistoryLayout layout = nativeZHistoryLayout(index);
#ifdef APRL_HAS_GPU
    if (index<6) impl_->materializeMagnetic(); else impl_->materializeElectric();
#endif
    auto& history=impl_->historyAt(index);
    if (packed.size() != history.size())
      throw std::invalid_argument("CPML native-z restore length changed");
    if (packed.empty()) return;
    const unsigned int derivative[6] = {1, 2, 2, 0, 0, 1};
    const unsigned int component[6] = {0, 0, 1, 1, 2, 2};
    const unsigned int axis = derivative[index % 6];
    std::size_t dimensions[3];
    componentShape(impl_->geometry, index >= 6, component[index % 6], dimensions);
    const std::size_t row = dimensions[axis == 0 ? 1 : 0];
    const std::size_t slots = layout.valuesPerPlane / row;
    if (slots * row != layout.valuesPerPlane)
      throw std::logic_error("CPML transverse history row length changed");
    for (std::size_t k = 0; k < layout.layers; ++k)
      for (std::size_t slot = 0; slot < slots; ++slot)
        std::copy_n(packed.data() + k * layout.valuesPerPlane + slot * row,
                    row, history.data() + (slot * layout.layers + k) * row);
  }
}
