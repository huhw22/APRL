#ifndef APRL_GPU_FIELDS_H
#define APRL_GPU_FIELDS_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aprl
{
  class EBFieldGrid;
  struct EBElectricHaloView;

  namespace gpu
  {
    // Half-open native Yee indices required by host particle samplers during
    // a single field step. Empty dimensions request no magnetic samples.
    struct MagneticHostBox { std::size_t first[3], end[3]; };
    void materializeCowanMagnetic(EBFieldGrid&);
    void abandonCowanMagnetic(EBFieldGrid&) noexcept;
    bool residentCowanMagnetic(const EBFieldGrid&,const double* (&values)[3]);
    // Save the incoming B half layer over the particle force support.
    // Refresh that same host support for held release and boundary fallback.
    bool saveCowanLeapfrogMagnetic(EBFieldGrid&,const MagneticHostBox&);
    bool residentCowanLeapfrogMagnetic(const EBFieldGrid&,const double* (&previous)[3],
                                      MagneticHostBox (&boxes)[3]);
    bool residentCowanElectric(const EBFieldGrid&,double* (&candidate)[3],const double* (&old)[3]);
    bool cowanElectricHostBox(const EBFieldGrid&,MagneticHostBox&);
    double* cowanElectricScratch(const EBFieldGrid&,std::size_t& capacity);
    void refreshCowanElectricPatch(EBFieldGrid&);
    bool shiftCowanElectric(EBFieldGrid&,unsigned component,const double* inlet,bool normalCompletion,
                            std::size_t cpmlX,std::size_t cpmlY);
    void installCowanNormalInlet(EBFieldGrid&);
    bool shiftCowanMagnetic(EBFieldGrid&,unsigned component,const double* inlet);

    struct CPMLPlane {
      std::size_t index;
      double inverseKappaMinusOne, decay, drive;
    };
    struct MagneticCPMLTerm {
      const CPMLPlane* planes;
      std::size_t planeCount;
      double* history;
      std::size_t historySize;
    };

    class MagneticCPMLMemory {
    public:
      MagneticCPMLMemory();
      ~MagneticCPMLMemory();
      bool resident() const;
      void download(unsigned term,double* host,std::size_t count) const;
      bool shiftWindow(unsigned term,std::size_t row,std::size_t layers);
    private:
      struct Storage;
      std::unique_ptr<Storage> storage_;
      friend std::uint64_t prepareCowanVacuumCurl(EBFieldGrid&,const EBElectricHaloView&,
                                  const MagneticCPMLTerm (&)[6],MagneticCPMLMemory*,const MagneticHostBox*,bool);
    };

    // The conservative replay previews a boundary before applying it to the
    // final current-corrected E. Both uses share B and the incoming histories.
    class ElectricCPMLResponse {
    public:
      ElectricCPMLResponse();
      ~ElectricCPMLResponse();
      bool prepare(EBFieldGrid&,std::uint64_t,const MagneticCPMLTerm (&terms)[6],
                   std::vector<double>& signedCorrections,const std::size_t* sideCells=nullptr);
      bool onDevice(const EBFieldGrid&) const;
      void applyBoundary(EBFieldGrid&,bool preview);
      void undoBoundary(EBFieldGrid&);
      void commit();
      void download(unsigned term,double* host,std::size_t count) const;
      void shiftWindow(unsigned term,std::size_t row,std::size_t layers);
    private:
      struct Storage;
      std::unique_ptr<Storage> storage_;
    };

    // A single-rank conservative field step has J=0 until its first trial.
    // With a host box, only those corrected B samples are valid on the CPU
    // until materializeCowanMagnetic. The caller owns that sampling contract
    // across each window shift. With no box the entire host B is current.
    std::uint64_t prepareCowanVacuumCurl(EBFieldGrid& fields, const EBElectricHaloView& halo,
                                        const MagneticCPMLTerm (&terms)[6],MagneticCPMLMemory* histories,
                                        const MagneticHostBox* hostBox=nullptr,bool keepElectric=false);
    void finishElectricPreparation(EBFieldGrid&,std::uint64_t token);
    bool installCowanVacuumCurl(EBFieldGrid& fields, std::uint64_t token);

    void advanceMagneticCowan(EBFieldGrid& fields, const EBElectricHaloView& halo);
    void advanceAmpere(EBFieldGrid& fields, double curlX, double curlY,
                       double curlZ, double currentScale);
  }
}

#endif
