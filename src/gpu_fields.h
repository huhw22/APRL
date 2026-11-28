#ifndef APRL_GPU_FIELDS_H
#define APRL_GPU_FIELDS_H

#include <cstddef>
#include <cstdint>
#include <memory>

namespace aprl
{
  class EBFieldGrid;
  struct EBElectricHaloView;

  namespace gpu
  {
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
                                  const MagneticCPMLTerm (&)[6],MagneticCPMLMemory*);
    };

    // A single-rank conservative field step has J=0 until its first trial.
    // Return a token for the already evaluated vacuum curl. CPU callers can
    // still sample the corrected B and the original E before installing it.
    std::uint64_t prepareCowanVacuumCurl(EBFieldGrid& fields, const EBElectricHaloView& halo,
                                        const MagneticCPMLTerm (&terms)[6],MagneticCPMLMemory* histories);
    bool installCowanVacuumCurl(EBFieldGrid& fields, std::uint64_t token);

    void advanceMagneticCowan(EBFieldGrid& fields, const EBElectricHaloView& halo);
    void advanceAmpere(EBFieldGrid& fields, double curlX, double curlY,
                       double curlZ, double currentScale);
  }
}

#endif
