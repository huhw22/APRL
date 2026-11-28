#ifndef APRL_GPU_FIELDS_H
#define APRL_GPU_FIELDS_H

namespace aprl
{
  class EBFieldGrid;
  struct EBElectricHaloView;

  namespace gpu
  {
    void advanceMagneticCowan(EBFieldGrid& fields, const EBElectricHaloView& halo);
    void advanceAmpere(EBFieldGrid& fields, double curlX, double curlY,
                       double curlZ, double currentScale);
  }
}

#endif
