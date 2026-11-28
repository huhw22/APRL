#ifndef APRL_GPU_SCREEN_H
#define APRL_GPU_SCREEN_H
#include "finite_radiation_screen.h"
#include "radiation_ray.h"
#include <memory>

namespace aprl { namespace gpu {
class ScreenAccumulator {
public:
  ScreenAccumulator();
  ~ScreenAccumulator();
  // False means even the smallest pixel batch exceeds the available budget.
  // In this case no contributions from the call have been applied.
  bool accumulate(const RadiationScreenSpec& spec,const std::vector<radiation::Source>& sources,
                  const std::vector<radiation::Clock>& clocks,std::vector<double>& field);
  void download(std::vector<double>& field);
private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};
} }
#endif
