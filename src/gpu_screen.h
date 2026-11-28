#ifndef APRL_GPU_SCREEN_H
#define APRL_GPU_SCREEN_H
#include "finite_radiation_screen.h"
#include "radiation_ray.h"

namespace aprl { namespace gpu {
void accumulateScreen(const RadiationScreenSpec& spec, const std::vector<radiation::Source>& sources,
                      const std::vector<radiation::Clock>& clocks, std::vector<double>& field);
} }
#endif
