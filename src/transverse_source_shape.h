#ifndef APRL_TRANSVERSE_SOURCE_SHAPE_H
#define APRL_TRANSVERSE_SOURCE_SHAPE_H

#include <array>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_SHAPE_HOST_DEVICE __host__ __device__
#else
#define APRL_SHAPE_HOST_DEVICE
#endif

namespace aprl { namespace transverse_source_shape {
// Linear node basis convolved with [1/4,1/2,1/4], indexed from floor(x)-1.
APRL_SHAPE_HOST_DEVICE inline void nodeWeights(double f, double w[4]) {
  w[0]=0.25*(1.-f);
  w[1]=0.5-0.25*f;
  w[2]=0.25+0.25*f;
  w[3]=0.25*f;
}
inline std::array<double,4> nodeWeights(double f) {
  std::array<double,4> weights;
  nodeWeights(f,weights.data());
  return weights;
}
} }
#endif
