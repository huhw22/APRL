#include "gpu_runtime.h"
#include "gpu_gather.h"
#include "binomial_xz_segment.h"
#include "eb_field.h"

#include <algorithm>
#include <vector>

namespace aprl { namespace gpu {
namespace {

struct GatherGrid {
  int nx, ny; // full native geometry for the deposition-adjoint stencil
  int first[3];
  std::size_t width, height, volume;
  const double* fields;

  APRL_SHAPE_HOST_DEVICE std::size_t index(int axis, int i, int j, int k) const {
    return axis*volume +
        ((static_cast<std::size_t>(k-first[2])*height+(j-first[1]))*width+(i-first[0]));
  }
};

struct ElectricSample {
  const GatherGrid& grid;
  double* field;
  APRL_SHAPE_HOST_DEVICE void operator()(unsigned axis, int i, int j, int k, double weight) const {
    field[axis] += .5*weight*grid.fields[grid.index(axis,i,j,k)];
  }
};

__global__ void gatherParticles(GatherGrid grid, const GatherChord* chords,
                                GatherFields* output, std::size_t count) {
  for (std::size_t n=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       n<count; n+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const GatherChord& q=chords[n];
    double cuts[5]={0.,1.};
    int used=2;
    for (int d=0;d<3;++d) {
      const double start=q.start[d], finish=start+q.delta[d];
      const int plane=static_cast<int>(floor(fmin(start,finish)))+1;
      if (plane < fmax(start,finish)) {
        const double cut=(plane-start)/q.delta[d];
        int p=used++;
        while (p>0 && cut<cuts[p-1]) { cuts[p]=cuts[p-1]; --p; }
        cuts[p]=cut;
      }
    }
    GatherFields value={};
    ElectricSample sample={grid,value.electric};
    for (int p=1;p<used;++p)
      if (cuts[p]>cuts[p-1])
        longitudinal_shape::binomialXZSegment(grid,q.start,q.delta,cuts[p-1],cuts[p],sample);

    for (int a=0;a<3;++a) {
      int cell[3];
      double fraction[3];
      for (int d=0;d<3;++d) {
        const double pos=q.middle[d]-(d==a ? 0. : .5);
        cell[d]=static_cast<int>(floor(pos));
        fraction[d]=pos-cell[d];
      }
      double wx[4],wz[4];
      transverse_source_shape::nodeWeights(fraction[0],wx);
      transverse_source_shape::nodeWeights(fraction[2],wz);
      const double wy[2]={1.-fraction[1],fraction[1]};
      for (int k=0;k<4;++k) for (int j=0;j<2;++j) {
        double row=0.;
        for (int i=0;i<4;++i)
          row+=wx[i]*grid.fields[grid.index(3+a,cell[0]-1+i,cell[1]+j,cell[2]-1+k)];
        value.magnetic[a]+=wz[k]*wy[j]*row;
      }
    }
    output[n]=value;
  }
}

struct Workspace {
  Buffer<GatherChord> chords;
  Buffer<GatherFields> results;
  Buffer<double> deviceFields;
  std::vector<double> hostFields;
};
}

bool gatherBinomialXZ(const EBFieldGrid& fields, const YeeComponent* oldElectric,
                      const GatherBox& box,const GatherChord* chords,
                      GatherFields* result,std::size_t count) {
  if (!count) return false;
  GatherGrid grid={};
  grid.nx=static_cast<int>(fields.geometry().nx);
  grid.ny=static_cast<int>(fields.geometry().ny);
  std::copy(box.first,box.first+3,grid.first);
  grid.width=box.last[0]-box.first[0]+1;
  grid.height=box.last[1]-box.first[1]+1;
  // The box is a subset of each allocated Yee component. Avoid packing a
  // large empty volume for widely separated particles. Compare by division
  // to keep the memory guard valid even for very large particle counts.
  grid.volume=grid.width*grid.height*(box.last[2]-box.first[2]+1);
  if (grid.volume/count>64 || grid.volume>std::numeric_limits<std::size_t>::max()/6)
    return false;

  static thread_local Workspace storage;
  const YeeComponent* native[6]={&fields.ex(),&fields.ey(),&fields.ez(),
                                 &fields.bx(),&fields.by(),&fields.bz()};
  storage.hostFields.resize(6*grid.volume);
  for (int a=0;a<6;++a) {
    const auto& f=*native[a];
    for (int k=box.first[2];k<=box.last[2];++k)
      for (int j=box.first[1];j<=box.last[1];++j) {
        const auto offset=(static_cast<std::size_t>(k)*f.ny()+j)*f.nx()+box.first[0];
        double* row=storage.hostFields.data()+grid.index(a,box.first[0],j,k);
        if (a<3) {
          const double* e=f.data()+offset;
          const double* old=oldElectric[a].data()+offset;
          for (std::size_t i=0;i<grid.width;++i) row[i]=e[i]+old[i];
        } else {
          std::copy_n(f.data()+offset,grid.width,row);
        }
      }
  }
  storage.deviceFields.upload(storage.hostFields.data(),storage.hostFields.size());
  grid.fields=storage.deviceFields.data();
  storage.chords.upload(chords,count);
  storage.results.resize(count);
  const unsigned int threads=128;
  const unsigned int blocks=static_cast<unsigned>(std::min<std::size_t>(65535,1+(count-1)/threads));
  gatherParticles<<<blocks,threads>>>(grid,storage.chords.data(),storage.results.data(),count);
  checkLaunch("binomial particle residual gather");
  storage.results.download(result,count);
  return true;
}
}}
