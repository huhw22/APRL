#ifndef APRL_BINOMIAL_XZ_SEGMENT_H
#define APRL_BINOMIAL_XZ_SEGMENT_H

#include "transverse_source_shape.h"
#include <cmath>

namespace aprl { namespace longitudinal_shape {
// On a single crossed cell, each face-current weight is a product of two
// affine node weights and a constant edge weight. For a normalized segment
// the integral of two affine weights equals their midpoint product plus
// their endpoint changes multiplied and divided by twelve.
template<class Grid,class Visit>
APRL_SHAPE_HOST_DEVICE inline void binomialXZSegment(const Grid& grid,const double start[3],
    const double delta[3],double first,double last,Visit& visit) {
  const double width=last-first;
  const double mid=(first+last)*0.5;
  const double x=start[0]+mid*delta[0], y=start[1]+mid*delta[1], z=start[2]+mid*delta[2];
  long long i=static_cast<long long>(std::floor(x)), j=static_cast<long long>(std::floor(y));
  const long long k=static_cast<long long>(std::floor(z));
  if(i==static_cast<long long>(grid.nx))--i;
  if(j==static_cast<long long>(grid.ny))--j;
  double wx[4], wz[4];
  transverse_source_shape::nodeWeights(x-i,wx);
  transverse_source_shape::nodeWeights(z-k,wz);
  const double wy[2]={1.-(y-j),y-j};
  const double edge[3]={0.25,0.5,0.25};
  const double slope[4]={-0.25,-0.25,0.25,0.25};
  const double sy[2]={-1.,1.};
  const double curvature=width*width/12.;
  const double xy=curvature*delta[0]*delta[1];
  const double xz=curvature*delta[0]*delta[2];
  const double yz=curvature*delta[1]*delta[2];
  for(unsigned c=0;c<4;++c) {
    for(unsigned b=0;b<2;++b) {
      const double weight=width*(wy[b]*wz[c]+yz*sy[b]*slope[c]);
      for(unsigned a=0;a<3;++a)visit(0,i-1+a,j+b,k-1+c,weight*edge[a]);
    }
    for(unsigned a=0;a<4;++a)
      visit(1,i-1+a,j,k-1+c,width*(wx[a]*wz[c]+xz*slope[a]*slope[c]));
  }
  for(unsigned b=0;b<2;++b)
    for(unsigned a=0;a<4;++a) {
      const double weight=width*(wx[a]*wy[b]+xy*slope[a]*sy[b]);
      for(unsigned c=0;c<3;++c)visit(2,i-1+a,j+b,k-1+c,weight*edge[c]);
    }
}
}}

#endif
