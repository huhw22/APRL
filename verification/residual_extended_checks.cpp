#include "../src/residual_extended.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

namespace {
using namespace aprl::residual_extended;

long double native(Number value) {
  const long double magnitude=std::ldexp(static_cast<long double>(value.magnitude),value.exponent-63);
  return value.negative ? -magnitude : magnitude;
}

void require(bool condition,const char* operation) {
  if (!condition) { std::cerr<<operation<<'\n'; std::exit(1); }
}
}

int main() {
  using namespace aprl::residual_extended;
  if (std::numeric_limits<long double>::digits!=64) return 77;
  // Half-ULP ties, sticky bits, carries and cancellation at a power of two.
  const Word edges[]={top,top+1,top+2,top+3,~Word(0)-1,~Word(0)};
  for (auto a:edges) for (auto b:edges) for (int shift=0;shift<=68;++shift)
    for (unsigned sign=0;sign<4;++sign) {
      Number x={a,0,bool(sign&1)},y={b,-shift,bool(sign&2)};
      require(native(add(x,y))==native(x)+native(y),"extended add tie/cancellation");
      require(native(multiply(x,y))==native(x)*native(y),"extended multiply tie/carry");
    }
  // Casting a work sum to binary64 must round directly, including underflow.
  for (int e=-1090;e<=1030;++e) for (Word fraction:{Word(0),Word(1023),Word(1024),
      Word(1025),Word(3072),top-1}) {
    Number x={top|fraction,e,false};
    require(positiveDouble(x)==static_cast<double>(native(x)),"work conversion to binary64");
  }
  std::mt19937_64 rng(5987101);
  const auto sample=[&]() {
    const double f=std::generate_canonical<double,53>(rng)-.5;
    return std::ldexp(f,static_cast<int>(rng()%2001)-1000);
  };
  for (unsigned n=0;n<30000;++n) {
    const double q=sample();
    double e[3],x[3],y[3];
    for (unsigned d=0;d<3;++d) {
      e[d]=sample(); x[d]=sample();
      y[d]=n%2 ? std::nextafter(x[d],std::numeric_limits<double>::infinity()) : sample();
    }
    if (n%5==0) { e[1]=-e[0]; x[1]=x[0]; y[1]=y[0]; }
    long double expected=0.;
    for (unsigned d=0;d<3;++d) expected+=(static_cast<long double>(q)*e[d])*
                                            (static_cast<long double>(y[d])-x[d]);
    const Number value=chargeWork(q,e,x,y);
    require(native(value)==expected,"per-particle signed work");
    const double total=std::abs(sample());
    require(accumulateAbsolute(total,value)==static_cast<double>(total+std::abs(expected)),
            "ordered work update");
  }
  // Exercise the parallel parity map for both possible starting parities.
  // Deliberately include exact half ulps, their adjacent binary80 values,
  // and blocks that cross the next power of two and need ordered fallback.
  std::size_t accepted=0,crossed=0;
  for (unsigned n=0;n<20000;++n) {
    const int exponent=static_cast<int>(rng()%1900)-950;
    const double limit=std::ldexp(1.,exponent+1);
    double total=n%3 ? std::ldexp(1.25,exponent) : std::nextafter(limit,0.);
    if (n%2) total=std::nextafter(total,0.);
    const double start=total;
    Increments map={};
    for (unsigned j=0;j<64;++j) {
      Number value=fromDouble(std::ldexp((rng()%63)+.5,exponent-52));
      if (j%3==1) ++value.magnitude;
      if (j%3==2 && value.magnitude>top) --value.magnitude;
      total=static_cast<double>(static_cast<long double>(total)+native(value));
      map=compose(map,atExponent(value,exponent));
    }
    double compact=start;
    const bool used=applyInBinade(compact,exponent,map);
    require(used==(total<limit),"ordered partial sum crossing");
    if (used) { ++accepted; require(compact==total,"parallel versus ordered binary80 sum"); }
    else ++crossed;
  }
  require(accepted && crossed,"missing stable and crossing blocks");
  std::cout<<"Extended residual operations agree with the host long-double work expression.\n";
}
