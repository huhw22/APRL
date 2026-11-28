#ifndef APRL_RESIDUAL_EXTENDED_H
#define APRL_RESIDUAL_EXTENDED_H

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_RESIDUAL_HD __host__ __device__
#else
#define APRL_RESIDUAL_HD
#endif

namespace aprl { namespace residual_extended {

// The CPU work ledger rounds every operation to the 64-bit significand of
// binary80. Device long double has only 53 bits on CUDA and HIP. All inputs
// here are finite binary64, so the products and sums stay within the much
// wider exponent range of binary80, including products of double subnormals.
using Word=unsigned long long;
constexpr Word top=Word(1)<<63;
struct Number { Word magnitude; int exponent; bool negative; };

APRL_RESIDUAL_HD inline int leadingZeros(Word v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __clzll(v);
#else
  return __builtin_clzll(v);
#endif
}

APRL_RESIDUAL_HD inline Number fromDouble(double x) {
  union { double value; Word bits; } raw={x};
  const int e=static_cast<int>((raw.bits>>52)&2047u);
  const Word fraction=raw.bits&((Word(1)<<52)-1);
  if (e) return {top|(fraction<<11),e-1023,(raw.bits&top)!=0};
  if (!fraction) return {};
  const int shift=leadingZeros(fraction);
  return {fraction<<shift,-1011-shift,(raw.bits&top)!=0};
}

APRL_RESIDUAL_HD inline Number round64(Word high,Word low,int exponent,bool negative) {
  if (low>top || (low==top && (high&1))) {
    if (++high==0) { high=top; ++exponent; }
  }
  return {high,exponent,negative};
}

APRL_RESIDUAL_HD inline Number multiply(Number a,Number b) {
  if (!a.magnitude || !b.magnitude) return {};
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  Word hi=__umul64hi(a.magnitude,b.magnitude);
#else
  Word hi=static_cast<Word>((static_cast<unsigned __int128>(a.magnitude)*b.magnitude)>>64);
#endif
  Word lo=a.magnitude*b.magnitude;
  int e=a.exponent+b.exponent;
  if (hi&top) ++e;
  else { hi=(hi<<1)|(lo>>63); lo<<=1; }
  return round64(hi,lo,e,a.negative!=b.negative);
}

APRL_RESIDUAL_HD inline Number add(Number a,Number b) {
  if (!a.magnitude) return b;
  if (!b.magnitude) return a;
  if (a.exponent<b.exponent || (a.exponent==b.exponent && a.magnitude<b.magnitude)) {
    const Number swap=a; a=b; b=swap;
  }
  const int shift=a.exponent-b.exponent;
  if (shift>65) return a;
  Word hi=b.magnitude,lo=0;
  if (shift>=64) {
    lo=shift==64 ? hi : ((hi>>1)|(hi&1)); hi=0;
  } else if (shift) {
    lo=hi<<(64-shift); hi>>=shift;
  }
  if (a.negative==b.negative) {
    hi+=a.magnitude;
    if (hi<a.magnitude) {
      lo=(hi<<63)|(lo>>1)|(lo&1);
      hi=top|(hi>>1); ++a.exponent;
    }
  } else {
    hi=a.magnitude-hi-(lo!=0);
    lo=Word(0)-lo;
    if (!hi) {
      if (!lo) return {};
      hi=lo; lo=0; a.exponent-=64;
    }
    if (!(hi&top)) {
      const int n=leadingZeros(hi);
      hi=(hi<<n)|(lo>>(64-n)); lo<<=n; a.exponent-=n;
    }
  }
  return round64(hi,lo,a.exponent,a.negative);
}

APRL_RESIDUAL_HD inline Number difference(double y,double x) {
  Number a=fromDouble(x);
  a.negative=!a.negative;
  return add(fromDouble(y),a);
}

APRL_RESIDUAL_HD inline Number chargeWork(double charge,const double* e,
                                          const double* x,const double* y) {
  const Number q=fromDouble(charge);
  Number sum={};
  for (int d=0;d<3;++d)
    sum=add(sum,multiply(multiply(q,fromDouble(e[d])),difference(y[d],x[d])));
  return sum;
}

APRL_RESIDUAL_HD inline double positiveDouble(Number a) {
  if (!a.magnitude) return 0.;
  // Round directly at the destination precision, also across the normal /
  // subnormal transition. The rounded carry naturally advances the exponent.
  const int shift=a.exponent>=-1022 ? 11 : -1011-a.exponent;
  Word bits=0;
  if (shift<64) {
    const Word half=Word(1)<<(shift-1);
    const Word tail=a.magnitude&((half<<1)-1);
    bits=(a.magnitude>>shift)+(tail>half || (tail==half && ((a.magnitude>>shift)&1)));
    if (a.exponent>=-1022) {
      if (a.exponent>1023) bits=Word(2047)<<52;
      else bits+=Word(a.exponent+1022)<<52;
    }
  } else if (shift==64) bits=a.magnitude>top;
  union { Word bits; double value; } raw={bits};
  return raw.value;
}

APRL_RESIDUAL_HD inline double accumulateAbsolute(double total,Number term) {
  if (total>1.7976931348623157e308) return total;
  term.negative=false;
  return positiveDouble(add(fromDouble(total),term));
}

// Within one binary64 binade the accumulator is an integer in units of its
// ulp. Its binary80 representation is that integer times 2048. Rounding the
// addend first to binary80 and then rounding the sum to binary64 depends
// only on the integer's low parity bit. A small map therefore represents
// a sequence of the original, individually rounded positive additions.
struct Increments { Word even,odd; };
constexpr Word binadeWidth=Word(1)<<52;

APRL_RESIDUAL_HD inline Increments atExponent(Number term,int exponent) {
  if (!term.magnitude) return {};
  const int shift=exponent-term.exponent;
  if (shift<0) return {binadeWidth,binadeWidth};
  Word units=term.magnitude;
  if (shift>=64) units=(shift==64 && units>top);
  else if (shift) {
    const Word half=Word(1)<<(shift-1);
    const Word tail=units&((half<<1)-1);
    units=(units>>shift)+((tail>half) || (tail==half && ((units>>shift)&1)));
  }
  const Word whole=units>>11, fraction=units&2047;
  if (fraction==1024) return {whole+(whole&1),whole+((whole+1)&1)};
  const Word rounded=whole+(fraction>1024);
  return {rounded,rounded};
}

APRL_RESIDUAL_HD inline Increments compose(Increments first,Increments second) {
  const Word even=first.even+((first.even&1) ? second.odd : second.even);
  const Word odd=first.odd+((first.odd&1) ? second.even : second.odd);
  return {even<binadeWidth ? even : binadeWidth,odd<binadeWidth ? odd : binadeWidth};
}

APRL_RESIDUAL_HD inline int normalExponent(double x) {
  union { double value; Word bits; } raw={x};
  const int e=static_cast<int>((raw.bits>>52)&2047);
  return e==0 || e==2047 ? -2048 : e-1023;
}

APRL_RESIDUAL_HD inline bool applyInBinade(double& total,int expected,Increments map) {
  if (expected==-2048 || expected!=normalExponent(total)) return false;
  union { double value; Word bits; } raw={total};
  const Word increment=(raw.bits&1) ? map.odd : map.even;
  const Word fraction=raw.bits&(binadeWidth-1);
  if (increment>=binadeWidth-fraction) return false;
  raw.bits+=increment;
  total=raw.value;
  return true;
}

} }
#undef APRL_RESIDUAL_HD
#endif
