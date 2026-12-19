// The arithmetic of the native EKF decision (clarity/native_step/ekf_core.h): fixed text, included
// by the generated source after its constants and before its generated rate forms. Compiled with
// clarity/taylor_lookup/common.NATIVE_FLAGS (-ffp-contract=off -fno-fast-math): every operation is
// one IEEE binary64 round-to-nearest operation in the written order (std::fma: one rounding).
#include <math.h>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

typedef int (*lookup_function)(void*,const double*,const double*,double*);

// libm through volatile pointers: the compiler can neither fold nor replace the calls, so the point
// values are the ones CPython's float ** and math.exp compute through the same libm.
static double (*volatile POW)(double,double)=::pow;
static double (*volatile EXP)(double)=::exp;

// Error-free transformations: Knuth's TwoSum (s+e = a+b exactly) and Dekker's TwoProduct (p+e = a*b
// exactly when |a*b| >= 2^-900 and |a|,|b| < 2^995) (as clarity/native_step/core.h).
static inline void two_sum(double a,double b,double&s,double&e){s=a+b;double z=s-a;e=(a-(s-z))+(b-z);}
static inline void split(double a,double&h,double&l){double c=134217729.0*a;h=c-(c-a);l=a-h;}
static inline void two_prod(double a,double b,double&p,double&e){p=a*b;double ah,al,bh,bl;split(a,ah,al);split(b,bh,bl);e=((ah*bh-p)+ah*bl+al*bh)+al*bl;}
static inline uint64_t bits_of(double x){uint64_t b;std::memcpy(&b,&x,8);return b;}
static inline double of_bits(uint64_t b){double x;std::memcpy(&x,&b,8);return x;}
// up(x): x is a round-to-nearest result; the exact value is at most the next double (core.h's up).
static inline double up(double x){
 if(x>=0.0&&x<INFINITY){uint64_t b=bits_of(x);if(b>>63)b=0;return of_bits(b+1);}
 if(x<0.0)return std::nextafter(x,INFINITY);
 return x;
}
static inline double dn(double x){return -up(-x);}
static inline double add_up(double a,double b){return up(a+b);}
static inline double mul_up(double a,double b){return up(a*b);}
// For operands >= +0: the next double above the rounded result (+inf becomes NaN, which fails
// every bound test below, so an overflowing bound rejects).
static inline double upp(double x){return of_bits(bits_of(x)+1);}
static inline double addp(double a,double b){return upp(a+b);}
static inline double mulp(double a,double b){return upp(a*b);}
// |t - RN(t)| <= u |t| + 2^-1075 (u = 2^-53), and |t| <= |RN(t)| (1 + u): so for a product or
// quotient |t - v| <= UU |v| + ETA with UU = 2^-53 (1 + 2^-52) >= u/(1-u); a sum is exact on
// underflow, |t - v| <= UU |v|.
static const double UU=0x1.0000000000001p-53,ETA=0x1p-1074;
static inline double rho_mul(double v){return upp(UU*std::fabs(v)+ETA);}
static inline double rho_add(double v){return upp(UU*std::fabs(v));}

// Compensated affine form (Ogita-Rump-Oishi Dot2, copied from core.h). The exact value is
// X = q0 + sum q[k] y[k], c the nearest doubles of q, d >= |q - c|. On return |X - (p + s)| <= bound.
static inline void affine(int K,const double*c,const double*d,const double*y,double c0,double d0,double&p,double&s,double&bound){
 p=c0;s=0.0;double z=0.0,w=d0;int used=0;
 for(int k=0;k<K;k++){
  if(c[k]==0.0&&d[k]==0.0)continue;
  double h,e,q;two_prod(c[k],y[k],h,e);two_sum(p,h,p,q);s=s+(q+e);used++;
  z=add_up(z,add_up(std::fabs(q),std::fabs(e)));
  if(d[k]!=0.0)w=add_up(w,mul_up(d[k],std::fabs(y[k])));
  if(std::fabs(h)<0x1p-900)w=add_up(w,0x1p-890);
 }
 bound=add_up(mul_up(GAMMA[used],z),w);
}

// exp enclosure: lo <= exp(x) <= hi for a binary64 x. x = k ln2 + r with k = rint(x/ln2): TwoProduct
// and TwoSum give x - k LN2H exactly, so r_true = s + t - e - k LN2L - k delta, |delta| <= DLN2, and
// the four roundings of r below each err by at most UU of their result (plus ETA for the product);
// exp(r) by Horner on the Taylor polynomial of degree NP, within EPS_POLY for |r| <= RMAX
// (ekf_generate.exp_constants); |exp(r_true) - exp(r)| <= EXPRMAX |r_true - r|; scaling by 2^k is
// exact in the normal range (|x| < 700).
static void exp_encl(double x,double&lo,double&hi){
 if(std::isnan(x)){lo=hi=x;return;}
 if(!(x>-700.0)){lo=0.0;hi=0x1p-1000;return;}          // exp(-700) < 2^-1000
 if(!(x<700.0)){lo=0x1p1000;hi=INFINITY;return;}        // exp(700) > 2^1000
 double k=std::nearbyint(x*INVLN2);
 double p,e;two_prod(k,LN2H,p,e);double s,t;two_sum(x,-p,s,t);
 double c=t-e,d=k*LN2L,w=c-d,r=s+w;
 double er=addp(addp(mulp(UU,addp(addp(std::fabs(c),std::fabs(d)),addp(std::fabs(w),std::fabs(r)))),ETA),mulp(std::fabs(k),DLN2));
 if(!(addp(std::fabs(r),er)<=RMAX)){lo=0.0;hi=INFINITY;return;}
 double y=EXPC[NP];for(int i=NP-1;i>=0;i--)y=y*r+EXPC[i];
 double E=addp(EPS_POLY,mulp(EXPRMAX,er));
 int ki=(int)k;lo=std::ldexp(dn(y-E),ki);hi=std::ldexp(up(y+E),ki);
}

// Balls: v is the binary64 value the Python point arithmetic computes, r >= |exact - v| where exact
// is the same expression in real arithmetic from the same binary64 inputs (the Arb enclosure of
// ekf_runtime._checked_prediction). |x_e y_e - x y| <= |x| r_y + |y| r_x + r_x r_y.
struct B{double v,r;};
static inline B bmulc(double c,B y){double v=c*y.v;return B{v,addp(mulp(std::fabs(c),y.r),rho_mul(v))};}
static inline B bmul(B x,B y){double v=x.v*y.v;return B{v,addp(addp(mulp(std::fabs(x.v),y.r),mulp(std::fabs(y.v),x.r)),addp(mulp(x.r,y.r),rho_mul(v)))};}
static inline B badd(B x,B y){double v=x.v+y.v;return B{v,addp(addp(x.r,y.r),rho_add(v))};}
static inline B badd0(B t){return B{0.0+t.v,t.r};}                      // 0.0 + t is exact
static const B PIB={PI_D,PI_R};                                         // |pi - math.pi| <= PI_R (Arb)

// v ** k for an integer k != 0, 1: CPython's float_pow (its special cases, then libm pow of |v| with
// the sign of an odd power, errno checked as _Py_ADJUST_ERANGE1 does); the ball of the real power:
// repeated ball products, then the reciprocal ball |1/a - 1/b| <= r/(|a| (|a| - r)) for k < 0, and
// the distance of the libm value to that ball's centre.
static int bpow(B x,int k,B&out){
 double iv=x.v,iw=(double)k,ix;bool odd=(k%2)!=0;
 if(std::isnan(iv))ix=iv;
 else if(std::isinf(iv))ix=iw>0.0?(odd?iv:std::fabs(iv)):(odd?std::copysign(0.0,iv):0.0);
 else if(iv==0.0){if(iw<0.0)return E_POWZERO;ix=odd?iv:0.0;}
 else{
  bool neg=false;double base=iv;if(base<0.0){base=-base;neg=odd;}
  if(base==1.0)ix=neg?-1.0:1.0;
  else{
   errno=0;ix=POW(base,iw);
   if(errno==0){if(std::isinf(ix))errno=ERANGE;}else if(errno==ERANGE&&ix==0.0)errno=0;
   if(neg)ix=-ix;
   if(errno)return E_POWOVER;
  }
 }
 if(!std::isfinite(iv)||!std::isfinite(ix)){out=B{ix,INFINITY};return 0;}
 int a=k<0?-k:k;B w=x;for(int i=1;i<a;i++)w=bmul(w,x);
 if(k<0){
  double m=std::fabs(w.v);if(!(w.r<m)){out=B{ix,INFINITY};return 0;}
  double den=dn(dn(m-w.r)*m);if(!(den>0.0)){out=B{ix,INFINITY};return 0;}
  double q=1.0/w.v;w=B{q,addp(up(w.r/den),rho_mul(q))};
 }
 out=B{ix,addp(w.r,up(std::fabs(ix-w.v)))};
 return 0;
}
// math.exp (OverflowError on overflow, as CPython's math_1); the ball: exp over [v - r, v + r] lies
// in [lo e^-r, hi e^r], e^r <= 1 + r + r^2 and e^-r >= 1 - r for r <= 1/2.
static int bexp(B a,B&out){
 double y=EXP(a.v);
 if(std::isinf(y)&&std::isfinite(a.v))return E_EXPOVER;
 if(!std::isfinite(a.v)||!(a.r<=0.5)){out=B{y,INFINITY};return 0;}
 double lo,hi;exp_encl(a.v,lo,hi);
 double hb=mulp(hi,addp(1.0,addp(a.r,mulp(a.r,a.r))));
 double om=dn(1.0-a.r),lb=om>0.0?dn(lo*om):0.0;if(!(lb>=0.0))lb=0.0;
 out=B{y,std::max(up(hb-y),up(y-lb))};
 return 0;
}
// math.sqrt(max(arg, 0.0)) (the predictor's clamp, Python max semantics); the ball: the clamped
// root is increasing, so the exact value lies in [sqrt(max(v - r, 0)), sqrt(max(v + r, 0))]
// (sqrt is correctly rounded: one step outward bounds it).
static inline B bsqrt(B a){
 double m=(0.0>a.v)?0.0:a.v,y=std::sqrt(m);
 double lo=dn(a.v-a.r),hi=up(a.v+a.r);
 double slo=lo>0.0?dn(std::sqrt(lo)):0.0;if(!(slo>=0.0))slo=0.0;
 double shi=hi>0.0?up(std::sqrt(hi)):0.0;
 return B{y,std::max(up(y-slo),up(shi-y))};
}

// Outward intervals (the band; clarity/cstr/invariant_band.py computes these in exact rationals and
// Arb balls): every endpoint is the round-to-nearest result moved one double outward.
struct I{double lo,hi;};
static inline I iadd(I a,I b){return I{dn(a.lo+b.lo),up(a.hi+b.hi)};}
static inline I isub(I a,I b){return I{dn(a.lo-b.hi),up(a.hi-b.lo)};}
static inline I imul(I a,I b){
 double p1=a.lo*b.lo,p2=a.lo*b.hi,p3=a.hi*b.lo,p4=a.hi*b.hi;
 return I{dn(std::min(std::min(p1,p2),std::min(p3,p4))),up(std::max(std::max(p1,p2),std::max(p3,p4)))};
}
static inline I idivp(I a,I b){   // b.lo > 0
 double q1=a.lo/b.lo,q2=a.lo/b.hi,q3=a.hi/b.lo,q4=a.hi/b.hi;
 return I{dn(std::min(std::min(q1,q2),std::min(q3,q4))),up(std::max(std::max(q1,q2),std::max(q3,q4)))};
}
