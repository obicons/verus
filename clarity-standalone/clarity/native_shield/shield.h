// The native base-pipeline shield of one continuous model (clarity/native_shield/README.md).
// Fixed text: generate.py writes the model's constants and selects its decision (SHIELD_*), then
// includes this file. Compiled with clarity/taylor_lookup/common.NATIVE_FLAGS (-ffp-contract=off
// -fno-fast-math): every operation below is one IEEE binary64 round-to-nearest operation in the
// written order. The table is evaluated by lookup.cpp's lookup_interval through its own library.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <initializer_list>

typedef int (*lookup_function)(void*,const double*,const double*,double*);
struct Ctx{lookup_function lookup;void*table;void*extra;void*state;};
static int64_t refined=0;   // endpoints proven by refine() (diagnostic)
extern "C" int64_t shield_refined(){return refined;}

// Error-free transformations and upward rounding: clarity/native_step/core.h, the same text.
// TwoSum (s+e = a+b exactly); TwoProduct (p+e = a*b exactly when |a*b| >= 2^-900 and |a|,|b| < 2^995).
static inline void two_sum(double a,double b,double&s,double&e){s=a+b;double z=s-a;e=(a-(s-z))+(b-z);}
static inline void split(double a,double&h,double&l){double c=134217729.0*a;h=c-(c-a);l=a-h;}
static inline void two_prod(double a,double b,double&p,double&e){p=a*b;double ah,al,bh,bl;split(a,ah,al);split(b,bh,bl);e=((ah*bh-p)+ah*bl+al*bh)+al*bl;}
// x a round-to-nearest result: the exact value is at most the next double (at least the previous one).
static inline double up(double x){
 if(x>=0.0&&x<INFINITY){uint64_t b;std::memcpy(&b,&x,8);if(b>>63)b=0;b+=1;std::memcpy(&x,&b,8);return x;}
 if(x<0.0)return std::nextafter(x,INFINITY);
 return x;
}
static inline double dn(double x){return -up(-x);}
static inline double add_up(double a,double b){return up(a+b);}
static inline double mul_up(double a,double b){return up(a*b);}
static inline double add_dn(double a,double b){return dn(a+b);}
static inline double sub_up(double a,double b){return up(a-b);}
static inline double sub_dn(double a,double b){return dn(a-b);}
// Python's max(a, b) and min(a, b): the first argument unless the second is strictly beyond it.
static inline double pymax(double a,double b){return b>a?b:a;}
static inline double pymin(double a,double b){return b<a?b:a;}

// Compensated affine form (Ogita-Rump-Oishi Dot2; core.h's affine). The exact value is
// X = q0 + sum q[k] y[k], c the doubles of q, d >= |q - c|. On return |X - (p + s)| <= bound.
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
// Half the smaller gap around |r|: an error below it proves r is the nearest double.
static inline double half_gap(double r){double a=std::fabs(r);return std::fmin(std::nextafter(a,INFINITY)-a,a-std::nextafter(a,-INFINITY))*0.5;}
// r the nearest double of the exact affine form, when the error bound proves it.
static inline bool nearest(int K,const double*c,const double*d,const double*y,double&r){
 double p,s,b,t;affine(K,c,d,y,0.0,0.0,p,s,b);two_sum(p,s,r,t);
 double e=add_up(std::fabs(t),b);
 return std::isfinite(r)&&e<half_gap(r);
}

// Shewchuk's Grow-Expansion with zero elimination: e (nonoverlapping, increasing magnitude, m
// components) plus b, exactly; returns the new length. The sign of an expansion is its last component's.
static inline int grow(double*e,int m,double b){
 double q=b;int k=0;
 for(int i=0;i<m;i++){double s,h;two_sum(q,e[i],s,h);q=s;if(h!=0.0)e[k++]=h;}
 if(q!=0.0)e[k++]=q;
 return k;
}
extern "C" Ctx*shield_create(lookup_function lookup,void*table){Ctx*c=new Ctx();c->lookup=lookup;c->table=table;c->extra=nullptr;c->state=nullptr;return c;}

#ifdef SHIELD_AFFINE
// The sign of X - t1 - t2, X = sum_v K[v] z_v with K[v] = KC[v][0..3] + delta_v, |delta_v| <= D4[v]:
// the products are exact (TwoProduct), their sum with -t1 and -t2 is an exact expansion S, and
// |X - t - S| <= E = sum D4[v] |z_v|; 0 when |S| does not exceed E (undecided).
static int sign_minus(const double(*KC)[4],const double*D4,const double*z,double t1,double t2){
 double e[8*NV+3];int m=0;double E=0.0;
 for(int v=0;v<NV;v++){
  if(D4[v]!=0.0)E=add_up(E,mul_up(D4[v],std::fabs(z[v])));
  for(int k=0;k<4;k++){
   if(KC[v][k]==0.0)continue;
   double p,f;two_prod(KC[v][k],z[v],p,f);
   if(!std::isfinite(p)||!std::isfinite(f))return 0;
   if(std::fabs(p)<0x1p-900)E=add_up(E,0x1p-890);
   m=grow(e,m,p);m=grow(e,m,f);
  }
 }
 m=grow(e,m,-t1);m=grow(e,m,-t2);
 double top=m?e[m-1]:0.0;
 if(!(std::fabs(top)>mul_up(2.0,E)))return 0;   // |S| >= |top|(1 - 2^-52) > E
 return top>0.0?1:-1;
}
// The nearest double of X when the compensated bound alone does not prove r: X lies within one gap
// of r (bound e), so the nearest is prev(r), r or next(r); the signs of X minus the two midpoints decide.
static bool refine(const double(*KC)[4],const double*D4,const double*z,double r,double e,double&out){
 if(!std::isfinite(r)||r==0.0)return false;
 double nx=std::nextafter(r,INFINITY),pv=std::nextafter(r,-INFINITY),gu=nx-r,gd=r-pv;
 if(!(e<std::fmin(gu,gd))||!(gu>=0x1p-1073)||!(gd>=0x1p-1073))return false;
 int hi=sign_minus(KC,D4,z,r,gu*0.5),lo=sign_minus(KC,D4,z,r,-gd*0.5);   // the midpoints r +- gap/2, exactly
 if(hi==0||lo==0)return false;
 out=hi>0?nx:lo<0?pv:r;
 return true;
}
// The Python reference box (sensor_box.SensorBox.box, then outward): per endpoint the double next
// (outward) to the nearest double of X_o = sum_v K[sigma][o][v] z_v, z = (y, |y|, u, 1), K exact
// (generate.affine_box). Fast: the compensated dot product on K ~ KC[0] + KC[1] (within KD2);
// where its bound does not prove the nearest double, refine() on the four-part coefficients;
// FALLBACK when neither proves it.
static int sensor_box(const double*y,double u,double*box){
 double z[NV];
 for(int j=0;j<NREAD;j++){if(!std::isfinite(y[j]))return FALLBACK;z[j]=y[j];z[NREAD+j]=std::fabs(y[j]);}
 if(!std::isfinite(u))return FALLBACK;
 z[2*NREAD]=u;z[2*NREAD+1]=1.0;
 int bits=0;
 for(int j=0;j<NREAD;j++){
  int sigma=1;
  if(SMODE[j]==1)sigma=-1;
  else if(SMODE[j]==2)sigma=u>TAU[j]?BSIGN[j]:-BSIGN[j];            // the threshold is not a double
  else if(SMODE[j]==3)sigma=u>TAU[j]?BSIGN[j]:u<TAU[j]?-BSIGN[j]:1;  // w_j = 0 at u = TAU: either sign
  if(sigma<0)bits|=1<<j;
 }
 double c[2*NV],d[2*NV],yy[2*NV];
 for(int o=0;o<NOUT;o++){
  const double(*K)[4]=KC[bits][o];
  for(int v=0;v<NV;v++){c[2*v]=K[v][0];d[2*v]=0.0;yy[2*v]=z[v];c[2*v+1]=K[v][1];d[2*v+1]=KD2[bits][o][v];yy[2*v+1]=z[v];}
  double p,s,b,r,t;affine(2*NV,c,d,yy,0.0,0.0,p,s,b);two_sum(p,s,r,t);
  double e=add_up(std::fabs(t),b);
  if(!(std::isfinite(r)&&e<half_gap(r))){
   double x;if(!refine(K,KD4[bits][o],z,r,e,x))return FALLBACK;
   r=x;refined++;
  }
  box[o]=(o&1)?std::nextafter(r,INFINITY):std::nextafter(r,-INFINITY);
 }
 return 0;
}
static int box_and_lookup(Ctx*ctx,const double*y,double u,double*box,double*mid,double&lo,double&hi){
 int rc=sensor_box(y,u,box);if(rc)return rc;
 for(int j=0;j<NOUT/2;j++)mid[j]=(box[2*j]+box[2*j+1])/2;
 double v[2];rc=ctx->lookup(ctx->table,mid,box,v);
 if(rc)return rc==1?E_NOACTION:E_DOMAIN;
 lo=v[0];hi=v[1];
 if(lo>hi)return E_EMPTYLOOKUP;
 return 0;
}
#ifndef SHIELD_TANKS
extern "C" int shield_box(const double*y,double u,double*box){return sensor_box(y,u,box);}
#endif
#endif

#ifdef SHIELD_PENDULUM
// FirstOrderPendulum._select_state on the box (no latent, no backup for a box).
extern "C" int pendulum_decide(Ctx*ctx,const double*y,double u,double proposal,double*out){
 if(!std::isfinite(proposal))return FALLBACK;
 double box[NOUT],mid[NOUT/2],low,high;int rc=box_and_lookup(ctx,y,u,box,mid,low,high);if(rc)return rc;
 low=pymax(low,-VOLT);high=pymin(high,VOLT);
 if(low>high)return E_EMPTY;
 out[0]=pymin(high,pymax(low,proposal));out[1]=low;out[2]=high;
 return 0;
}
#endif

#ifdef SHIELD_MOTOR
// ExecutableMotorPrediction.box_interval's bridge allowance: the smallest double >= lo + budget
// (the largest <= hi - budget). lo + BETA = s + e exactly (TwoSum), budget = BETA + g; the exact
// sum is s + r, r = e + g, |r| <= |e| + |g| < half a gap around s (checked), so the sign of r
// (e against -g, exactly by the brackets of -g) decides.
static int ceil_plus(double lo,double&out){
 double s,e;two_sum(lo,BETA,s,e);
 if(!(add_up(std::fabs(e),GUP)<half_gap(s))||!std::isfinite(s))return FALLBACK;
 out=e>NEGG_DOWN?std::nextafter(s,INFINITY):s;   // r > 0: up; r <= 0: s
 return 0;
}
static int floor_minus(double hi,double&out){
 double s,e;two_sum(hi,-BETA,s,e);
 if(!(add_up(std::fabs(e),GUP)<half_gap(s))||!std::isfinite(s))return FALLBACK;
 out=e<POSG_UP?std::nextafter(s,-INFINITY):s;    // r = e - g < 0: down; r >= 0: s
 return 0;
}
// FirstOrderMotor.select on the box.
extern "C" int motor_decide(Ctx*ctx,const double*y,double u,double proposal,double*out){
 if(!std::isfinite(proposal))return FALLBACK;
 double box[NOUT],mid[NOUT/2],lo,hi;int rc=box_and_lookup(ctx,y,u,box,mid,lo,hi);if(rc)return rc;
 double low=lo,high=hi;
 if(lo>NEGLIM_DOWN){rc=ceil_plus(lo,low);if(rc)return rc;}     // lo > -limit exactly
 if(hi<LIM_UP){rc=floor_minus(hi,high);if(rc)return rc;}       // hi < limit exactly
 if(low>high)return E_BRIDGE;
 low=pymax(low,-VMOTOR);high=pymin(high,VMOTOR);
 if(low>high)return E_EMPTY;
 double inset=pymin(1e-7,(high-low)/4);
 double volts=pymin(pymax(proposal*VMOTOR,low+inset),high-inset);
 double action=pymin(pymax(volts/VMOTOR,-1.),1.);
 out[0]=action;out[1]=std::fabs(action-proposal)>1e-8;out[2]=low;out[3]=high;
 return 0;
}
#endif

#ifdef SHIELD_DEVICE
// FirstOrderDevice._decide_native on the box (no backup for a box).
extern "C" int device_decide(Ctx*ctx,const double*y,double u,double proposal,double*out){
 if(!std::isfinite(proposal))return FALLBACK;
 double box[NOUT],mid[NOUT/2],lo,hi;int rc=sensor_box(y,u,box);if(rc)return rc;
 bool point=true;
 for(int j=0;j<NOUT/2;j++){mid[j]=(box[2*j]+box[2*j+1])/2;point&=box[2*j]==box[2*j+1];}
 if(point)return FALLBACK;
 double v[2];rc=ctx->lookup(ctx->table,mid,box,v);
 if(rc)return E_NOACTION;
 lo=v[0];hi=v[1];
 if(lo>hi)return E_NOACTION;
 out[0]=pymin(hi,pymax(lo,proposal));out[1]=lo;out[2]=hi;
 return 0;
}
#endif

#ifdef SHIELD_DD
// Kept out of line: a decision runs these many times, and its time is mostly the cold code cache
// between decisions (the plant simulation runs in between), so the small text matters more.
#define NOINLINE __attribute__((noinline))
// Emulation of the Python reference's exact-rational enclosures (the tanks' Picard carry, the
// reactor's band) in double-double with a running error bound. A D {h, l, e} stands for the
// reference's exact rational X: h + l is a normalized double-double and |X - (h + l)| <= e. Every
// operation's rounding errors are bounded by the unit roundoff u = 2^-53 of its result (round to
// nearest; additions are exact in the subnormal range, products are guarded below 2^-900), and the
// error terms are summed with upward rounding. The reference's branches (containment, sign tests)
// are taken only when the bound proves them, its min/max when undecided become the union (the value
// of either, with the larger error), and its final doubles only when the bound proves the nearest;
// otherwise FALLBACK (the reference decides). So a committed native result is the reference's, for
// every choice of the reference's Arb endpoints within ARB_REL of the true values; with the true
// values it is the same enclosure algorithm in exact arithmetic, so the native box is a proven
// enclosure whatever Arb returns.
static const double UNIT=0x1p-53;
static const D DZERO={0.0,0.0,0.0};
static inline D dexact(double x){return D{x,0.0,0.0};}
static inline D dneg(D a){return D{-a.h,-a.l,a.e};}
static inline D dscale(D a,double k){return D{a.h*k,a.l*k,a.e*k};}   // k a power of two (no under/overflow here)
static inline double dmag(D a){return add_up(std::fabs(a.h),std::fabs(a.l));}
NOINLINE static D dadd(D a,D b){
 if(a.h==0.0&&a.l==0.0&&a.e==0.0)return b;
 if(b.h==0.0&&b.l==0.0&&b.e==0.0)return a;
 double s,t;two_sum(a.h,b.h,s,t);double w=a.l+b.l,t2=t+w;D r;two_sum(s,t2,r.h,r.l);
 r.e=add_up(add_up(a.e,b.e),mul_up(UNIT,add_up(std::fabs(w),std::fabs(t2))));
 return r;
}
static inline D dsub(D a,D b){return dadd(a,dneg(b));}
NOINLINE static D dmul(D a,D b){
 double p,q;two_prod(a.h,b.h,p,q);double c1=a.h*b.l,c2=a.l*b.h,w=c1+c2,t=q+w;D r;two_sum(p,t,r.h,r.l);
 double rnd=mul_up(UNIT,add_up(add_up(std::fabs(c1),std::fabs(c2)),add_up(std::fabs(w),std::fabs(t))));
 rnd=add_up(rnd,mul_up(std::fabs(a.l),std::fabs(b.l)));                 // the dropped a.l b.l
 if((p!=0.0&&std::fabs(p)<0x1p-900)||(c1!=0.0&&std::fabs(c1)<0x1p-900)||(c2!=0.0&&std::fabs(c2)<0x1p-900))rnd=add_up(rnd,0x1p-890);
 double prop=add_up(add_up(mul_up(dmag(a),b.e),mul_up(dmag(b),a.e)),mul_up(a.e,b.e));   // |XaXb - vavb|
 r.e=add_up(rnd,prop);
 return r;
}
static inline bool dfinite(D a){return std::isfinite(a.h)&&std::isfinite(a.l)&&std::isfinite(a.e);}
// +1: surely a > b; -1: surely a < b; 2: the same exact value; 0: undecided.
NOINLINE static int dcmp(D a,D b){
 if(a.e==0.0&&b.e==0.0&&a.h==b.h&&a.l==b.l)return 2;
 // quick: Xa - Xb = (a.h - b.h) + (a.l - b.l) + errors, |fl(a.h - b.h) - (a.h - b.h)| <= u |fl(a.h - b.h)|
 double q=a.h-b.h,M=add_up(add_up(add_up(std::fabs(a.l),std::fabs(b.l)),add_up(a.e,b.e)),mul_up(UNIT,std::fabs(q)));
 if(q>M)return 1;
 if(-q>M)return -1;
 D d=dsub(a,b);double m=add_up(std::fabs(d.l),d.e);
 if(!dfinite(d))return 0;
 if(d.h>0.0&&dn(d.h-m)>0.0)return 1;
 if(d.h<0.0&&up(d.h+m)<0.0)return -1;
 return 0;
}
// The value of either: a's, with an error covering b.
NOINLINE static D dunion(D a,D b){D d=dsub(a,b);D r=a;r.e=std::fmax(a.e,add_up(b.e,add_up(dmag(d),d.e)));return r;}
// Python's max(a, b) and min(a, b) (the first unless the second is strictly beyond it).
NOINLINE static D dmaxpy(D a,D b){int c=dcmp(b,a);return c==1?b:(c==-1||c==2)?a:dunion(a,b);}
NOINLINE static D dminpy(D a,D b){int c=dcmp(b,a);return c==-1?b:(c==1||c==2)?a:dunion(a,b);}
// The reference's Arb endpoint of sqrt(X), X > 0 (rc 0; FALLBACK when X > 0 is not proven): one
// Newton step from r = fl(sqrt(h)) in double-double. With d the computed residual x - r^2
// (x = h + l), the step's error is (r - sqrt x)^2/(2r) <= d^2/(2 r^3); the residual's and the
// quotient's roundings, the propagated error e/sqrt(x - e), and ARB_REL sqrt x are added.
NOINLINE static int dsqrt(D a,D&out){
 double low=dn(a.h-add_up(std::fabs(a.l),a.e));
 if(!(low>0.0)||!dfinite(a))return FALLBACK;
 double r=std::sqrt(a.h),p,q;two_prod(r,r,p,q);
 double t1=(a.h-p)-q,d=t1+a.l,r2=2.0*r,corr=d/r2;      // a.h - p is exact (Sterbenz)
 two_sum(r,corr,out.h,out.l);
 double dd=add_up(std::fabs(d),mul_up(UNIT,add_up(std::fabs(t1),std::fabs(d))));   // >= |x - r^2|
 double den=dn(dn(r2*r)*r);
 double newton=up(mul_up(dd,dd)/den);
 double rounding=add_up(up(mul_up(UNIT,add_up(std::fabs(t1),std::fabs(d)))/dn(r2)),mul_up(UNIT,std::fabs(corr)));
 double sl=dn(std::sqrt(low)),prop=up(a.e/sl);
 out.e=add_up(add_up(newton,rounding),add_up(prop,mul_up(ARB_REL,mul_up(2.0,r))));
 return dfinite(out)?0:FALLBACK;
}
// The nearest double of X, when proven (h + l normalized: h = fl(h + l)).
static inline bool dnearest(D a,double&r){r=a.h;return std::isfinite(r)&&add_up(std::fabs(a.l),a.e)<half_gap(r);}
#ifdef SHIELD_AFFINE
// The measured box (SensorBox.measured) as D values from the exact affine forms (one pattern).
static int measured_dd(const double*y,D*box){
 double z[NV];
 for(int j=0;j<NREAD;j++){if(!std::isfinite(y[j]))return FALLBACK;z[j]=y[j];z[NREAD+j]=std::fabs(y[j]);}
 z[2*NREAD]=0.0;z[2*NREAD+1]=1.0;
 double c[2*NV],d[2*NV],yy[2*NV];
 for(int o=0;o<NOUT;o++){
  const double(*K)[4]=KC[0][o];
  for(int v=0;v<NV;v++){c[2*v]=K[v][0];d[2*v]=0.0;yy[2*v]=z[v];c[2*v+1]=K[v][1];d[2*v+1]=KD2[0][o][v];yy[2*v+1]=z[v];}
  double p,s,b;affine(2*NV,c,d,yy,0.0,0.0,p,s,b);
  two_sum(p,s,box[o].h,box[o].l);box[o].e=b;
  if(!dfinite(box[o]))return FALLBACK;
 }
 return 0;
}
#endif
// Intervals of D (the reference's (lo, hi) pairs) and its imul, ineg, iadd.
struct I{D lo,hi;};
// both lower ends proven >= 0 (and lo <= hi, as every reference interval): min x0 y0, max x1 y1, exactly.
static inline bool nonneg(D a){return a.h>=0.0&&dn(a.h-add_up(std::fabs(a.l),a.e))>=0.0;}
NOINLINE static I imul(I x,I y){
 if(nonneg(x.lo)&&nonneg(y.lo))return I{dmul(x.lo,y.lo),dmul(x.hi,y.hi)};
 D p[4]={dmul(x.lo,y.lo),dmul(x.lo,y.hi),dmul(x.hi,y.lo),dmul(x.hi,y.hi)};
 I r{p[0],p[0]};for(int k=1;k<4;k++){r.lo=dminpy(r.lo,p[k]);r.hi=dmaxpy(r.hi,p[k]);}
 return r;
}
static inline I ineg(I x){return I{dneg(x.hi),dneg(x.lo)};}
static inline I iadd2(I x,I y){return I{dadd(x.lo,y.lo),dadd(x.hi,y.hi)};}
// Kleene truth: 1 true, 0 false, -1 undecided.
static inline int le(D a,D b){int c=dcmp(a,b);return (c==-1||c==2)?1:c==1?0:-1;}
static inline int kand(int a,int b){return (a==0||b==0)?0:(a==1&&b==1)?1:-1;}
static const int RAISE=-7;   // the reference raises ValueError (no Picard enclosure)
// clarity.enclosure.picard (TanksPlant._picard, reactor_exact.Model._picard): X with
// X0 + [0, h] f(X, u) inside X, the box grown to the need widened on each side by a quarter of its
// radius (the width at least WMIN) and by the smallest positive double, until the need is inside, the
// box stops changing or (positive) a tank level reaches 0. rc 0 (Y), RAISE, FALLBACK.
static const D DTINY{0x1p-1074,0.0,0.0};
template<class FB> static int picard(const I*X0,I u,D h,I*Y,FB fbox,bool positive,I*FY){
 I X[2]={X0[0],X0[1]};
 for(int it=0;;it++){
  I F[2];int rc=fbox(X,u,F);if(rc)return rc;
  I need[2];D mlo[2],mhi[2];
  for(int i=0;i<2;i++){
   mlo[i]=dminpy(DZERO,dmul(h,F[i].lo));mhi[i]=dmaxpy(DZERO,dmul(h,F[i].hi));
   need[i]=I{dadd(X0[i].lo,mlo[i]),dadd(X0[i].hi,mhi[i])};
  }
  int inside=1;
  for(int i=0;i<2;i++){
   int a,b;
   if(it==0){a=le(DZERO,mlo[i]);b=le(mhi[i],DZERO);}   // X = X0: X0.lo <= X0.lo + m iff 0 <= m
   else{a=le(X[i].lo,need[i].lo);b=le(need[i].hi,X[i].hi);}
   inside=kand(inside,kand(a,b));
  }
  if(inside<0)return FALLBACK;
  if(inside==1){Y[0]=X[0];Y[1]=X[1];FY[0]=F[0];FY[1]=F[1];return 0;}   // f_box(Y), which the caller needs next
  I NX[2];
  for(int i=0;i<2;i++){
   D wd=dmaxpy(dsub(need[i].hi,need[i].lo),WMIN),w8=dscale(wd,0.125);
   NX[i]=I{dsub(dsub(need[i].lo,w8),DTINY),dadd(dadd(need[i].hi,w8),DTINY)};
  }
  if(it>0){   // the reference refuses when the inflated box equals the last one
   int same=1;
   for(int i=0;i<2;i++)same=kand(same,kand(kand(le(NX[i].lo,X[i].lo),le(X[i].lo,NX[i].lo)),kand(le(NX[i].hi,X[i].hi),le(X[i].hi,NX[i].hi))));
   if(same<0)return FALLBACK;
   if(same==1)return RAISE;
  }
  X[0]=NX[0];X[1]=NX[1];
  if(positive){
   int t0=le(X[0].lo,DZERO),t1=le(X[1].lo,DZERO);
   int empty=(t0==1||t1==1)?1:(t0==0&&t1==0)?0:-1;
   if(empty<0)return FALLBACK;
   if(empty)return RAISE;
  }
 }
}
// The recovery pieces (payload/<model>-recovery.npz, loaded and hashed by the Python owner).
struct Pieces{const double*e0;const double*e1;int64_t n0,n1;const int64_t*offsets;const double*pieces;};
extern "C" void shield_pieces(Ctx*c,const double*e0,int64_t n0,const double*e1,int64_t n1,const int64_t*offsets,const double*pieces){
 Pieces*p=new Pieces{e0,e1,n0,n1,offsets,pieces};c->extra=p;
}
static inline int64_t upper_index(const double*e,int64_t n,double x){int64_t lo=0,hi=n;while(lo<hi){int64_t m=(lo+hi)/2;if(e[m]<=x)lo=m+1;else hi=m;}return lo;}
// _ReactorRecoveryPieces._cells for a box: the cell index ranges, false when outside the edges.
static bool cell_ranges(const Pieces*P,const double*box,int64_t*a,int64_t*b){
 const double*E[2]={P->e0,P->e1};int64_t N[2]={P->n0,P->n1};
 for(int j=0;j<2;j++){
  double l=box[2*j],h=box[2*j+1];
  if(!(E[j][0]<=l&&l<=h&&h<=E[j][N[j]-1]))return false;
  a[j]=std::min(upper_index(E[j],N[j],l)-1,N[j]-2);b[j]=std::min(upper_index(E[j],N[j],h)-1,N[j]-2);
 }
 return true;
}
// The pieces valid for every listed cell (admitted's running intersection, the reference's order:
// out outer, own inner): rc 0 with n pieces in *res, E_NORECOVERY (none), FALLBACK (buffer).
static const int PMAX=2048;
static int intersect(const Pieces*P,const int64_t*cells,int count,const double**res,int&n){
 static thread_local double cur[2][2*PMAX];int nc=-1,which=0;
 for(int x=0;x<count;x++){
  int64_t c=cells[x],s=P->offsets[c],t=P->offsets[c+1];
  if(nc<0){
   if(t-s>PMAX)return FALLBACK;
   nc=0;for(int64_t q=s;q<t;q++){cur[0][2*nc]=P->pieces[2*q];cur[0][2*nc+1]=P->pieces[2*q+1];nc++;}
   which=0;
  }else{
   int m=0;double*dst=cur[1-which];const double*src=cur[which];
   for(int y=0;y<nc;y++)for(int64_t q=s;q<t;q++){
    double lo=pymax(src[2*y],P->pieces[2*q]),hi=pymin(src[2*y+1],P->pieces[2*q+1]);
    if(lo<=hi){if(m>=PMAX)return FALLBACK;dst[2*m]=lo;dst[2*m+1]=hi;m++;}
   }
   nc=m;which=1-which;
  }
  if(nc==0)return E_NORECOVERY;
 }
 if(nc<=0)return E_NORECOVERY;
 *res=cur[which];n=nc;
 return 0;
}
#endif

#ifdef SHIELD_TANKS
// TanksPlant.f_box in the reference's order.
static const I CA={PA_LO,PA_HI},CB1={PB1_LO,PB1_HI},CC={PC_LO,PC_HI},CB2={PB2_LO,PB2_HI};
static inline int s_over(I x,I&s){int rc=dsqrt(x.lo,s.lo);if(rc)return rc;return dsqrt(x.hi,s.hi);}
static int f_box(const I*X,I u,I*F){
 I s1,s2;int rc=s_over(X[0],s1);if(rc)return rc;rc=s_over(X[1],s2);if(rc)return rc;
 F[0]=iadd2(imul(CA,u),ineg(imul(CB1,s1)));
 F[1]=iadd2(imul(CC,s1),ineg(imul(CB2,s2)));
 return 0;
}
// SensorBox.carry (clarity.enclosure.hold: the hold split into 1, 2, 4, ... equal sub-steps until
// every one closes; refused when a doubling reaches no further into the hold before failing, or at
// the binary64 resolution of the hold), then outward: the reference's box, or FALLBACK, or RAISE.
static int tanks_box(const double*y,double uin,double*box){
 if(!std::isfinite(uin))return FALLBACK;
 D m[NOUT];int rc=measured_dd(y,m);if(rc)return rc;
 I X0[2]={{m[0],m[1]},{m[2],m[3]}};I u{dexact(uin),dexact(uin)};
 double reached=-1.0;   // the fraction of the hold the last splitting reached before failing
 for(double n=1;;n*=2){
  D h=dscale(HOLD,1.0/n);
  I start[2]={X0[0],X0[1]};bool ok=true;double failed=0.0;
  for(double k=0;k<n;k++){
   I Y[2],F[2];rc=picard(start,u,h,Y,f_box,true,F);
   if(rc==RAISE){ok=false;failed=k/n;break;}
   if(rc)return rc;
   for(int i=0;i<2;i++)start[i]=I{dmaxpy(dadd(start[i].lo,dmul(h,F[i].lo)),Y[i].lo),dminpy(dadd(start[i].hi,dmul(h,F[i].hi)),Y[i].hi)};
  }
  if(!ok){
   if(reached>=0.0&&failed<=reached)return RAISE;   // splitting makes no progress
   double hh=HOLD.h;
   if(std::nextafter(hh,INFINITY)-hh>hh/(2*n))return RAISE;   // the sub-step below the hold's resolution
   reached=failed;
   continue;
  }
  for(int i=0;i<2;i++){
   double a,b;
   if(!dnearest(dsub(start[i].lo,MARGIN),a)||!dnearest(dadd(start[i].hi,MARGIN),b))return FALLBACK;
   box[2*i]=std::nextafter(a,-INFINITY);box[2*i+1]=std::nextafter(b,INFINITY);
  }
  return 0;
 }
}
extern "C" int shield_box(const double*y,double u,double*box){int rc=tanks_box(y,u,box);return rc==RAISE?E_PICARD:rc;}
// FirstOrderDevice._decide_native's tanks branch on the box: the table interval within one of the
// recovery pieces of every cell the box touches (_ReactorRecoveryPieces.admitted, no band); nearest.
extern "C" int tanks_decide(Ctx*ctx,const double*y,double u,double proposal,double*out){
 if(!std::isfinite(proposal))return FALLBACK;
 double box[4];int rc=tanks_box(y,u,box);
 if(rc==RAISE)return E_PICARD;
 if(rc)return rc;
 double mid[2]={(box[0]+box[1])/2,(box[2]+box[3])/2};
 if(box[0]==box[1]&&box[2]==box[3])return FALLBACK;
 for(int j=0;j<4;j++)out[3+j]=box[j];
 double v[2];rc=ctx->lookup(ctx->table,mid,box,v);
 if(rc||v[0]>v[1])return E_NOACTION;
 double lo=v[0],hi=v[1];
 const Pieces*P=(const Pieces*)ctx->extra;int64_t a[2],b[2];
 if(!cell_ranges(P,box,a,b))return E_NORECOVERY;
 static thread_local int64_t cells[1<<16];int count=0;
 for(int64_t i=a[0];i<=b[0];i++)for(int64_t k=a[1];k<=b[1];k++){if(count>=(1<<16))return FALLBACK;cells[count++]=i*(P->n1-1)+k;}
 const double*src;int nc;rc=intersect(P,cells,count,&src,nc);if(rc)return rc;
 bool found=false;double bu=0,bl=0,bh=0;
 for(int x=0;x<nc;x++){
  double gl=pymax(lo,src[2*x]),gh=pymin(hi,src[2*x+1]);
  if(!(gl<=gh))continue;
  double c=pymin(gh,pymax(gl,proposal));
  if(!found||std::fabs(c-proposal)<std::fabs(bu-proposal)){bu=c;bl=gl;bh=gh;found=true;}
 }
 if(!found)return E_NORECOVERY;
 out[0]=bu;out[1]=bl;out[2]=bh;
 return 0;
}
#endif
#ifdef SHIELD_REACTOR
// ReactorAdapter._sensor_select, emulated (clarity/native_shield/reactor.py).
static inline D dabs(D a){return a.h<0.0||(a.h==0.0&&a.l<0.0)?dneg(a):a;}   // |.| is 1-Lipschitz
// a/b (b's sign proven): q1 = fl(a.h/b.h), the residual a - q1 b in double-double, q2 = residual/b.h.
NOINLINE static int ddiv(D a,D b,D&out){
 double bmin=dn(std::fabs(b.h)-add_up(std::fabs(b.l),b.e));
 if(!(bmin>0.0)||!dfinite(a)||!dfinite(b))return FALLBACK;
 double q1=a.h/b.h,p,e1;two_prod(q1,b.h,p,e1);
 double t1=(a.h-p)-e1,t2=t1+a.l,c=q1*b.l,t3=t2-c,q2=t3/b.h;          // a.h - p is exact (Sterbenz)
 two_sum(q1,q2,out.h,out.l);
 double E3=mul_up(UNIT,add_up(add_up(std::fabs(t1),std::fabs(t2)),add_up(std::fabs(c),std::fabs(t3))));
 double rnd=add_up(add_up(up(E3/bmin),up(mul_up(std::fabs(t3),std::fabs(b.l))/dn(bmin*std::fabs(b.h)))),mul_up(UNIT,std::fabs(q2)));
 double qm=add_up(dmag(out),rnd);
 double prop=up(add_up(a.e,mul_up(qm,b.e))/bmin);
 out.e=add_up(rnd,prop);
 if(std::fabs(p)<0x1p-900||(c!=0.0&&std::fabs(c)<0x1p-900))out.e=add_up(out.e,0x1p-890);
 return dfinite(out)?0:FALLBACK;
}
// exp(X): X = k ln2/64 + r, |r| <= EXP_R; exp(r) = P(r) + T(r): P the Taylor terms of degree <= NDD
// in D (Horner, so its rounding and r's error are tracked), T the terms NDD+1..NEXP in binary64
// (Horner at c = r.h, then times c^(NDD+1)) with the bound 32u |r|^(NDD+1)/(NDD+1)! for its rounding
// (Horner's gamma_2n, the three products and the coefficients' roundings, Higham 5.1), |r - c| times
// T's slope, and the remainder |r|^(NEXP+1)/(NEXP+1)! e^|r|; times 2^(j/64) (k = 64 m + j), times 2^m.
static const int NDD=5;
NOINLINE static int dexp(D x,D&out){
 if(!dfinite(x)||!(x.h>-600.0&&x.h<600.0))return FALLBACK;
 double kk=std::nearbyint(x.h*92.332482616893657);      // ~ 64/ln2: any whole k is valid
 D r=dsub(x,dmul(dexact(kk),L64));
 double rmax=add_up(dmag(r),r.e),dev=add_up(std::fabs(r.l),r.e);
 if(!(rmax<=EXP_R))return FALLBACK;
 D p=INVFACT[NDD];
 for(int n=NDD-1;n>=0;n--)p=dadd(dmul(p,r),INVFACT[n]);
 double c=r.h,t=INVFACT[NEXP].h;
 for(int n=NEXP-1;n>NDD;n--)t=t*c+INVFACT[n].h;
 double c2=c*c,c3=c2*c,c6=c3*c3;t=t*c6;                  // c^(NDD+1), NDD = 5
 double r6=mul_up(mul_up(mul_up(rmax,rmax),mul_up(rmax,rmax)),mul_up(rmax,rmax));
 double tail=mul_up(mul_up(32.0*UNIT,r6),INVFACT[NDD+1].h*(1.0+0x1p-40));
 double slope=mul_up(mul_up(mul_up(rmax,rmax),mul_up(rmax,rmax)),mul_up(rmax,mul_up(INVFACT[NDD].h,1.0+0x1p-40)));   // >= T'(x) = sum n x^(n-1)/n!
 tail=add_up(add_up(tail,mul_up(dev,mul_up(slope,1.1))),EXP_REM);
 p=dadd(p,D{t,0.0,tail});
 double j=kk-64.0*std::floor(kk/64.0);int m=(int)((kk-j)/64.0);
 D q=dmul(p,T64[(int)j]);
 out=D{std::ldexp(q.h,m),std::ldexp(q.l,m),std::ldexp(q.e,m)};
 if(!(std::fabs(out.h)>0x1p-900)||!dfinite(out))return FALLBACK;   // the scaling is exact above this
 return 0;
}
// Model.k: the reference's Arb endpoint of k0 exp(-Ea/T), T > 0.
static inline int rate(D T,D&k){
 if(le(T,DZERO)!=0)return FALLBACK;
 D q;int rc=ddiv(NEGEA,T,q);if(rc)return rc;
 D ex;rc=dexp(q,ex);if(rc)return rc;
 k=dmul(K0,ex);k.e=add_up(k.e,mul_up(ARB_REL,mul_up(2.0,dmag(k))));
 return 0;
}
// Model.f_box: f_i = base_i + c0_i C + c1_i T + c2_i u + c3_i r, r = k(T) C (iscale by the sign of c).
static int rf_box(const I*X,I u,I*F){
 D k0,k1;int rc=rate(X[1].lo,k0);if(rc)return rc;rc=rate(X[1].hi,k1);if(rc)return rc;
 I r=imul(I{k0,k1},X[0]);
 const I terms[4]={X[0],X[1],u,r};
 for(int i=0;i<2;i++){
  D lo=BASE[i],hi=BASE[i];
  for(int k=0;k<4;k++){
   int g=COSIGN[k][i];
   if(g==0)continue;                                                       // c = 0: iscale gives (0, 0)
   if(g==2){lo=dadd(lo,terms[k].lo);hi=dadd(hi,terms[k].hi);continue;}      // c = 1
   if(g==-2){lo=dadd(lo,dneg(terms[k].hi));hi=dadd(hi,dneg(terms[k].lo));continue;}   // c = -1
   D a=dmul(CO[k][i],terms[k].lo),b=dmul(CO[k][i],terms[k].hi);
   if(g>0){lo=dadd(lo,a);hi=dadd(hi,b);}else{lo=dadd(lo,b);hi=dadd(hi,a);}
  }
  F[i]=I{lo,hi};
 }
 return 0;
}
// _out: floor (ceil) to the 2^-64 grid, exactly, when the error bound proves it; the result is exact.
NOINLINE static int dgrid(D a,bool ceil_,D&out){
 if(!dfinite(a))return FALLBACK;
 double hs=a.h*0x1p64,ls=a.l*0x1p64,es=mul_up(a.e,0x1p64),g1,g2,flo,fhi;
 // the fraction (X 2^64 - G for the floor, G - X 2^64 for the ceil) is bounded by directed roundings
 if(std::floor(hs)==hs){                       // hs whole: the fraction is ls's
  g1=hs;g2=ceil_?std::ceil(ls):std::floor(ls);
  flo=ceil_?dn(g2-ls):dn(ls-g2);fhi=ceil_?up(g2-ls):up(ls-g2);
 }else{                                        // |ls| <= ulp(hs)/2 < the distance from hs to a whole number
  g1=ceil_?std::ceil(hs):std::floor(hs);g2=0.0;
  double fl=ceil_?dn(g1-hs):dn(hs-g1),fh=ceil_?up(g1-hs):up(hs-g1);
  flo=ceil_?dn(fl-ls):dn(fl+ls);fhi=ceil_?up(fh-ls):up(fh+ls);
 }
 if(!(flo>=es)||!(add_up(fhi,es)<1.0))return FALLBACK;
 two_sum(g1,g2,out.h,out.l);out.h*=0x1p-64;out.l*=0x1p-64;out.e=0.0;
 if(!(std::fabs(out.h)>0x1p-900)&&out.h!=0.0)return FALLBACK;
 return 0;
}
static inline int dout(D lo,D hi,I&out){int rc=dgrid(lo,false,out.lo);if(rc)return rc;return dgrid(hi,true,out.hi);}
// Band._temperature: the reading's SysML error bound (plain, or with a calibration offset).
static inline I reading(double y,int j){
 D half=BKIND[j]?dadd(OA1[j],dmul(OA2[j],dabs(dsub(dexact(y),OREF[j])))):HALF[j];
 return I{dsub(dexact(y),half),dadd(dexact(y),half)};
}
// Band.hold_end / Invariant.hold: the hold's Picard pieces from box, the input u held; with z, each
// piece also carries the observer's invariant interval (Invariant.piece).
static int hold(const I*box,I u,D*zin,I*end){
 for(int pi=0;pi<3;pi++){
  int n=1<<(2*pi);D h=dscale(HOLD,1.0/n);
  I start[2]={box[0],box[1]};I z;if(zin){z=I{zin[0],zin[1]};}
  bool ok=true;
  for(int k=0;k<n;k++){
   I Y[2],F[2];int rc=picard(start,u,h,Y,rf_box,false,F);
   if(rc==RAISE){ok=false;break;}
   if(rc)return rc;
   if(zin){   // piece(z, Y[1], u, h)
    D g0=dmul(GT,Y[1].lo),g1=dmul(GT,Y[1].hi),base=dadd(G0,dmul(GU,u.lo));
    D d0=dadd(base,dminpy(g0,g1)),d1=dadd(base,dmaxpy(g0,g1));
    D v0=dadd(dmul(EPS[pi],z.lo),dmul(PHI[pi],d0)),v1=dadd(dmul(EPS[pi],z.hi),dmul(PHI[pi],d1));
    v0.e=add_up(v0.e,mul_up(ARB128_REL,add_up(mul_up(dmag(EPS[pi]),dmag(z.lo)),mul_up(dmag(PHI[pi]),dmag(d0)))));
    v1.e=add_up(v1.e,mul_up(ARB128_REL,add_up(mul_up(dmag(EPS[pi]),dmag(z.hi)),mul_up(dmag(PHI[pi]),dmag(d1)))));
    rc=dout(v0,v1,z);if(rc)return rc;
   }
   for(int i=0;i<2;i++){
    rc=dout(dmaxpy(dadd(start[i].lo,dmul(h,F[i].lo)),Y[i].lo),dminpy(dadd(start[i].hi,dmul(h,F[i].hi)),Y[i].hi),start[i]);
    if(rc)return rc;
   }
  }
  if(!ok)continue;
  if(zin){end[0]=z;}else{end[0]=start[0];end[1]=start[1];}
  return 0;
 }
 return RAISE;
}
// The exact sign of a sum of doubles (Grow-Expansion).
static inline int xsign(const double*t,int n){double e[16];int m=0;for(int k=0;k<n;k++)m=grow(e,m,t[k]);return m==0?0:e[m-1]>0.0?1:-1;}
struct X2{double h,l;};   // an exact double-double value h + l
static inline int xcmp(X2 a,X2 b){double t[4]={a.h,a.l,-b.h,-b.l};return xsign(t,4);}
static inline X2 xmaxpy(X2 a,X2 b){return xcmp(b,a)>0?b:a;}
static inline X2 xminpy(X2 a,X2 b){return xcmp(b,a)<0?b:a;}
struct RState{D Z[NOBS][2];int valid[NOBS];};
extern "C" void reactor_load(Ctx*c,const double*z,const int*valid){
 if(!c->state)c->state=new RState();
 RState*s=(RState*)c->state;
 for(int n=0;n<NOBS;n++){s->valid[n]=valid[n];for(int k=0;k<2;k++)s->Z[n][k]=D{z[6*n+3*k],z[6*n+3*k+1],z[6*n+3*k+2]};}
}
extern "C" void reactor_state(Ctx*c,double*z,int*valid){
 RState*s=(RState*)c->state;
 for(int n=0;n<NOBS;n++){valid[n]=s->valid[n];for(int k=0;k<2;k++){z[6*n+3*k]=s->Z[n][k].h;z[6*n+3*k+1]=s->Z[n][k].l;z[6*n+3*k+2]=s->Z[n][k].e;}}
}
// out: the coolant, then the shield box (C lo, C hi, T lo, T hi).
extern "C" int reactor_decide(Ctx*ctx,const double*y,double previous,double command,double*out){
 RState*s=(RState*)ctx->state;
 if(!s||!std::isfinite(previous)||!std::isfinite(command))return FALLBACK;
 for(int j=0;j<3;j++)if(!std::isfinite(y[j]))return FALLBACK;
 // Band.observe: each observer's state box (C from its invariant interval, T from its reading)
 I boxes[NOBS][2];bool bvalid[NOBS];
 for(int n=0;n<NOBS;n++){
  bvalid[n]=s->valid[n]!=0;if(!bvalid[n])continue;
  I T=reading(y[COLS[n]],COLS[n]);
  int rc=dout(dmul(dsub(s->Z[n][0],T.hi),INVLAM),dmul(dsub(s->Z[n][1],T.lo),INVLAM),boxes[n][0]);if(rc)return rc;
  boxes[n][1]=T;
 }
 // Band.state_box
 D lo[2],hi[2];bool has[2]={false,false};
 for(int j=0;j<3;j++){
  I v=reading(y[j],j);int r=ROWS[j];
  lo[r]=has[r]?dmaxpy(lo[r],v.lo):v.lo;hi[r]=has[r]?dminpy(hi[r],v.hi):v.hi;has[r]=true;
 }
 bool all=NOBS>0;for(int n=0;n<NOBS;n++)all&=bvalid[n];
 if(all){
  D m=boxes[0][0].lo,M=boxes[0][0].hi;
  for(int n=1;n<NOBS;n++){m=dminpy(m,boxes[n][0].lo);M=dmaxpy(M,boxes[n][0].hi);}
  lo[0]=dmaxpy(lo[0],m);hi[0]=dminpy(hi[0],M);
 }
 {int bad=0,und=0;for(int r=0;r<2;r++){int c=dcmp(lo[r],hi[r]);if(c==1)bad=1;else if(c==0)und=1;}
  if(bad)return E_INCONSISTENT;if(und)return FALLBACK;}
 // Band.hold_end over the hold just executed, then Band.advance
 I u{dexact(previous),dexact(previous)};
 I measured[2]={{lo[0],hi[0]},{lo[1],hi[1]}},cbox[2];
 int rc=hold(measured,u,nullptr,cbox);
 if(rc==RAISE)return E_PICARD;
 if(rc)return rc;
 D Z[NOBS][2];int valid[NOBS];
 for(int n=0;n<NOBS;n++){
  valid[n]=0;if(!s->valid[n]||!bvalid[n])continue;
  I z;rc=hold(boxes[n],u,s->Z[n],&z);
  if(rc==RAISE)continue;
  if(rc)return rc;
  Z[n][0]=z.lo;Z[n][1]=z.hi;valid[n]=1;
 }
 bool band=NOBS>0;for(int n=0;n<NOBS;n++)band&=valid[n]!=0;
 D blo=DZERO,bhi=DZERO;
 if(band){blo=Z[0][0];bhi=Z[0][1];for(int n=1;n<NOBS;n++){blo=dminpy(blo,Z[n][0]);bhi=dmaxpy(bhi,Z[n][1]);}}
 // the box in binary64, outward (the hold's ends are exact grid values: their nearest doubles are h)
 double box[4]={pymax(std::nextafter(cbox[0].lo.h,-INFINITY),0.0),std::nextafter(cbox[0].hi.h,INFINITY),
                std::nextafter(cbox[1].lo.h,-INFINITY),std::nextafter(cbox[1].hi.h,INFINITY)};
 for(int k=0;k<4;k++)out[1+k]=box[k];
 auto commit=[&](){for(int n=0;n<NOBS;n++){s->valid[n]=valid[n];if(valid[n]){s->Z[n][0]=Z[n][0];s->Z[n][1]=Z[n][1];}}};
 double mid[2]={(box[0]+box[1])/2,(box[2]+box[3])/2};
 // FirstOrderReactor.pieces: the SysML coolant range and slew window (exact double-doubles)
 X2 dlo,dhi;two_sum(previous,-CSLEW,dlo.h,dlo.l);two_sum(previous,CSLEW,dhi.h,dhi.l);
 dlo=xmaxpy(X2{CMIN,0.0},dlo);dhi=xminpy(X2{CMAX,0.0},dhi);
 if(xcmp(dlo,dhi)>0){commit();return E_SLEW;}
 double v[2];rc=ctx->lookup(ctx->table,mid,box,v);
 if(rc){commit();return E_NOACTION;}
 double tl=pymax(v[0],dlo.h),th=pymin(v[1],dhi.h);   // float(lo), float(hi): the nearest doubles
 if(tl>th){commit();return E_NOACTION;}
 X2 a=xmaxpy(dlo,X2{tl,0.0}),b=xminpy(dhi,X2{th,0.0});
 // _ReactorRecoveryPieces.admitted with the band cut
 const Pieces*P=(const Pieces*)ctx->extra;int64_t ca[2],cb[2];
 if(!cell_ranges(P,box,ca,cb)){commit();return E_NOACTION;}
 static thread_local int64_t cells[1<<16];int count=0;
 for(int64_t i=ca[0];i<=cb[0];i++)for(int64_t k=ca[1];k<=cb[1];k++){
  if(band){
   D top=dadd(dexact(P->e1[k+1]),dmul(LAM,dexact(P->e0[i+1]))),bot=dadd(dexact(P->e1[k]),dmul(LAM,dexact(P->e0[i])));
   int t1=le(blo,top),t2=le(bot,bhi),keep=kand(t1,t2);
   if(keep<0)return FALLBACK;
   if(!keep)continue;
  }
  if(count>=(1<<16))return FALLBACK;
  cells[count++]=i*(P->n1-1)+k;
 }
 if(!count){commit();return E_NOACTION;}
 const double*src;int nc;rc=intersect(P,cells,count,&src,nc);
 if(rc==E_NORECOVERY){commit();return E_NOACTION;}
 if(rc)return rc;
 // the admitted pieces (exact), widest first (a stable sort by l - h), then the nearest coolant
 static thread_local X2 pl[PMAX],ph[PMAX];int np=0;
 for(int x=0;x<nc;x++){
  X2 l=xmaxpy(a,X2{src[2*x],0.0}),h=xminpy(b,X2{src[2*x+1],0.0});
  if(xcmp(l,h)<=0){pl[np]=l;ph[np]=h;np++;}
 }
 for(int i=1;i<np;i++){
  X2 l=pl[i],h=ph[i];int j=i;
  while(j>0){double t[8]={l.h,l.l,-h.h,-h.l,-pl[j-1].h,-pl[j-1].l,ph[j-1].h,ph[j-1].l};if(xsign(t,8)<0){pl[j]=pl[j-1];ph[j]=ph[j-1];j--;}else break;}
  pl[j]=l;ph[j]=h;
 }
 bool found=false;double best=0.0;
 for(int i=0;i<np;i++){
  double fa=pl[i].l>0.0?std::nextafter(pl[i].h,INFINITY):pl[i].h,fb=ph[i].l<0.0?std::nextafter(ph[i].h,-INFINITY):ph[i].h;
  if(fa<=fb){double uu=pymin(pymax(command,fa),fb);if(!found||std::fabs(uu-command)<std::fabs(best-command)){best=uu;found=true;}}
 }
 commit();
 if(!found)return E_NOACTION;
 out[0]=best;
 return 0;
}
#endif
