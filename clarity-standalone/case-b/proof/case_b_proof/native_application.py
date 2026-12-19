"""The native protected decision of the linear models (clarity/native_step) in the combined proof.

ProtectedExecution's Python methods stay the reference that the other bindings check. An owner
whose records core.h covers is adopted in ProtectedExecution.__init__ (clarity.native_step.adopt)
and runs NativeExecution.step: core.h's step_begin and step_finish around the controller proposal,
then SourceModelIO.commit. This module binds that decision as the Python one is bound:
- check_core: core.h is pinned by token (CORE below is the reviewed text), as
  hold_application.bind_native pins lookup.cpp; step_begin and step_finish are parsed into the
  event order that runtime_order.NativeControlSlice model-checks;
- check_gate: the generated dispatch gate (generate.gate_source) is parsed back and compared with
  kf_protocol.rules, its stored types with kf_protocol.STATE_TYPES, and core.h's evidence with
  DispatchGate.event, DispatchGate.observe/.certify and ProtectedExecution._commit;
- check_actuators: the generated SysML actuator (generate.actuator_source) is checked statement by
  statement against each model's SysML actuator program, in the evaluation order of
  linear_contract._evaluate (eager operands, lazy conditionals, a guard selects only when True);
- check_generator: generate.py's derivation of every constant is pinned by AST, with the
  direction of each rounding (budgets, allowances, threshold and drift down; gamma, the score
  and gain magnitudes and every coefficient error up); the shared selector matrix is checked to be
  the selector nodes' exact affine form (linear_check.LinearForm);
- check_dispatch: the dispatch, the adoption and the native step's data flow are pinned by AST.
The numerical lemmas the pinned bodies rely on are LEMMAS: literature results in the declared
numerical trusted boundary, as the Python path's binary64 and Arb primitives are."""
import ast
import hashlib
import re
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import require
from .runtime_equations import EquationBinding, canonical
from .backend_bindings import return_value
from .hold_application import cpp_body, tokens

CORE_PATH = 'clarity/native_step/core.h'
GENERATE = 'clarity/native_step/generate.py'
NATIVE = 'clarity/native_step/__init__.py'
RUNTIME = 'clarity/verification/kf_checked_runtime.py'
PROTOCOL = 'clarity/verification/kf_protocol.py'
DEVICES = tuple(__import__('clarity.methods', fromlist=['linear_models']).linear_models())   # the models with affine SysML rates

LEMMAS = {
    'two-sum': "Knuth's TwoSum: s+e = a+b exactly for binary64 a, b when no operation overflows.",
    'two-product': "Dekker's TwoProduct (Veltkamp split by 2^27+1): p+e = a*b exactly when |a*b| >= 2^-900 and "
                   "|a|, |b| < 2^995; otherwise |a*b-(p+e)| <= 5*2^-1074 < 2^-890, the allowance affine() adds.",
    'compensated-affine': 'Ogita, Rump and Oishi (2005), Dot2 on n terms: |sum q_k - s| <= gamma_n sum(|q_k|+|e_k|) '
                          '(recursive summation, Higham 2002 Lemma 3.1, with the rounding of each q_k+e_k: '
                          'gamma_{n-1}(1+u)+u = nu/(1-(n-1)u) <= gamma_n); the coefficient errors add sum d_k |y_k|.',
    'running-error': 'Higham (2002) section 3.1: the computed recursive dot product differs from the exact one by at most '
                     'sum (u|c_k y_k| + eta) + sum (u|s_k| + eta), eta = 2^-1074, |s_k| at most the accumulated term '
                     'magnitudes plus the error so far.',
    'successor': 'For a round-to-nearest result r of x, x <= up(r), the next binary64 value above r (r itself for +inf); '
                 'every check is written !(bound <= budget), so a NaN bound rejects.',
    'outward-box': 'two_sum(c,-r) = a+e exactly; the largest binary64 value <= c-r is a, or its predecessor when e < 0 '
                   '(a is the nearest value); symmetrically for c+r (TaylorBoxSelector._box: downward, upward).',
    'nearest': 'If |x-r| < half the smaller gap around r, r is the nearest binary64 value of x (diagnostic counter only).',
}

# The reviewed core.h (comments are not compared; tokens are).
CORE = r'''// The native protected decision of a linear Case B model (clarity/native_step/__init__.py).
// Fixed text: generate.py writes the model's constants, its gate rules (kf_protocol.rules),
// its SysML actuator program and the rejection codes, then includes this file. Compiled with
// clarity/taylor_lookup/common.NATIVE_FLAGS (-ffp-contract=off -fno-fast-math): every
// operation below is one IEEE binary64 (or binary32 in the network) round-to-nearest operation,
// in the written order. case-b/proof/case_b_proof/native_application.py checks these bodies.
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

typedef int (*lookup_function)(void*,const double*,const double*,double*);
constexpr int64_t HR=64;   // the input-history ring; generate.py requires delay_steps+3 <= HR

// The owner's whole protected state. Every field is 8 bytes and the memory is the Python owner's
// (a NumPy array in its __dict__), so every copy of the owner (fork, branch, snapshot) copies it;
// the Python owner reads its fields as views (step_layout). in_*: the reported packet of one
// decision, written by the owner before step_begin. pending: the authorized command was
// delivered; its execute update (fold) is applied before anything else reads or writes the state.
struct State{
 lookup_function lookup;void*table;
 int64_t in_epoch,in_count,in_has_u;double in_u,in_values[F];
 double est[N],jprev[F],observer_input,held_input,cusum,energy,max_cusum;
 double center[SD],lo,hi,proposal,action,actual;
 int64_t facts[3],alarm,est_set,jprev_set,cusum_set,energy_set,binding_ok,obs_pending,pending,intv_delta;
 int64_t packet_epoch,epoch,unverified,checks,dispatches,interventions,refusals;
 int64_t hist_lo,commits;double hist[HR];
 Gate gate,after;
};
#define STATE_FIELDS(X) X(lookup) X(table) X(in_epoch) X(in_count) X(in_has_u) X(in_u) X(in_values) X(est) X(jprev) \
 X(observer_input) X(held_input) X(cusum) X(energy) X(max_cusum) X(center) X(lo) X(hi) X(proposal) X(action) X(actual) \
 X(facts) X(alarm) X(est_set) X(jprev_set) X(cusum_set) X(energy_set) X(binding_ok) X(obs_pending) X(pending) X(intv_delta) \
 X(packet_epoch) X(epoch) X(unverified) X(checks) X(dispatches) X(interventions) X(refusals) X(hist_lo) X(commits) X(hist) \
 X(gate) X(after)

// Error-free transformations: Knuth's TwoSum (s+e = a+b exactly) and Dekker's TwoProduct
// (p+e = a*b exactly when |a*b| >= 2^-900 and |a|,|b| < 2^995).
static inline void two_sum(double a,double b,double&s,double&e){s=a+b;double z=s-a;e=(a-(s-z))+(b-z);}
static inline void split(double a,double&h,double&l){double c=134217729.0*a;h=c-(c-a);l=a-h;}
static inline void two_prod(double a,double b,double&p,double&e){p=a*b;double ah,al,bh,bl;split(a,ah,al);split(b,bh,bl);e=((ah*bh-p)+ah*bl+al*bh)+al*bl;}
// Upward rounding: x is a round-to-nearest result; the exact value is at most the next double.
static inline double up(double x){
 if(x>=0.0&&x<INFINITY){uint64_t b;std::memcpy(&b,&x,8);if(b>>63)b=0;b+=1;std::memcpy(&x,&b,8);return x;}
 if(x<0.0)return std::nextafter(x,INFINITY);
 return x;
}
static inline double add_up(double a,double b){return up(a+b);}
static inline double mul_up(double a,double b){return up(a*b);}

// Compensated affine form (Ogita-Rump-Oishi Dot2). The exact value is X = q0 + sum q[k] y[k],
// c the nearest doubles of q, d >= |q - c|. On return |X - (p + s)| <= bound.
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
// Half the smaller gap around |r| (diagnostic only: a smaller rounding error proves r is the
// nearest double of the exact value).
static inline double half_gap(double r){double a=std::fabs(r);return std::fmin(std::nextafter(a,INFINITY)-a,a-std::nextafter(a,-INFINITY))*0.5;}

// The KF point prediction: clarity/verification/linear_kf.point_map in its operation order, and
// the running error bound of that order (kf_endpoint.dot_rounding at the actual magnitudes)
// plus the coefficient rounding; the bound must be within the bundle's prediction budget.
static int predict(const double*x,double u,double*out){
 for(int i=0;i<N;i++){double v=0.0;for(int j=0;j<N;j++)v+=PA[i][j]*x[j];v+=PB[i]*u;v+=PO[i];out[i]=v;}
 for(int i=0;i<N;i++)if(!std::isfinite(out[i]))return E_POINT;
 for(int i=0;i<N;i++){
  double total=0.0,err=0.0,coef=0.0;
  for(int j=0;j<N+2;j++){
   double c=j<N?PA[i][j]:j==N?PB[i]:PO[i],d=j<N?PDA[i][j]:j==N?PDB[i]:PDO[i],y=j<N?x[j]:j==N?u:1.0;
   double term=mul_up(std::fabs(c),std::fabs(y));
   err=add_up(err,add_up(mul_up(UNIT,term),ETA));
   total=add_up(total,term);
   err=add_up(err,add_up(mul_up(UNIT,add_up(total,err)),ETA));
   coef=add_up(coef,mul_up(d,std::fabs(y)));
  }
  if(!(add_up(err,coef)<=PBUD[i]))return E_PREDICTION;
 }
 return 0;
}

// One protected observation: prediction, selected residual, joint support test, an upper bound
// of the innovation score, CUSUM upper bound, correction. State changes as the Python
// ProtectedExecution._observe: the CUSUM before its alarm test, the estimate after its check.
static int filter_observe(State*s,const double*v,double uobs){
 for(int k=0;k<F;k++)if(!std::isfinite(v[k]))return E_INVALID;
 double p[N];int rc=predict(s->est,s->observer_input,p);if(rc)return rc;
 double y[F+N+1];for(int k=0;k<F;k++)y[k]=v[k];for(int j=0;j<N;j++)y[F+j]=p[j];y[F+N]=uobs;
 double rh[M],rl[M],rb[M];
 for(int i=0;i<M;i++)affine(F+N+1,RC[i],RD[i],y,RC0[i],RD0[i],rh[i],rl[i],rb[i]);
 bool outside=false;
 double ys[2*F+1];for(int k=0;k<F;k++){ys[k]=v[k];ys[F+k]=s->jprev[k];}ys[2*F]=uobs;
 for(int k=0;k<NS;k++){
  double a,b,e;affine(2*F+1,SC[k],SDL[k],ys,SC0[k],SD0[k],a,b,e);
  if(!(add_up(add_up(std::fabs(a),std::fabs(b)),e)<=SA[k]))outside=true;
 }
 double energy=INFINITY;
 if(!outside){
  double r[M],w[M],rho[M],g[M];
  for(int i=0;i<M;i++){double t;two_sum(rh[i],rl[i],r[i],t);w[i]=std::fabs(r[i]);rho[i]=add_up(std::fabs(t),rb[i]);}
  for(int i=0;i<M;i++){double a=0.0;for(int j=0;j<M;j++)a+=SM[i][j]*r[j];g[i]=a;}
  double e=0.0;for(int i=0;i<M;i++)e+=r[i]*g[i];
  double a1=0.0,a2=0.0,a3=0.0,sw=0.0;
  for(int i=0;i<M;i++){
   a1=add_up(a1,mul_up(w[i],std::fabs(g[i])));sw=add_up(sw,w[i]);
   for(int j=0;j<M;j++){
    a2=add_up(a2,mul_up(mul_up(w[i],SP[i][j]),w[j]));
    a3=add_up(a3,mul_up(mul_up(rho[i],SN[i][j]),add_up(add_up(w[j],w[j]),rho[j])));
   }
  }
  energy=up(e+add_up(add_up(add_up(mul_up(GM,a1),a2),a3),mul_up(UNDER_M,add_up(1.0,sw))));
  if(std::isnan(energy))energy=INFINITY;
 }
 double updated=INFINITY;
 if(energy<INFINITY){double c=up(add_up(s->cusum,energy)-DRIFT);if(!std::isnan(c))updated=c>0.0?c:0.0;}
 s->energy=energy;s->cusum=updated;
 if(!(updated<=THR)){s->alarm=true;return E_ALARM;}
 double est[N];
 for(int i=0;i<N;i++){
  double c[1+2*M],d[1+2*M],z[1+2*M];c[0]=1.0;d[0]=0.0;z[0]=p[i];
  for(int j=0;j<M;j++){c[1+j]=c[1+M+j]=KC[i][j];d[1+j]=d[1+M+j]=KD[i][j];z[1+j]=rh[j];z[1+M+j]=rl[j];}
  double a,b,e,t;affine(1+2*M,c,d,z,0.0,0.0,a,b,e);two_sum(a,b,est[i],t);
  double bound=add_up(std::fabs(t),e);for(int j=0;j<M;j++)bound=add_up(bound,mul_up(KN[i][j],rb[j]));
  if(!(add_up(std::fabs(t),e)<half_gap(est[i])))s->unverified++;
  if(!(bound<=CBUD[i]))return E_CORRECTION;
 }
 for(int i=0;i<N;i++)s->est[i]=est[i];
 for(int k=0;k<F;k++)s->jprev[k]=v[k];
 s->checks++;
 return 0;
}

// The decision centre: the pending held-input predictions (linear_live.decision_state), then the
// physical coordinates inverse*(value - offset) to the nearest double with its checked error.
static int decision_center(State*s,const double*pending,int count){
 double v[N];for(int i=0;i<N;i++)v[i]=s->est[i];
 for(int k=0;k<count;k++){double q[N];int rc=predict(v,pending[k],q);if(rc)return rc;for(int i=0;i<N;i++)v[i]=q[i];}
 double physical[N],bound[N];
 for(int i=0;i<N;i++){
  double a,b,e,t;affine(N,CC[i],CD[i],v,CC0[i],CD0[i],a,b,e);two_sum(a,b,physical[i],t);
  bound[i]=add_up(std::fabs(t),e);
  if(!(bound[i]<half_gap(physical[i])))s->unverified++;
 }
 for(int i=0;i<N;i++)if(!std::isfinite(physical[i]))return E_OVERFLOW;
 for(int i=0;i<N;i++)if(!(bound[i]<=ABUD))return E_CENTER;
 for(int j=0;j<SD;j++)s->center[j]=physical[INDICES[j]];
 return 0;
}

// The table shield on the uncertainty box: centre -+ radius rounded outward
// (taylor_box.TaylorBoxSelector._box), lookup.cpp's box evaluation through its own library.
static int shield_interval(State*s,double&lo,double&hi){
 double box[2*SD];
 for(int j=0;j<SD;j++){
  double a,e;two_sum(s->center[j],-RADIUS[j],a,e);if(e<0.0)a=std::nextafter(a,-INFINITY);
  double b,f;two_sum(s->center[j],RADIUS[j],b,f);if(f>0.0)b=std::nextafter(b,INFINITY);
  if(std::isnan(a)||std::isnan(b))return E_OVERFLOW;
  box[2*j]=a;box[2*j+1]=b;
 }
 for(int j=0;j<2*SD;j++)if(!std::isfinite(box[j]))return E_BOX;
 double out[2];int rc=s->lookup(s->table,s->center,box,out);
 if(rc)return rc==1?E_NOACTION:E_DOMAIN;
 lo=out[0];hi=out[1];if(lo>hi)return E_EMPTYLOOKUP;
 lo=-VLIM>lo?-VLIM:lo;hi=VLIM<hi?VLIM:hi;
 if(lo>hi)return E_EMPTY;
 return 0;
}

// linear_binding.ShieldBinding.command: the proposal clamped to the command domain, else the
// bisection over the SysML actuator for the command whose executed input is nearest the target.
static int command_search(double proposal,double lo,double hi,double&command){
 double x=proposal>CMDLO?proposal:CMDLO;x=x<CMDHI?x:CMDHI;
 double actual;int rc=actuator(x,actual);if(rc)return rc;
 if(lo<=actual&&actual<=hi){command=x;return 0;}
 double target=actual>lo?actual:lo;target=target<hi?target:hi;
 double left=CMDLO,right=CMDHI,fl,fr;rc=actuator(left,fl);if(rc)return rc;rc=actuator(right,fr);if(rc)return rc;
 if(!((fl<fr?fl:fr)<=target&&target<=(fr>fl?fr:fl)))return E_REALIZE;
 bool increasing=fl<=fr,found=false;double bestd=0.0,bestc=0.0;
 auto feasible=[&](double d,double c){if(!found||d<bestd||(d==bestd&&c<bestc)){bestd=d;bestc=c;found=true;}};
 if(lo<=fl&&fl<=hi)feasible(std::fabs(fl-target),left);
 if(lo<=fr&&fr<=hi)feasible(std::fabs(fr-target),right);
 for(int k=0;k<128;k++){
  double mid=left+(right-left)/2;
  if(mid==left||mid==right)break;
  double value;rc=actuator(mid,value);if(rc)return rc;
  if(lo<=value&&value<=hi)feasible(std::fabs(value-target),mid);
  if(value==target){command=mid;return 0;}
  if((value<target)==increasing)left=mid;else right=mid;
 }
 for(double c:{left,right}){double value;rc=actuator(c,value);if(rc)return rc;if(lo<=value&&value<=hi)feasible(std::fabs(value-target),c);}
 if(found){command=bestc;return 0;}
 return E_NOCOMMAND;
}

// taylor_box.TaylorBoxSelector.select.
static int shield_select(State*s,double proposal){
 if(!std::isfinite(proposal))return E_PROPOSAL;
 double lo,hi;int rc=shield_interval(s,lo,hi);if(rc)return rc;
 double command;rc=command_search(proposal,lo,hi,command);if(rc)return rc;
 double actual;rc=actuator(command,actual);if(rc)return rc;
 if(!(lo<=actual&&actual<=hi))return E_OUTSIDE;
 s->lo=lo;s->hi=hi;s->action=command;
 return 0;
}

// kf_checked_runtime.SourceModelIO.preview: the SysML actuator on the checked command.
static int actuator_preview(State*s){
 if(!std::isfinite(s->action))return E_ACTION;
 return actuator(s->action,s->actual);
}

// taylor_box.TaylorBoxSelector.facts on the executed input; the interval is the one select used
// (the same lookup of the same centre and radius).
static int shield_facts(State*s){
 bool actuator_ok=std::fabs(s->actual)<=IBD;
 bool ok=s->lo<=s->actual&&s->actual<=s->hi;
 s->facts[0]=ok&&actuator_ok;s->facts[1]=actuator_ok;s->facts[2]=ok;
 return 0;
}

static inline uint64_t token(double x){uint64_t b;std::memcpy(&b,&x,8);return b;}
// kf_protocol.DispatchGate.event defaults.
static Evidence evidence_defaults(bool binding_ok){
 Evidence e;e.bundle_ok=true;e.initialization_ok=false;e.binding_ok=binding_ok;e.alarm=true;e.packet_epoch=-1;e.check_epoch=-1;
 e.shield_ok=false;e.candidate_action=0;e.action_finite=true;e.dispatch_epoch=-1;e.delivered_action=0;
 e.endpoint_ok=false;e.actuator_ok=false;e.enclosure_ok=false;return e;
}
// kf_protocol.DispatchGate.observe and .certify (the event's binding_ok: the owner's binding is the gate's).
static bool gate_observe(State*s){
 Evidence e=evidence_defaults(s->binding_ok!=0);e.packet_epoch=s->epoch;e.alarm=s->alarm!=0;
 s->gate=transition_observe(s->gate,e).state;
 return s->gate.phase==PHASE_observed;
}
static bool gate_certify(State*s){
 Evidence e=evidence_defaults(s->binding_ok!=0);e.check_epoch=s->epoch;e.candidate_action=token(s->action);e.shield_ok=true;
 e.endpoint_ok=s->facts[0]!=0;e.actuator_ok=s->facts[1]!=0;e.enclosure_ok=s->facts[2]!=0;
 s->gate=transition_certify(s->gate,e).state;
 return s->gate.phase==PHASE_checked;
}
// The commit's execute evidence (kf_checked_runtime.ProtectedExecution._commit): every field
// false or 0, then the binding, a finite action, the dispatch epoch and the command token.
static bool gate_authorize(State*s){
 Evidence e;e.bundle_ok=false;e.initialization_ok=false;e.binding_ok=false;e.alarm=false;e.packet_epoch=0;e.check_epoch=0;
 e.shield_ok=false;e.candidate_action=0;e.action_finite=false;e.dispatch_epoch=0;e.delivered_action=0;
 e.endpoint_ok=false;e.actuator_ok=false;e.enclosure_ok=false;
 e.binding_ok=true;e.action_finite=true;e.dispatch_epoch=s->epoch;e.delivered_action=token(s->action);
 Transition t=transition_execute(s->gate,e);s->after=t.state;
 return t.authorized;
}

// After the source commit delivered the authorized command (the owner sets pending): the gate's
// execute update, the held input, the source input history (SourceModelIO.commit records the
// executed input at the next physical epoch), the observer input of the next packet (read from
// that history by step_begin) and the dispatch counters (ProtectedExecution._commit and step).
static void fold(State*s){
 if(!s->pending)return;
 s->pending=0;s->gate=s->after;s->held_input=s->actual;
 s->commits=s->commits+1;s->hist[s->commits&(HR-1)]=s->actual;s->obs_pending=1;
 s->dispatches=s->dispatches+1;s->interventions=s->interventions+s->intv_delta;
}

#define STEP(call) {int rc_=(call);if(rc_)return rc_;}
#define REQUIRE(condition,code) {if(!(condition))return code;}

// The protected observation of the reported packet and its decision centre (ProtectedExecution.step
// up to the proposal): the source history (SourceModelIO.commit drops the epochs before the new
// packet's previous one), the observer input of the packet, the epoch and packet checks, the
// filter and detector, the CUSUM telemetry, the gate's observe event and the decision centre.
extern "C" int step_begin(State*s){
 fold(s);
 if(s->hist_lo<s->in_epoch-1)s->hist_lo=s->in_epoch-1;
 if(s->obs_pending){
  REQUIRE(s->hist_lo<=s->in_epoch&&s->in_epoch<=s->commits,E_HISTORY);
  s->observer_input=s->hist[s->in_epoch&(HR-1)];s->obs_pending=0;
 }
 REQUIRE(s->in_epoch==s->packet_epoch+1,E_STALE);
 REQUIRE(s->in_count==F,E_INVALID);
 int rc=filter_observe(s,s->in_values,s->in_has_u?s->in_u:s->observer_input);
 if(!rc||rc==E_ALARM||rc==E_CORRECTION){
  s->energy_set=1;if(s->cusum!=0.0)s->cusum_set=1;
  if(s->cusum>s->max_cusum)s->max_cusum=s->cusum<DBL_MAX?s->cusum:DBL_MAX;
 }
 if(rc)return rc;
 s->packet_epoch=s->in_epoch;
 s->epoch=s->gate.step+1;
 REQUIRE(gate_observe(s),E_ACCEPT);
 double pending[HR];int count=0;
 for(int64_t e=s->packet_epoch+1;e<=s->commits;e++){REQUIRE(s->hist_lo<=e&&count<HR,E_HISTORY);pending[count]=s->hist[e&(HR-1)];count++;}
 STEP(decision_center(s,pending,count));
 return 0;
}

// The shield, the actuator preview, the facts, the certified gate and the commit authorization
// (ProtectedExecution.step from the proposal and ProtectedExecution._commit up to the plant).
extern "C" int step_finish(State*s,double proposal){
 s->proposal=proposal;
 STEP(shield_select(s,proposal));
 STEP(actuator_preview(s));
 STEP(shield_facts(s));
 REQUIRE(s->facts[0]&&s->facts[1]&&s->facts[2],E_FACTS);
 REQUIRE(gate_certify(s),E_CERTIFY);
 REQUIRE(gate_authorize(s),E_AUTHORIZE);
 REQUIRE(s->commits+1-s->hist_lo<HR,E_HISTORY);
 s->intv_delta=std::fabs(s->action-proposal)>1e-7;
 return 0;
}

// A rejected attempt (the step's exception boundary): a delivered command's update first, then
// the halted gate and the refusal count.
extern "C" void step_halt(State*s){fold(s);s->gate.phase=PHASE_halted;s->refusals=s->refusals+1;}
extern "C" void step_fold(State*s){fold(s);}

// The layout the Python owner views: the field names and their offsets in 8-byte words.
#define FIELD_OFFSET(name) (int64_t)(offsetof(State,name)/8),
#define FIELD_NAME(name) #name " "
extern "C" const char*step_fields(){return STATE_FIELDS(FIELD_NAME);}
extern "C" int64_t step_layout(int64_t*out){
 static_assert(sizeof(Gate)%8==0&&sizeof(State)%8==0&&alignof(State)==8,"8-byte fields");
 const int64_t offsets[]={STATE_FIELDS(FIELD_OFFSET)};std::memcpy(out,offsets,sizeof(offsets));
 return (int64_t)sizeof(State);
}
extern "C" int step_actuator(double proposal,double*out){return actuator(proposal,*out);}

#include "policy.h"'''

# The decision functions; each body is compared on its own so a change names the function.
SIGNATURES = (
    'struct State{', 'static inline void two_sum(', 'static inline void split(', 'static inline void two_prod(',
    'static inline double up(', 'static inline double add_up(', 'static inline double mul_up(', 'static inline void affine(',
    'static inline double half_gap(', 'static int predict(', 'static int filter_observe(', 'static int decision_center(',
    'static int shield_interval(', 'static int command_search(', 'static int shield_select(', 'static int actuator_preview(',
    'static int shield_facts(', 'static inline uint64_t token(', 'static Evidence evidence_defaults(', 'static bool gate_observe(',
    'static bool gate_certify(', 'static bool gate_authorize(', 'static void fold(', 'extern "C" int step_begin(',
    'extern "C" int step_finish(', 'extern "C" void step_halt(', 'extern "C" void step_fold(', 'extern "C" int64_t step_layout(')


def strip(text):
    return re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S)


def check_core(root):
    text = (root/CORE_PATH).read_text()
    for signature in SIGNATURES:
        require(tokens(cpp_body(strip(text), signature)) == tokens(cpp_body(strip(CORE), signature)),
                'native decision changed: '+signature)
    require(tokens(text) == tokens(CORE), 'native decision source changed outside its pinned functions')
    begin, finish = entry_points(text)
    halt = cpp_body(strip(text), 'extern "C" void step_halt(')
    require(statements(halt) == ['fold(s)', 's->gate.phase=PHASE_halted', 's->refusals=s->refusals+1'],
            'a rejected native attempt does not halt the gate')
    return dict(verified=True, functions=list(SIGNATURES), begin_events=[e for e, _ in begin if e in EVENTS],
                finish_events=[e for e, _ in finish if e in EVENTS], lemmas=LEMMAS)


# -- the C++ order of one decision -------------------------------------------------------------
EVENTS = ('observe', 'observe_result', 'gate_observe', 'center', 'select', 'preview', 'facts', 'check_facts',
          'gate_certify', 'authorize', 'authorize_unchecked')
SAFETY = ('filter_observe', 'gate_observe', 'gate_certify', 'gate_authorize', 'decision_center', 'shield_select',
          'actuator_preview', 'shield_facts', 'shield_interval', 'command_search', 'transition_observe',
          'transition_certify', 'transition_execute', 'actuator', 'predict', 'lookup')


def statements(body):
    """The top-level statements of a C++ body (whitespace removed): split at ';' outside
    parentheses and braces, and after a brace block that closes at the top level."""
    out, depth, braces, current = [], 0, 0, ''
    for ch in re.sub(r'\s+', '', strip(body)):
        current += ch
        depth += (ch == '(')-(ch == ')')
        if ch == '{': braces += 1
        if ch == '}':
            braces -= 1
            if braces == 0 and depth == 0 and not current.startswith(('REQUIRE(', 'STEP(')):
                out.append(current); current = ''; continue
        if ch == ';' and depth == 0 and braces == 0:
            if current != ';': out.append(current[:-1])
            current = ''
    require(not current.strip(), 'unterminated native statement')
    return out


def classify(statement):
    """(event, text) of one statement of step_begin or step_finish."""
    m = re.fullmatch(r'REQUIRE\((.*),(E_[A-Z]+)\)', statement)
    if m:
        condition = m.group(1)
        event = {'gate_observe(s)': 'gate_observe', 'gate_certify(s)': 'gate_certify', 'gate_authorize(s)': 'authorize',
                 's->facts[0]&&s->facts[1]&&s->facts[2]': 'check_facts'}.get(condition)
        if event: return event, statement
        require(not any(re.search(r'\b'+name+r'\(', condition) for name in SAFETY), 'unsupported native safety condition: '+statement)
        return 'data_check', statement
    m = re.fullmatch(r'STEP\((\w+)\(.*\)\)', statement)
    if m:
        event = {'decision_center': 'center', 'shield_select': 'select', 'actuator_preview': 'preview', 'shield_facts': 'facts'}.get(m.group(1))
        require(event is not None, 'unsupported native step call: '+statement)
        return event, statement
    if re.fullmatch(r'intrc=filter_observe\(s,s->in_values,s->in_has_u\?s->in_u:s->observer_input\)', statement):
        return 'observe', statement
    if statement == 'if(rc)returnrc': return 'observe_result', statement
    if statement == 'return0': return 'success', statement
    if statement == 'gate_authorize(s)': return 'authorize_unchecked', statement      # the negative control's mutation
    require(not any(re.search(r'\b'+name+r'\(', statement) for name in SAFETY), 'uncompiled native safety operation: '+statement)
    require('return' not in statement or 'REQUIRE(' in statement, 'uncompiled native early return: '+statement)
    return ('data_exit' if 'REQUIRE(' in statement else 'data'), statement


def entry_points(text):
    """The classified statements of step_begin and step_finish, with their order checked: begin
    observes (the filter and its result), passes the gate's observe event and computes the centre;
    finish selects, previews the actuator, takes the facts, checks them, certifies and authorizes;
    each returns 0 only as its last statement, after every check."""
    out = []
    for signature, order in (('extern "C" int step_begin(', ('observe', 'observe_result', 'gate_observe', 'center')),
                             ('extern "C" int step_finish(', ('select', 'preview', 'facts', 'check_facts', 'gate_certify',
                                                              ('authorize', 'authorize_unchecked')))):
        body = [classify(s) for s in statements(cpp_body(strip(text), signature))]
        require(body and body[-1][0] == 'success' and sum(e == 'success' for e, _ in body) == 1, 'native entry point has another exit: '+signature)
        events = [e for e, _ in body if e in EVENTS]
        require(len(events) == len(order) and all(e == o or (isinstance(o, tuple) and e in o) for e, o in zip(events, order)),
                'native decision order changed: '+signature+' '+str(events))
        out.append(body)
    return out


# -- the dispatch gate ---------------------------------------------------------------------------
class _Parser:
    """The generated gate expressions (generate.gate_source): fully parenthesized C++."""
    def __init__(self, text):
        self.tokens = re.findall(r'__int128|[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)?|\d+|&&|==|[()!<+?:]', text)
        require(''.join(self.tokens) == re.sub(r'\s+', '', text), 'unsupported gate expression text: '+text)
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek(); require(token is not None and (expected is None or token == expected), 'gate expression syntax: '+str(token))
        self.i += 1; return token

    def done(self):
        require(self.i == len(self.tokens), 'trailing gate expression text')

    def expr(self, P):
        token = self.peek()
        if token == '(':
            self.take('(')
            if self.peek() == '(' and self.tokens[self.i+1] == '__int128':        # ((__int128)X)
                self.take('('); self.take('__int128'); self.take(')'); atom = self.take(); self.take(')')
                if atom == 'HORIZON': return P.field('horizon')
                if atom.isdigit(): return P.lit(int(atom))
                owner, name = atom.split('.')
                require(owner in ('g', 'e') and (name in P.STATE_TYPES) == (owner == 'g'), 'gate operand owner: '+atom)
                require((P.STATE_TYPES.get(name) or P.INPUT_TYPES[name]) == 'integer', 'widened non-integer gate field: '+atom)
                return P.field(name)
            if self.peek() == '!':
                self.take('!'); a = self.expr(P); self.take(')'); return P.neg(a)
            a = self.expr(P); op = self.take()
            if op == '&&':
                args = [a, self.expr(P)]
                while self.peek() == '&&': self.take('&&'); args.append(self.expr(P))
                self.take(')'); return P.Expr('and', tuple(args))
            if op == '?':
                b = self.expr(P); self.take(':'); c = self.expr(P); self.take(')'); return P.ite(a, b, c)
            b = self.expr(P); self.take(')')
            return {'==': P.eq, '<': P.lt, '+': P.add}[op](a, b)
        token = self.take()
        if token in ('true', 'false'): return P.lit(token == 'true')
        if token.startswith('PHASE_'): return P.lit(token[6:])
        owner, name = token.split('.')
        require(owner in ('g', 'e') and (name in P.STATE_TYPES) == (owner == 'g'), 'gate operand owner: '+token)
        kind = P.STATE_TYPES.get(name) or P.INPUT_TYPES[name]
        require(name == 'phase' or kind == 'boolean', 'unwidened integer gate field: '+token)
        return P.field(name)


def check_gate(root):
    from clarity.native_step.generate import gate_source
    text, phases = gate_source()
    return check_gate_text(text, phases)


def check_gate_text(text, phases):
    """The generated gate is kf_protocol's rule table: the same guards and updates (the Python
    operators of Expr.evaluate in __int128, exact for the 64-bit fields and step+1), the halted
    state on a failed guard, the execute event alone authorizing; stored integers are int64
    (booleans 0/1, every update a 64-bit evidence value, a phase or step+1 under step < horizon),
    command tokens uint64 (kf_protocol.action_token: the binary64 bit pattern)."""
    from clarity.verification import kf_protocol as P
    lines = text.split('\n')
    require(phases == [p.strip() for p in P.STATE_TYPES['phase'].strip('{}').split(',')], 'native phases differ from the protocol')
    require(lines[0] == 'enum{'+','.join(f'PHASE_{p}={i}' for i, p in enumerate(phases))+'};', 'native phase encoding changed')
    tokens_ = {'checked_action', 'candidate_action', 'delivered_action'}
    stored = lambda k, v: 'uint64_t' if k in tokens_ else 'int64_t'
    evidence = lambda k, v: 'uint64_t' if k in tokens_ else 'int64_t' if v == 'integer' else 'bool'
    require(lines[1] == 'struct Gate{'+''.join(f'{stored(k, v)} {k};' for k, v in P.STATE_TYPES.items())+'};', 'native gate state types changed')
    require(lines[2] == 'struct Evidence{'+''.join(f'{evidence(k, v)} {k};' for k, v in P.INPUT_TYPES.items())+'};', 'native evidence types changed')
    require(lines[3] == 'struct Transition{Gate state;bool authorized;};', 'native transition type changed')
    guards, updates = P.rules()
    require(len(lines) == 4+3, 'native gate events changed')
    for line, event in zip(lines[4:], ('observe', 'certify', 'execute')):
        m = re.fullmatch(r'static Transition transition_'+event+r'\(const Gate&g,const Evidence&e\)\{if\(!(.*)\)\{Gate h=g;h\.phase=PHASE_halted;'
                         r'return Transition\{h,false\};\}Gate n=g;(.*)return Transition\{n,(true|false)\};\}', line)
        require(m is not None, 'native gate event structure changed: '+event)
        parser = _Parser(m.group(1)); guard = parser.expr(P); parser.done()
        require(guard == guards[event], 'native gate guard differs from kf_protocol.rules: '+event)
        assigned = {}
        for part in filter(None, m.group(2).split(';')):
            u = re.fullmatch(r'n\.(\w+)=\((u?int64_t)\)(.*)', part)
            require(u is not None and u.group(1) in P.STATE_TYPES and u.group(1) not in assigned, 'native gate update changed: '+part)
            require(u.group(2) == stored(u.group(1), P.STATE_TYPES[u.group(1)]), 'native gate update type changed: '+part)
            parser = _Parser(u.group(3)); assigned[u.group(1)] = parser.expr(P); parser.done()
        require(assigned == updates[event], 'native gate updates differ from kf_protocol.rules: '+event)
        require(m.group(3) == ('true' if event == 'execute' else 'false'), 'native gate authorization changed: '+event)
    return dict(verified=True, events=['observe', 'certify', 'execute'], phases=phases,
                semantics='Expr.evaluate operators: and/not/eq/lt/add/ite on 64-bit fields widened to __int128 (exact).')


def assignments(body):
    """The e.NAME=VALUE assignments of a core.h evidence body, in order."""
    return re.findall(r'(?<![\w.>])e\.(\w+)=(?!=)([^;]+);', re.sub(r'\s+', '', strip(body)))


def check_evidence(root):
    """core.h's evidence is the Python gate's: DispatchGate.event's defaults (binding_ok: the
    owner's binding is the gate's, set by NativeExecution._native_rebind), DispatchGate.observe and
    .certify's fields from the step's epoch and facts, and _commit's execute evidence."""
    from clarity.verification.kf_protocol import INPUT_TYPES
    text = strip((root/CORE_PATH).read_text())
    b = EquationBinding(root)
    event = b.method(PROTOCOL, 'DispatchGate', 'event')
    defaults = next(n for n in event.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'defaults')
    require(isinstance(defaults.value, ast.Call) and ast.unparse(defaults.value.func) == 'dict', 'gate defaults changed')
    python = {k.arg: ast.unparse(k.value) for k in defaults.value.keywords}
    cpp = dict(assignments(cpp_body(text, 'static Evidence evidence_defaults(')))
    literal = {'True': 'true', 'False': 'false', '-1': '-1', '0': '0'}
    require(set(python) == set(INPUT_TYPES) == set(cpp), 'gate default evidence fields differ')
    for name, value in python.items():
        if name == 'binding_ok':
            require(value == 'binding == self.binding' and cpp[name] == 'binding_ok', 'gate binding evidence changed')
        else:
            require(literal.get(value) == cpp[name], 'gate default evidence differs: '+name)
    observe = b.method(PROTOCOL, 'DispatchGate', 'observe')
    require(ast.dump(observe.body[0].value, include_attributes=False) == canonical(
        "self.event('observe',binding=binding,packet_epoch=packet_epoch,alarm=bool(alarm))"), 'gate observe evidence changed')
    require(assignments(cpp_body(text, 'static bool gate_observe('))[0:2] == [('packet_epoch', 's->epoch'), ('alarm', 's->alarm!=0')],
            'native observe evidence changed')
    certify = b.method(PROTOCOL, 'DispatchGate', 'certify')
    calls = [n for n in ast.walk(certify) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'self.event']
    require(len(calls) == 1 and {k.arg: ast.unparse(k.value) for k in calls[0].keywords} ==
            {'binding': 'binding', 'check_epoch': 'estimate_epoch', 'candidate_action': 'token', 'shield_ok': 'bool(shield_ok)',
             'endpoint_ok': 'endpoint_ok', 'actuator_ok': 'actuator_ok', 'enclosure_ok': 'enclosure_ok'}, 'gate certify evidence changed')
    require(assignments(cpp_body(text, 'static bool gate_certify(')) ==
            [('check_epoch', 's->epoch'), ('candidate_action', 'token(s->action)'), ('shield_ok', 'true'), ('endpoint_ok', 's->facts[0]!=0'),
             ('actuator_ok', 's->facts[1]!=0'), ('enclosure_ok', 's->facts[2]!=0')], 'native certify evidence changed')
    commit = b.method(RUNTIME, 'ProtectedExecution', '_commit')
    protected = next(n for n in commit.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'protected')
    base = next(n for n in protected.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'evidence')
    require(ast.dump(base.value, include_attributes=False) == canonical("{name:(False if kind=='boolean' else 0) for name,kind in INPUT_TYPES.items()}"),
            'execute base evidence changed')
    update = next(n for n in protected.body if isinstance(n, ast.Expr) and ast.unparse(n.value.func) == 'evidence.update')
    require({k.arg: ast.unparse(k.value) for k in update.value.keywords} ==
            {'binding_ok': 'True', 'action_finite': 'True', 'dispatch_epoch': 'epoch', 'delivered_action': 'action_token(action)'},
            'execute evidence changed')
    authorize = assignments(cpp_body(text, 'static bool gate_authorize('))
    zeros = [(k, 'false' if v == 'boolean' else '0') for k, v in INPUT_TYPES.items()]
    require(authorize == zeros+[('binding_ok', 'true'), ('action_finite', 'true'), ('dispatch_epoch', 's->epoch'), ('delivered_action', 'token(s->action)')],
            'native execute evidence changed')
    token = b.function(PROTOCOL, 'action_token')
    return_value(token, "struct.unpack('!Q',struct.pack('!d',value))[0]")
    require(re.sub(r'\s+', '', cpp_body(text, 'static inline uint64_t token(')) == 'uint64_tb;std::memcpy(&b,&x,8);returnb;',
            'native command token changed')
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records,
                epoch='step_begin: s->epoch=s->gate.step+1 (the reference step: epoch=self.gate.state[step]+1)')


# -- the SysML actuator ------------------------------------------------------------------------
class _Lines:
    """The statements of one block of the generated actuator."""
    def __init__(self, items):
        self.items, self.i = items, 0

    def next(self):
        require(self.i < len(self.items), 'generated actuator ends early')
        self.i += 1; return self.items[self.i-1]

    def done(self):
        require(self.i == len(self.items), 'generated actuator has extra statements')


def _balanced(text, i):
    """The index after the brace that closes text[i] == '{'."""
    require(text[i] == '{', 'generated actuator block expected')
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] == '{')-(text[j] == '}')
        if depth == 0: return j+1
    require(False, 'unclosed generated actuator block')


def _items(text):
    """The statements of a generated actuator block (its text between the braces): a statement
    ends at ';', or with its brace block; a conditional temporary is its declaration with its
    if/else."""
    out, i = [], 0
    while i < len(text):
        j, depth = i, 0
        while j < len(text) and not (depth == 0 and text[j] in ';{'):
            depth += (text[j] == '(')-(text[j] == ')'); j += 1
        require(j < len(text), 'unterminated generated actuator statement')
        if text[j] == ';':
            statement = text[i:j]; i = j+1
            if re.fullmatch(r'(double|bool) t\d+', statement):
                require(text.startswith('if(', i), 'generated conditional temporary without its branches')
                yes = text.index('{', i); after = _balanced(text, yes)
                require(text.startswith('else{', after), 'generated conditional without its else branch')
                end = _balanced(text, after+4)
                statement += ';'+text[i:end]; i = end
            out.append(statement)
        else:
            end = _balanced(text, j); out.append(text[i:end]); i = end
    return out


def _conditional(item):
    """(type, temporary, condition, yes statements, no statements) of a conditional temporary."""
    m = re.match(r'(double|bool) (t\d+);if\((t\d+)\)', item)
    require(m is not None, 'generated actuator conditional changed: '+item)
    yes = m.end(); after = _balanced(item, yes)
    require(item.startswith('else{', after) and _balanced(item, after+4) == len(item), 'generated actuator conditional changed: '+item)
    return m.group(1), m.group(2), m.group(3), _items(item[yes+1:after-1]), _items(item[after+5:-1])


def check_actuator_text(text, program):
    """The generated actuator is the SysML program in execute_bound_actuator's semantics (float):
    each request field, then every guard (a non-Boolean guard never selects), exactly one enabled
    transition, then its effect. Every SysML node is matched to the statement the translation emits
    for it, in post-order within its block, so the C++ evaluates the same operations on the same
    paths: both operands of an operator (OPS evaluates both), only the taken branch of an 'if', a
    division only after its divisor is checked nonzero (Python raises ZeroDivisionError, the
    native E_ZERODIV with that exception's message). A subtree without references is the
    reference interpreter's value (linear_contract._evaluate), written exactly (float.hex)."""
    from clarity.verification.linear_contract import _evaluate
    head = 'static int actuator(double proposal,double&out){'
    require(text.startswith(head) and _balanced(text, len(head)-1) == len(text), 'generated actuator signature changed')
    lines = _Lines(_items(text[len(head):-1]))
    ARITH, ORDER, EQUAL = ('+', '-', '*', '/'), ('<', '<=', '>', '>='), ('==', '!=')

    def lit(v):
        if isinstance(v, bool): return ('true' if v else 'false'), 'b'
        require(isinstance(v, (int, float)) and not isinstance(v, bool), 'unsupported constant')
        require(abs(v) <= 2**53 or isinstance(v, float), 'large integer constant')
        return float(v).hex(), 'f'

    def truth(value, kind):
        return f'({value}!=0.0)' if kind == 'f' else value

    def refs(n):
        if n[0] == 'ref': return {n[1]}
        return set().union(*(refs(p) for p in n[1:] if isinstance(p, list)))

    def temp(cursor, ctype, expression):
        line = cursor.next()
        m = re.fullmatch(ctype+r' (t\d+)=(.*)', line)
        require(m is not None and m.group(2) == expression, 'generated actuator statement differs: '+line+' / '+expression)
        return m.group(1)

    def node(n, env, cursor):
        if not refs(n):
            return lit(_evaluate(n, {}, float))
        kind = n[0]
        if kind == 'ref':
            require(n[1] in env, 'unbound actuator symbol '+n[1]); return env[n[1]]
        if kind == 'neg':
            a, t = node(n[1], env, cursor); require(t == 'f', 'negated Boolean')
            return temp(cursor, 'double', '-'+a), 'f'
        if kind == 'not':
            a, t = node(n[1], env, cursor)
            return temp(cursor, 'bool', '!'+truth(a, t)), 'b'
        if kind == 'if':
            c, tc = node(n[1], env, cursor)
            c = temp(cursor, 'bool', truth(c, tc))
            ctype, name, condition, yes, no = _conditional(cursor.next())
            require(condition == c, 'generated actuator conditional tests another value')
            results = []
            for branch, inner in ((n[2], yes), (n[3], no)):
                require(inner, 'generated actuator branch changed')
                branch_lines = _Lines(inner[:-1])
                value, t = node(branch, env, branch_lines); branch_lines.done()
                require(inner[-1] == name+'='+value, 'generated actuator branch value changed')
                results.append(t)
            require(results[0] == results[1] and ctype == ('double' if results[0] == 'f' else 'bool'), 'conditional branch types')
            return name, results[0]
        require(kind in ARITH+ORDER+EQUAL+('and', 'or'), 'unsupported actuator operation '+kind)
        a, ta = node(n[1], env, cursor)
        b, tb = node(n[2], env, cursor)
        if kind in ARITH:
            require(ta == tb == 'f', 'arithmetic on a Boolean')
            if kind == '/':
                require(cursor.next() == f'if({b}==0.0)return E_ZERODIV', 'unchecked generated division')
            return temp(cursor, 'double', a+kind+b), 'f'
        if kind in ORDER:
            require(ta == tb == 'f', 'ordered comparison of a Boolean'); return temp(cursor, 'bool', a+kind+b), 'b'
        if kind in EQUAL:
            require(ta == tb, 'mixed comparison'); return temp(cursor, 'bool', a+kind+b), 'b'
        op = '&&' if kind == 'and' else '||'
        return temp(cursor, 'bool', truth(a, ta)+op+truth(b, tb)), 'b'

    env = {'proposal': ('proposal', 'f')}
    request = {}
    for field, n in program['request']:
        request['request:'+field] = node(n, env, lines)
    guards = []
    for _, guard, _ in program['transitions']:
        value, kind = node(guard, request, lines)
        guards.append(value if kind == 'b' else 'false')
    require(lines.next() == 'int count=0,selected=-1', 'generated actuator selection changed')
    for i, g in enumerate(guards):
        require(lines.next() == f'if({g}){{count++;selected={i};}}', 'generated actuator guard changed')
    require(lines.next() == 'if(count!=1)return E_ACTUATOR', 'generated actuator does not require exactly one transition')
    for i, (_, _, effect) in enumerate(program['transitions']):
        line = lines.next()
        prefix = 'if(selected=='+str(i)+')'
        require(line.startswith(prefix+'{') and _balanced(line, len(prefix)) == len(line), 'generated actuator effect changed')
        inner = _items(line[len(prefix)+1:-1])
        require(len(inner) >= 2 and inner[-1] == 'return 0', 'generated actuator effect exit changed')
        effect_lines = _Lines(inner[:-2])
        value, kind = node(effect, request, effect_lines); effect_lines.done()
        require(kind == 'f' and inner[-2] == 'out='+value, 'generated actuator effect value changed')
    require(lines.next() == 'return E_ACTUATOR', 'generated actuator final rejection changed')
    lines.done()
    return True


# linear_contract.OPS: the meaning of each operator node (the C++ operator of the same name on
# binary64 values and bools; 'and'/'or' evaluate both operands and give a bool).
OPS = """{'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv,
     '<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge,
     '==':operator.eq,'!=':operator.ne,'and':lambda a,b:bool(a and b),'or':lambda a,b:bool(a or b)}"""


def check_actuators(root):
    from clarity.verification.linear_spec import actuator_program
    from clarity.native_step.generate import actuator_source
    b = EquationBinding(root)
    spec = b.function('clarity/verification/linear_spec.py', 'execute_bound_actuator')
    b.assign(spec, 'request', "{'request:'+f: evaluate(node, values, scalar) for f, node in program['request']}")
    b.assign(spec, 'selected', "[effect for _, guard, effect in program['transitions'] if evaluate(guard, request, scalar) is True]")
    b.guard(spec, 'len(selected) != 1')
    return_value(spec, '(evaluate(selected[0], request, scalar),)')
    ops = b.function('clarity/verification/linear_contract.py', '_evaluate')
    require(sum(isinstance(n, ast.If) for n in ops.body) == 7, 'reference interpreter changed')
    contract = ast.parse((root/'clarity/verification/linear_contract.py').read_text())
    table = [n for n in contract.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'OPS']
    require(len(table) == 1 and ast.dump(table[0].value, include_attributes=False) == canonical(OPS), 'source operator meanings changed')
    for relative in ('clarity/verification/prepared_events.py', 'clarity/verification/linear_actuator.py'):
        tree = ast.parse((root/relative).read_text()); b.paths[relative] = hashlib.sha256((root/relative).read_bytes()).hexdigest()
        require(any(isinstance(n, ast.ImportFrom) and n.module == 'linear_spec' and n.level == 1 and
                    'execute_bound_actuator' in [a.name for a in n.names] and all(a.asname is None for a in n.names) for n in tree.body),
                'the runtime actuator is not linear_spec.execute_bound_actuator: '+relative)
    checked = {}
    for device in DEVICES:
        path = root/'sysml-models/uniform'/device/'model.sysml'
        program = actuator_program(path)
        checked[device] = dict(transitions=len(program['transitions']), request_fields=len(program['request']),
                               verified=check_actuator_text(actuator_source(program), program),
                               model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records, devices=checked)


# -- the generator's constants -----------------------------------------------------------------
HELPERS = {
    'rn': '''def rn(q):
    """The nearest binary64 value (gmpy2 and Fraction conversions round to nearest, ties to even)."""
    f = float(Q(q))
    if not math.isfinite(f):
        raise Unsupported('constant overflows binary64')
    return f''',
    'down': '''def down(q):
    """The largest binary64 value <= q."""
    q = Q(q); f = rn(q)
    return math.nextafter(f, -math.inf) if Q(f) > q else f''',
    'upper': '''def upper(q):
    """The smallest binary64 value >= q."""
    q = Q(q); f = rn(q)
    return math.nextafter(f, math.inf) if Q(f) < q else f''',
    'coefficient': '''def coefficient(q):
    """(c, d): c the nearest double of q, d >= |q - c|."""
    q = Q(q); c = rn(q)
    return c, upper(abs(q-Q(c)))''',
    'gamma': '''def gamma(k):
    """Higham's gamma_k = k u/(1 - k u), u = 2^-53, rounded upward."""
    return upper(k*UNIT/(1-k*UNIT)) if k else 0.0''',
    'literal': '''def literal(x):
    x = float(x)
    if not math.isfinite(x):
        raise Unsupported('nonfinite constant')
    return x.hex()''',
}

# generate(): the derivation of each constant (target, expression) and what it is in core.h.
DERIVATIONS = (
    ('profile', 'owner.profile', 'the bundle profile the reference reads'), ('block', "profile['construction']", ''),
    ('kf', "block['kf']", ''), ('bounds', "block['bounds']", ''), ('record', 'owner.io.program.record', 'the runtime contract'),
    ('a', "matrix(profile['A'])", 'A (the reference self.a)'), ('b', "[Q(v) for v in profile['B']]", 'B (the reference self.b)'),
    ('offset', "[Q(v) for v in kf['offset']]", 'the prediction offset (the reference _kf_offset)'),
    ('pb', '[coefficient(v) for v in b]', 'B: nearest, error up'), ('po', '[coefficient(v) for v in offset]', 'offset: nearest, error up'),
    ('selector', "matrix(record['selector_matrix'])", 'the selector matrix (check_selector_matrices)'),
    ('soff', "[Q(v) for v in record['selector_offset']]", ''), ('c', "matrix(kf['C'])", 'C (the reference _kf_c)'),
    ('d', "matrix(kf['D'])", 'D (the reference _kf_d)'), ('oo', "[Q(v) for v in kf['observation_offset']]", 'the reference _kf_observation_offset'),
    ('m', 'len(selector)', ''), ('joint', 'ExtractedSensorModel(owner.io.model)', 'the reference joint detector model'),
    ('box', 'owner.selector.box', 'the TaylorBoxSelector'), ('binding', 'box.binding', ''),
    ('program', 'actuator_program(source_path(owner.io.model))', 'the SysML actuator (check_actuators)'),
    ('gate, phases', 'gate_source()', 'the gate (check_gate)'),
    ('pa', '[[coefficient(v) for v in row] for row in a]', 'prediction coefficients A: nearest, error up'),
    ('pbud', "[down(v) for v in bounds['prediction_arithmetic']]", 'prediction budgets: down (<= the reference allowance)'),
    ('residual', '[selector[i]+[-v for v in c[i]]+[-d[i][0]] for i in range(m)]', 'selected residual rows (exact)'),
    ('residual0', '[soff[i]-oo[i] for i in range(m)]', 'selected residual offsets (exact)'),
    ('allowance', 'joint._fixed_allowance', 'joint support allowances (ExtractedSensorModel, the reference detector)'),
    ('inv', "positive_inverse(matrix(profile['S']))", 'the score matrix: the exact positive inverse of S (the reference inverse)'),
    ('gm', 'm*UNIT/(1-m*UNIT)', 'gamma_m of the score dot products (exact, rounded up where used)'),
    ('sm', '[[coefficient(v) for v in row] for row in inv]', 'score coefficients: nearest, error up'),
    ('sp', '[[upper(gm*abs(Q(cv))+Q(dv)) for cv, dv in row] for row in sm]', 'score rounding magnitudes: up'),
    ('sn', '[[upper(abs(Q(cv))+Q(dv)) for cv, dv in row] for row in sm]', 'score coefficient magnitudes: up'),
    ('drift', "down(Q(float(profile['config']['cusum_drift'])))", 'CUSUM drift: down (<= ProtectedExecution._cusum_drift)'),
    ('thr', "down(Q(float(profile['config']['cusum_threshold'])))", 'CUSUM threshold: down (<= ProtectedExecution._cusum_threshold)'),
    ('kk', "[[coefficient(v) for v in row] for row in matrix(profile['K'])]", 'gain coefficients: nearest, error up'),
    ('kn', '[[upper(abs(Q(cv))+Q(dv)) for cv, dv in row] for row in kk]', 'gain magnitudes: up'),
    ('cbud', "[down(v) for v in bounds['correction_arithmetic']]", 'correction budgets: down'),
    ('ti', "matrix(kf['inverse_coordinates'])", 'decision coordinates (the reference _inverse_coordinates)'),
    ('shift', "[Q(v) for v in block['model']['coordinate_offset']]", 'decision coordinate offset (the reference _coordinate_offset)'),
    ('cc', '[[coefficient(v) for v in row] for row in ti]', 'decision coordinate coefficients: nearest, error up'),
    ('cc0', '[coefficient(-sum(v*s for v, s in zip(row, shift))) for row in ti]', 'decision coordinate offsets: nearest, error up'),
    ('abud', "down(profile['arithmetic_budget'])", 'decision conversion budget: down (<= the reference _arith)'),
    ('indices', "list(bounds['shield_region']['indices'])", 'shield coordinates (the reference decision_center indices)'),
    ('radius', 'list(box.radius)', 'the shield radius (checked equal to the bundle radius)'),
    ('terms', 'max(f+n+1, 2*f+1, 1+2*m, n)', 'the longest compensated affine form (GAMMA covers every count used)'),
)


def check_generator(root):
    """generate.py's helpers are the pinned definitions (rn: nearest; down, upper: the largest
    binary64 <= q and the smallest >= q, since rn is the nearest; coefficient: (rn(q), upper(|q -
    rn(q)|)); gamma: upper(k u/(1-k u))), its derivations are DERIVATIONS, the joint support rows
    scale exact integer rows with the allowance scaled and rounded down, and the generated source
    is exactly the pinned line list (every constant written exactly with float.hex)."""
    b = EquationBinding(root)
    tree = ast.parse((root/GENERATE).read_text())
    b.paths[GENERATE] = hashlib.sha256((root/GENERATE).read_bytes()).hexdigest()
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name, expected in HELPERS.items():
        require(name in functions and ast.dump(functions[name], include_attributes=False) ==
                ast.dump(ast.parse(expected).body[0], include_attributes=False), 'native constant rounding changed: '+name)
    constants = {n.targets[0].id: ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    require(constants.get('UNIT') == 'Q(1, 2 ** 53)' and constants.get('ETA') == 'Q(1, 2 ** 1074)', 'native unit roundoff changed')
    generate = functions['generate']
    for target, expression, _ in DERIVATIONS:
        b.assign(generate, target, expression)
    loops = [n for n in generate.body if isinstance(n, ast.For) and ast.unparse(n.target) == 'k']
    require(len(loops) == 1 and ast.dump(loops[0], include_attributes=False) == ast.dump(ast.parse(SUPPORT).body[0], include_attributes=False),
            'native joint support rows changed')
    b.assign(generate, 'lines', LINES)
    b.assign(generate, 'source', "'\\n'.join(lines)")
    checks = [ast.unparse(n.test) for n in generate.body if isinstance(n, ast.If)]
    for condition in ("type(owner.selector) is not CheckedSelector or type(owner.selector.box) is not TaylorBoxSelector",
                      'not isinstance(owner.selector.box.table, LookupTable)',
                      "int(profile['construction']['kf']['delay_steps']) + 3 > 64",
                      "radius != [float(v) for v in owner.bundle.envelope['radius']]"):
        require(condition in checks, 'native coverage check missing: '+condition)
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records, helpers=list(HELPERS),
                derivations={t: meaning for t, _, meaning in DERIVATIONS},
                support_rows='row*scale exact (scale = lcm of the denominators when every scaled value is below 2^53, else 1); '
                             'allowance*scale rounded down, so |mismatch| <= allowance whenever the native test passes')


SUPPORT = '''for k in range(f):
    row = [Q(int(k == j)) for j in range(f)]
    for weight, i in zip(joint._liftq[k], joint.independent): row[i] -= weight
    row += [-v for v in joint._previousq[k]]+[-joint._inputq[k][0]]
    const = -joint._biasq[k]
    if not any(row) and not const and allowance[k] >= 0: continue      # identically zero mismatch
    scale = math.lcm(*[v.denominator for v in row+[const]])
    if scale >= 2**53 or any(abs(v*scale) >= 2**53 for v in row+[const]): scale = 1
    support.append(([v*scale for v in row], const*scale, down(Q(allowance[k])*scale), k))'''

LINES = """['// Generated by clarity/native_step/generate.py from the extracted records; a build product.',
             '#include <cstdint>',
             f'constexpr int N={n},M={m},F={f},SD={len(indices)},NS={len(support)};',
             f'constexpr int64_t HORIZON={int(owner.gate.horizon)};',
             'enum{'+','.join(f'{name}={i+1}' for i, name in enumerate(CODES))+'};',
             f'static const double UNIT={literal(2.0**-53)},ETA={literal(2.0**-1074)},GM={literal(gamma(m))},UNDER_M={literal(m*2.0**-1074)};',
             f'static const double DRIFT={literal(drift)},THR={literal(thr)},ABUD={literal(abud)},VLIM={literal(box.V)},IBD={literal(down(binding.input_bound))},CMDLO={literal(float(binding.low))},CMDHI={literal(float(binding.high))};',
             array('GAMMA', [gamma(k) for k in range(terms+1)]),
             array('PA', [[x for x, _ in row] for row in pa]), array('PDA', [[y for _, y in row] for row in pa]),
             array('PB', [x for x, _ in pb]), array('PDB', [y for _, y in pb]), array('PO', [x for x, _ in po]), array('PDO', [y for _, y in po]),
             array('PBUD', pbud),
             array('RC', [[coefficient(v)[0] for v in row] for row in residual]), array('RD', [[coefficient(v)[1] for v in row] for row in residual]),
             array('RC0', [coefficient(v)[0] for v in residual0]), array('RD0', [coefficient(v)[1] for v in residual0]),
             array('SC', [[coefficient(v)[0] for v in r] for r, _, _, _ in support] or [[0.0]*(2*f+1)]),
             array('SDL', [[coefficient(v)[1] for v in r] for r, _, _, _ in support] or [[0.0]*(2*f+1)]),
             array('SC0', [coefficient(c0)[0] for _, c0, _, _ in support] or [0.0]),
             array('SD0', [coefficient(c0)[1] for _, c0, _, _ in support] or [0.0]),
             array('SA', [s for _, _, s, _ in support] or [0.0]),
             array('SM', [[x for x, _ in row] for row in sm]), array('SP', sp), array('SN', sn),
             array('KC', [[x for x, _ in row] for row in kk]), array('KD', [[y for _, y in row] for row in kk]), array('KN', kn),
             array('CBUD', cbud),
             array('CC', [[x for x, _ in row] for row in cc]), array('CD', [[y for _, y in row] for row in cc]),
             array('CC0', [x for x, _ in cc0]), array('CD0', [y for _, y in cc0]),
             array('INDICES', indices, 'int'), array('RADIUS', radius),
             gate, actuator_source(program), '#include "core.h"', '']"""


def check_selector_matrices(root):
    """The native residual reads the selector matrix of the runtime contract; the reference
    evaluates the selector nodes (SourceProgram.selected). linear_contract.check_contract
    recomputes the matrix as the nodes' exact affine form (LinearForm) and rejects a difference."""
    from clarity.verification.linear_spec import extract_linear
    from clarity.verification.linear_contract import extract_contract, check_contract
    out = {}
    for device in DEVICES:
        path = root/'sysml-models/uniform'/device/'model.sysml'
        spec = extract_linear(path, linear=True)
        out[device] = check_contract(path, spec, extract_contract(path, spec))['verified']
    require(all(out.values()), 'selector matrix is not the selector nodes')
    b = EquationBinding(root)
    check = b.function('clarity/verification/linear_contract.py', 'check_contract')
    b.guard(check, "rows!=contract['selector_matrix'] or offset!=contract['selector_offset']")
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records, devices=out)


# -- the dispatch and the native step's data flow ----------------------------------------------
DISPATCH = """if enabled(native):
    from clarity.native_step.generate import Unsupported
    try:
        adopt(self)
    except Unsupported:
        if native:
            raise"""


def check_dispatch(root):
    """ProtectedExecution.__init__ adopts the owner when the native path is enabled and covers it
    (otherwise the Python reference runs); adopt moves the protected state into the native State
    and puts NativeExecution in front of the owner's class; the native step reads the reported
    packet (or the attack's, as the reference step), writes it into the State's input, and commits
    exactly the command and the executed input that step_finish certified."""
    b = EquationBinding(root)
    init = b.method(RUNTIME, 'ProtectedExecution', '__init__')
    require(ast.dump(init.body[-1], include_attributes=False) == ast.dump(ast.parse(DISPATCH).body[0], include_attributes=False),
            'native dispatch changed')
    b.assign(init, 'self._native', 'None')
    adopt = b.function(NATIVE, 'adopt')
    b.assign(adopt, 'native', 'NativeStep(owner)')
    require(ast.unparse(adopt.body[1]) == 'native = NativeStep(owner)', 'owner changed before the native coverage check')
    b.assign(adopt, 'owner.__class__', 'native_class(type(owner))')
    native_class = b.function(NATIVE, 'native_class')
    require(any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'type' and ast.unparse(n.args[1]) == '(NativeExecution, cls)'
                for n in ast.walk(native_class)), 'native class is not NativeExecution in front of the owner class')
    step = b.method(NATIVE, 'NativeExecution', 'step')
    body = step.body[-1].body
    proxy = ast.parse('def proxy():pass').body[0]; proxy.body = step.body
    b.assign(proxy, 'b', 'self._bound()')
    proxy.body = body
    b.assign(proxy, 'io', 'self.io')
    b.assign(proxy, 'packet', 'io.packet')
    b.assign(proxy, 'values', 'packet.values if attack is None else tuple(map(float, attack(packet.values, q[gate+1]+1, self)))')
    b.assign(proxy, 'gate', 'native.o_after if q[native.o_pending] else native.o_gate')
    b.assign(proxy, 'u', 'packet.input_value')
    b.assign(proxy, 'action', 'd[native.o_action]')
    b.assign(proxy, 'actual', 'd[native.o_actual]')
    b.assign(proxy, 'delivered', 'io.commit(self._owner, action, actual)')
    b.assign(proxy, 'q[native.o_pending]', '1')
    packs = [n for n in body if isinstance(n, ast.If) and ast.unparse(n.test) == 'len(values) == native.f']
    require(len(packs) == 1 and ast.unparse(packs[0].body[0]) ==
            'native.packet.pack_into(b.b, native.in_offset, packet.epoch, native.f, u is not None, 0.0 if u is None else u, *values)'
            and ast.unparse(packs[0].orelse[0]) ==
            'native.header.pack_into(b.b, native.in_offset, packet.epoch, len(values), u is not None, 0.0 if u is None else u)',
            'native packet input changed')
    b.immutable_locals(step, {'action': 1, 'actual': 1, 'delivered': 1, 'io': 1, 'b': 1, 'values': 1, 'packet': 1})
    init_native = b.method(NATIVE, 'NativeStep', '__init__')
    b.assign(init_native, 'self.packet', "struct.Struct(f'<qqqd{self.f}d')")
    b.assign(init_native, 'self.in_offset', "8*at['in_epoch']")
    b.assign(init_native, 'self.begin, self.finish, self.halt, self.fold', '(held.step_begin, held.step_finish, held.step_halt, held.step_fold)')
    b.assign(init_native, 'held', 'lib.held')
    rebind = b.method(NATIVE, 'NativeExecution', '_native_rebind')
    b.assign(rebind, 'b.q[native.o_binding_ok]', "int(self.binding == d['_gate'].binding)")
    b.assign(rebind, 'b.table', 'self.selector.box.table')
    initialize = b.method(NATIVE, 'NativeExecution', '_initialize')
    require(ast.unparse(initialize.body[1]) == 'super()._initialize()', 'native start is not the reference start')
    require(not any(isinstance(n, ast.Call) and ast.unparse(n.func) in ('native.begin', 'native.finish') and
                    not (n.args and ast.unparse(n.args[0]) == 'spare.ctypes.data') for n in ast.walk(initialize)),
            'native start runs a decision on the owner state')
    library = b.function(NATIVE, '_library')
    b.assign(library, 'source, meta', 'generate(owner)')
    build = b.function(GENERATE, 'build')
    run = [n for n in ast.walk(build) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'subprocess.run' and n.args
           and ast.unparse(n.args[0]) == "['g++', *NATIVE_FLAGS, 'step.cpp', '-o', 'libstep.so']"]
    require(len(run) == 1, 'native build command changed')
    b.assign(build, 'core', "(HERE/'core.h').read_text()")
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records)


def check_native(root):
    """Every native binding; the record of the backend stage (backend-application/native-decision.json)."""
    core = check_core(root)
    gate = check_gate(root)
    evidence = check_evidence(root)
    actuators = check_actuators(root)
    generator = check_generator(root)
    selectors = check_selector_matrices(root)
    dispatch = check_dispatch(root)
    paths = {}
    for part in (evidence, actuators, generator, selectors, dispatch):
        paths.update(part['source_sha256'])
    for relative in (CORE_PATH, GENERATE, NATIVE, PROTOCOL):
        paths[relative] = hashlib.sha256((root/relative).read_bytes()).hexdigest()
    return dict(verified=True, source_sha256=paths, core=core, gate=gate, evidence=evidence, actuators=actuators,
                generator=generator, selector_matrices=selectors, dispatch=dispatch,
                scope='The native decision (core.h through its two entry points, the generated gate, actuator and constants, '
                      'the dispatch); its control order is model-checked by runtime_order.NativeControlSlice.',
                numerical_boundary=list(LEMMAS))
