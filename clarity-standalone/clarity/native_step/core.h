// The native protected decision of a linear Case B model (clarity/native_step/__init__.py).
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

#include "policy.h"
