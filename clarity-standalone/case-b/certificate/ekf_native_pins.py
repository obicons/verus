"""Token pins of the native EKF decision (clarity/native_step/ekf_core.h, ekf_head.h): the expected
bodies, compared token by token (comments and layout ignored) by ekf_native_proof.pin. A change to a
pinned body must be reviewed here and its proof obligations rechecked."""

CORE = {
    'static inline void mirror_gate(': r'''
 s->vi[I_PHASE]=s->gate.phase;s->vi[I_STEP]=s->gate.step;s->vi[I_VERIFIED]=s->gate.verified;s->vi[I_EEPOCH]=s->gate.estimate_epoch;
 s->vi[I_CEPOCH]=s->gate.checked_epoch;s->vi[I_CACTION]=(int64_t)s->gate.checked_action;
''',
    'static Evidence evidence_defaults(': r'''   // kf_protocol.DispatchGate.event defaults (binding_ok: the owner's binding is the gate's)
 Evidence e;e.bundle_ok=true;e.initialization_ok=false;e.binding_ok=true;e.alarm=true;e.packet_epoch=-1;e.check_epoch=-1;
 e.shield_ok=false;e.candidate_action=0;e.action_finite=true;e.dispatch_epoch=-1;e.delivered_action=0;
 e.endpoint_ok=false;e.actuator_ok=false;e.enclosure_ok=false;return e;
''',
    'static inline uint64_t token(': r'''uint64_t b;std::memcpy(&b,&x,8);return b;''',
    'static int predict(': r'''
 for(int i=0;i<N;i++)x[i]=B{est[i],0.0};
 B ub{u,0.0};Pre pre;prelude(ub,pre);
 for(int p=0;p<PIECES;p++){
  B rate[N];int rc=rates(x,ub,pre,rate);if(rc)return rc;
  for(int i=0;i<N;i++)x[i]=badd(x[i],bmulc(HP,rate[i]));
 }
 for(int i=0;i<N;i++)if(!std::isfinite(x[i].v)||!(x[i].r<=BUDGET))return E_PREDICTION;
 return 0;
''',
    'static inline double hlo(': r'''return f>=0.0?dn(h.lo*f):dn(h.hi*f);''',
    'static inline double hhi(': r'''return f>=0.0?up(h.hi*f):up(h.lo*f);''',
    'static bool picard(': r'''
 X[0]=X0[0];X[1]=X0[1];
 for(int it=0;it<60;it++){
  I F[2];if(!fbox(X,u,F))return false;
  I need[2];bool inside=true;
  for(int i=0;i<2;i++){
   need[i]=I{dn(X0[i].lo+std::min(0.0,hlo(h,F[i].lo))),up(X0[i].hi+std::max(0.0,hhi(h,F[i].hi)))};
   if(!(X[i].lo<=need[i].lo&&need[i].hi<=X[i].hi))inside=false;
  }
  if(inside)return true;
  for(int i=0;i<2;i++){double wd=std::max(need[i].hi-need[i].lo,1e-9);X[i]=I{need[i].lo-wd/8,need[i].hi+wd/8};}
 }
 return false;
''',
    'static inline void zpiece(': r'''
 I g=imul(GT,T);I d=iadd(iadd(G0,imul(GU,I{u,u})),g);
 double lo=iadd(imul(EE[j],I{Z[0],Z[0]}),imul(PHI[j],I{d.lo,d.lo})).lo;
 double hi=iadd(imul(EE[j],I{Z[1],Z[1]}),imul(PHI[j],I{d.hi,d.hi})).hi;
 Z[0]=lo;Z[1]=hi;
''',
    'static bool zhold(': r'''
 for(int j=0;j<3;j++){
  I h=HN[j];I start[2]={box[0],box[1]};double z[2]={Z[0],Z[1]};bool ok=true;
  for(int p=0;p<NPC[j]&&ok;p++){
   I Y[2];if(!picard(start,u,h,Y)){ok=false;break;}
   zpiece(z,Y[1],u,j);
   I F[2];if(!fbox(Y,u,F)){ok=false;break;}
   for(int i=0;i<2;i++)start[i]=I{std::max(dn(start[i].lo+hlo(h,F[i].lo)),Y[i].lo),std::min(up(start[i].hi+hhi(h,F[i].hi)),Y[i].hi)};
  }
  if(ok&&std::isfinite(z[0])&&std::isfinite(z[1])){Z[0]=z[0];Z[1]=z[1];return true;}
 }
 return false;
''',
    'static inline I reading_interval(': r'''
 double half;
 if(OBSKIND[n]==0)half=OBSHALF[n];
 else{
  double dev=std::max(up(std::fabs(y-OBSREFLO[n])),up(std::fabs(y-OBSREFHI[n])));
  half=up(add_up(add_up(OBSAM[n],mul_up(OBSCM[n],dev)),OBSR[n])/dn(1.0-OBSCM[n]));
 }
 return I{dn(y-half),up(y+half)};
''',
    'static void band_observe(': r'''
 bool all=true;double lo=INFINITY,hi=-INFINITY;
 for(int n=0;n<NOBS;n++){
  if(!s->zok[n]){s->bxok[n]=false;all=false;continue;}
  I T=reading_interval(n,v[OBSCOL[n]]);
  s->bx[n][0]=idivp(I{dn(s->Z[n][0]-T.hi),up(s->Z[n][1]-T.lo)},LAM);s->bx[n][1]=T;s->bxok[n]=true;
  lo=std::min(lo,s->Z[n][0]);hi=std::max(hi,s->Z[n][1]);
 }
 s->vi[I_BANDOK]=all&&NOBS>0;s->vd[V_BLO]=lo;s->vd[V_BHI]=hi;
''',
    'static inline int prior_start(': r'''for(int i=0;i<N;i++)x[i]=B{est[i],0.0};return 0;''',
    'static inline int prior_cached(': r'''for(int i=0;i<N;i++)x[i]=s->cen[i];return 0;''',
    'static void band_current(': r'''   // invariant_band.Band.current: the hull of the observers' intervals
 bool all=NOBS>0;double lo=INFINITY,hi=-INFINITY;
 for(int n=0;n<NOBS;n++){if(!s->zok[n]){all=false;continue;}lo=std::min(lo,s->Z[n][0]);hi=std::max(hi,s->Z[n][1]);}
 s->vi[I_BANDOK]=all;s->vd[V_BLO]=lo;s->vd[V_BHI]=hi;
''',
    'static void band_advance(': r'''
 for(int n=0;n<NOBS;n++){
  if(!s->zok[n]||!s->bxok[n]){s->zok[n]=false;continue;}
  s->zok[n]=zhold(s->Z[n],s->bx[n],u);
 }
''',
    'static inline void make_box(': r'''
 for(int i=0;i<N;i++){b[2*i]=std::nextafter(c[i]-RADIUS[i],-INFINITY);b[2*i+1]=std::nextafter(c[i]+RADIUS[i],INFINITY);}
 for(int i=0;i<N;i++)mid[i]=(b[2*i]+b[2*i+1])/2;
''',
    'static int table_box(': r'''
 if(!s->tc)return s->lookup(s->table,x,b,out);
 int p[2],q[2];
 for(int j=0;j<2;j++){
  const double*e=s->te[j];int64_t n=s->tn[j];double lo=b[2*j],hi=b[2*j+1];
  if(!std::isfinite(lo)||!std::isfinite(hi)||!(lo<=x[j]&&x[j]<=hi))return 2;
  if(lo<e[0]||hi>e[n-1])return 2;
  p[j]=(int)(std::upper_bound(e,e+n,lo)-e);q[j]=(int)(std::lower_bound(e,e+n,hi)-e)-1;   // e[p..q]: the edges strictly inside
  if(!(lo<hi)||(p[j]>0&&e[p[j]-1]==lo)||(q[j]+1<n&&e[q[j]+1]==hi)||q[j]-p[j]<1)return s->lookup(s->table,x,b,out);
 }
 const double*e0=s->te[0],*e1=s->te[1];
 double strips[4][4]={{b[0],e0[p[0]],b[2],b[3]},{e0[q[0]],b[1],b[2],b[3]},{e0[p[0]],e0[q[0]],b[2],e1[p[1]]},{e0[p[0]],e0[q[0]],e1[q[1]],b[3]}};
 double lo=-INFINITY,hi=INFINITY;
 for(int k=0;k<4;k++){
  double m[2]={(strips[k][0]+strips[k][1])/2,(strips[k][2]+strips[k][3])/2},o[2];
  int rc=s->lookup(s->table,m,strips[k],o);if(rc)return rc;
  lo=std::max(lo,o[0]);hi=std::min(hi,o[1]);
 }
 int64_t n1=s->tn[1]-1;
 for(int i=p[0];i<q[0];i++){
  const int64_t base=(int64_t)i*n1;
  for(int k=p[1];k<q[1];k++){int64_t c=base+k;if(s->crc[c])return 1;lo=std::max(lo,s->clo[c]);hi=std::min(hi,s->chi[c]);}
 }
 out[0]=lo;out[1]=hi;return lo<=hi?0:1;
''',
    'static bool recovery(': r'''
 int a[2],b[2];
 for(int j=0;j<2;j++){
  const double*e=s->edges[j];int64_t ne=s->ne[j];double lo=box[2*j],hi=box[2*j+1];
  if(!(e[0]<=lo&&lo<=hi&&hi<=e[ne-1]))return false;
  a[j]=(int)std::min<int64_t>(std::upper_bound(e,e+ne,lo)-e-1,ne-2);b[j]=(int)std::min<int64_t>(std::upper_bound(e,e+ne,hi)-e-1,ne-2);
 }
 int n1=(int)s->ne[1]-1;bool first=true;std::vector<Piece>&out=s->w1;
 // without a band the result is a function of the cell ranges: the last one is kept
 if(!band&&s->memo&&s->ma[0]==a[0]&&s->ma[1]==b[0]&&s->ma[2]==a[1]&&s->ma[3]==b[1]){out=s->mres;return !out.empty();}
 out.clear();
 // without a band, when every touched cell has exactly one piece, the sequential intersection is
 // [max of the lower ends, min of the upper ends] if that is not empty, else empty (an empty
 // intermediate result stays empty): row range queries of the sparse tables (max, min exact)
 if(!band&&s->rows){
  bool single=true;double lo=-INFINITY,hi=INFINITY;int len=b[1]-a[1]+1,l=31-__builtin_clz((unsigned)len);
  for(int i=a[0];i<=b[0]&&single;i++){
   const int32_t*row=s->nsp+(int64_t)i*(n1+1);
   if(row[b[1]+1]-row[a[1]]){single=false;break;}
   const double*A=s->sa+((int64_t)l*(s->ne[0]-1)+i)*n1,*Bt=s->sb+((int64_t)l*(s->ne[0]-1)+i)*n1;
   lo=std::max(lo,std::max(A[a[1]],A[b[1]-(1<<l)+1]));hi=std::min(hi,std::min(Bt[a[1]],Bt[b[1]-(1<<l)+1]));
  }
  if(single){
   if(lo<=hi)out.push_back(Piece{lo,hi});
   s->memo=true;s->ma[0]=a[0];s->ma[1]=b[0];s->ma[2]=a[1];s->ma[3]=b[1];s->mres=out;
   return !out.empty();
  }
 }
 for(int i=a[0];i<=b[0];i++)for(int k=a[1];k<=b[1];k++){
#if SHIELD_REACTOR
  if(band){
   const double*e1=s->edges[1];
   double zhi=up(e1[k+1]+s->le_hi[i+1]),zlo=dn(e1[k]+s->le_lo[i]);
   if(!(zhi>=s->vd[V_BLO]&&zlo<=s->vd[V_BHI]))continue;
  }
#endif
  int64_t c=(int64_t)i*n1+k;const double*own=s->pieces+2*s->offsets[c];int64_t cnt=s->offsets[c+1]-s->offsets[c];
  if(first){first=false;for(int64_t q=0;q<cnt;q++)out.push_back(Piece{own[2*q],own[2*q+1]});}
  else if(out.size()==1&&cnt==1){   // the common case, in place: the same max/min and test
   double lo=std::max(out[0].a,own[0]),hi=std::min(out[0].b,own[1]);if(lo<=hi)out[0]=Piece{lo,hi};else out.clear();
  }
  else{
   std::vector<Piece>&t=s->w2;t.clear();
   for(const Piece&p:out)for(int64_t q=0;q<cnt;q++){double lo=std::max(p.a,own[2*q]),hi=std::min(p.b,own[2*q+1]);if(lo<=hi)t.push_back(Piece{lo,hi});}
   out.swap(t);
  }
  if(out.empty())break;
 }
 if(!band){s->memo=true;s->ma[0]=a[0];s->ma[1]=b[0];s->ma[2]=a[1];s->ma[3]=b[1];s->mres=out;}
 return !out.empty();
''',
    'static int exact_sign(': r'''
 double e[32],t[32];int m=0;
 for(int i=0;i<n;i++){double q=x[i];int mm=0;for(int k=0;k<m;k++){double s,r;two_sum(q,e[k],s,r);if(r!=0.0)t[mm++]=r;q=s;}t[mm++]=q;m=mm;for(int k=0;k<m;k++)e[k]=t[k];}
 for(int k=m-1;k>=0;k--)if(e[k]!=0.0)return e[k]>0.0?1:-1;
 return 0;
''',
    'static inline int cmp_sum(': r'''if(d<s)return -1;if(d>s)return 1;return e<0.0?1:(e>0.0?-1:0);''',
    'static int reactor_admitted(': r'''
 s->adm.clear();
 double box[4],mid[2];make_box(c,box,mid);
 double sb[4]={(0.0>box[0])?0.0:box[0],box[1],box[2],box[3]};
 if(!std::isfinite(prev))return E_NONFINITEPREV;
 double sl,el,sh,eh;two_sum(prev,-CHG,sl,el);two_sum(prev,CHG,sh,eh);
 if(cmp_sum(MINC,sh,eh)>0||cmp_sum(MAXC,sl,el)<0)return E_DOMAINPREV;
 double ls,le,hs,he;   // the exact domain ends
 if(cmp_sum(MINC,sl,el)>=0){ls=MINC;le=0.0;}else{ls=sl;le=el;}
 if(cmp_sum(MAXC,sh,eh)<=0){hs=MAXC;he=0.0;}else{hs=sh;he=eh;}
 for(int i=0;i<2;i++)if(!std::isfinite(mid[i]))return E_STATE;
 for(int i=0;i<4;i++)if(!std::isfinite(sb[i]))return E_BOXV;
 double out[2];if(table_box(s,mid,sb,out))return E_NOINPUT;
 double lo=(ls>out[0])?ls:out[0],hi=(hs<out[1])?hs:out[1];    // float(domain) = its TwoSum head
 if(lo>hi)return E_NOINPUT;
 // A = max(domain lo, lo), Bc = min(domain hi, hi), exact
 double As,Ae,Bs,Be;
 if(cmp_sum(lo,ls,le)>0){As=lo;Ae=0.0;}else{As=ls;Ae=le;}
 if(cmp_sum(hi,hs,he)<0){Bs=hi;Be=0.0;}else{Bs=hs;Be=he;}
 if(!recovery(s,sb,s->vi[I_BANDOK]!=0))return E_NOINPUT;
 s->keys.clear();
 for(const Piece&p:s->w1){
  Key k;
  if(cmp_sum(p.a,As,Ae)>0){k.ls=p.a;k.le=0.0;}else{k.ls=As;k.le=Ae;}
  if(cmp_sum(p.b,Bs,Be)<0){k.hs=p.b;k.he=0.0;}else{k.hs=Bs;k.he=Be;}
  double fl=k.le>0.0?up(k.ls):k.ls,fh=k.he<0.0?dn(k.hs):k.hs;
  if(!(fl<=fh))continue;
  // stable insertion by the key l - h (Python sorted(key=p[0]-p[1]))
  size_t at=s->keys.size();
  while(at>0){const Key&q=s->keys[at-1];double x[8]={k.ls,k.le,-k.hs,-k.he,-q.ls,-q.le,q.hs,q.he};if(exact_sign(x,8)<0)at--;else break;}
  s->keys.insert(s->keys.begin()+at,k);s->adm.insert(s->adm.begin()+at,Piece{fl,fh});
 }
 return s->adm.empty()?E_NOINPUT:0;
''',
    'static int tanks_admitted(': r'''
 s->adm.clear();
 double box[4],mid[2];make_box(c,box,mid);
 for(int j=0;j<2;j++)if(!std::isfinite(box[2*j])||!std::isfinite(box[2*j+1])||box[2*j]>box[2*j+1]||!(box[2*j]<=mid[j]&&mid[j]<=box[2*j+1]))return E_NOINPUT;
 double out[2];
#ifdef EKF_TIMING
 double t0=now_ns();
#endif
 if(table_box(s,mid,box,out))return E_NOINPUT;
#ifdef EKF_TIMING
 double t1=now_ns();TIMES[3]+=t1-t0;
#endif
 double lo=out[0],hi=out[1];
 if(!recovery(s,box,false))return E_NOINPUT;
#ifdef EKF_TIMING
 TIMES[4]+=now_ns()-t1;
#endif
 for(const Piece&p:s->w1){double a=std::max(lo,p.a),b=std::min(hi,p.b);if(a<=b)s->adm.push_back(Piece{a,b});}
 return s->adm.empty()?E_NOINPUT:0;
''',
    'static double select(': r'''
 double best=0.0;bool found=false;
 for(const Piece&p:s->adm){
#if SHIELD_REACTOR
  double u=(p.a>proposal)?p.a:proposal;u=(p.b<u)?p.b:u;          // min(max(proposal, lo), hi)
#else
  double u=(proposal>p.a)?proposal:p.a;u=(u<p.b)?u:p.b;          // min(b, max(a, proposal))
#endif
  if(!found||std::fabs(u-proposal)<std::fabs(best-proposal)){best=u;found=true;}
 }
 return best;
''',
    'extern "C" int ekf_observe(': r'''
 s->vi[I_PENDING]=0;
#ifdef EKF_TIMING
 double t_last=now_ns();
#endif
 if(s->gate.phase!=PHASE_idle)return E_STOPPED;
 if(packet_epoch!=s->vi[I_PEPOCH]+1)return E_STALE;
 for(int k=0;k<M;k++)if(!std::isfinite(v[k]))return E_INVALID;
 // the prior of the measured state (one-hold reading delay): the start for the first reading (epoch 0),
 // else the estimate one epoch older predicted over the input held since then (V_OBS)
 B x[N];int rc=packet_epoch==0?prior_start(s->vd+V_EST,x):s->cen_ok?prior_cached(s,x):predict(s->vd+V_EST,s->vd[V_OBS],x);
 if(rc)return rc;
 TMARK(0)
 // the residual y - H p exactly (H selects): r + t
 double r[M],t[M],w[M],rho[M],g[M];
 for(int j=0;j<M;j++){two_sum(v[j],-x[SEL[j]].v,r[j],t[j]);w[j]=std::fabs(r[j]);rho[j]=std::fabs(t[j]);}
 // an upper bound of the exact score (r+t)' S (r+t) (core.h's bound; the cross terms with
 // |S_ij| + |S_ji| as S need not be symmetric)
 for(int i=0;i<M;i++){double a=0.0;for(int j=0;j<M;j++)a+=SINV[i][j]*r[j];g[i]=a;}
 double e=0.0;for(int i=0;i<M;i++)e+=r[i]*g[i];
 double a1=0.0,a2=0.0,a3=0.0,sw=0.0;
 for(int i=0;i<M;i++){
  a1=add_up(a1,mul_up(w[i],std::fabs(g[i])));sw=add_up(sw,w[i]);
  for(int j=0;j<M;j++){
   a2=add_up(a2,mul_up(mul_up(w[i],SP[i][j]),w[j]));
   a3=add_up(a3,mul_up(rho[i],add_up(mul_up(SN2[i][j],w[j]),mul_up(SA[i][j],rho[j]))));
  }
 }
 double energy=up(e+add_up(add_up(add_up(mul_up(GM,a1),a2),a3),mul_up(UNDER_M,add_up(1.0,sw))));
 if(std::isnan(energy))energy=INFINITY;
 double updated=INFINITY;
 if(energy<INFINITY){double c=up(add_up(s->vd[V_CUSUM],energy)-DRIFT);if(!std::isnan(c))updated=c>0.0?c:0.0;}
 s->vd[V_ENERGY]=energy;s->vd[V_CUSUM]=updated;if(updated>s->vd[V_MAXC])s->vd[V_MAXC]=updated;
 if(!(updated<=THR)){s->vi[I_ALARM]=1;return E_ALARM;}
 // the correction p + K r (NumPy's order) and its check against p + K (r + t)
 double pt[N];
 for(int i=0;i<N;i++)pt[i]=x[i].v+kr(i,r);
 for(int i=0;i<N;i++){
  if(!std::isfinite(pt[i]))return E_NONFINITE;
  double c[2+2*M],d[2+2*M],y[2+2*M];
  c[0]=1.0;y[0]=x[i].v;
  for(int j=0;j<M;j++){c[1+j]=c[1+M+j]=KC[i][j];y[1+j]=r[j];y[1+M+j]=t[j];}
  c[1+2*M]=-1.0;y[1+2*M]=pt[i];for(int k=0;k<2+2*M;k++)d[k]=0.0;
  double a,b,bound;affine(2+2*M,c,d,y,0.0,0.0,a,b,bound);
  if(!(add_up(add_up(std::fabs(a),std::fabs(b)),bound)<=BUDGET))return E_CORRECTION;
 }
 for(int i=0;i<N;i++)s->vd[V_EST+i]=pt[i];
 s->vi[I_PEPOCH]=packet_epoch;s->vi[I_CHECKS]++;
#if SHIELD_REACTOR
 band_observe(s,v);band_advance(s,s->vd[V_HELD]);band_current(s);   // each reading measures z at its epoch: carried over the executed hold
#endif
 int64_t epoch=s->gate.step+1;
 Evidence ev=evidence_defaults();ev.packet_epoch=epoch;ev.alarm=s->vi[I_ALARM]!=0;
 s->gate=transition_observe(s->gate,ev).state;mirror_gate(s);
 if(s->gate.phase!=PHASE_observed)return E_ACCEPT;
 s->vi[I_EPOCH]=epoch;
 TMARK(1)
{s->cen_ok=false;int rc=predict(s->vd+V_EST,s->vd[V_HELD],s->cen);if(rc)return rc;for(int i=0;i<N;i++)s->vd[V_CEN+i]=s->cen[i].v;s->cen_ok=true;}   // the box centre: the estimate predicted over the executed hold
#if SHIELD_REACTOR
 s->shield_rc=reactor_admitted(s,s->vd+V_CEN,s->vd[V_HELD]);
#else
 s->shield_rc=tanks_admitted(s,s->vd+V_CEN);
#endif
 s->vi[I_SHIELD]=s->shield_rc;
 TMARK(2)
 return 0;
''',
    'extern "C" int ekf_decide(': r'''
 if(s->gate.phase!=PHASE_observed)return E_CERTIFY;
#if !SHIELD_REACTOR
 if(!std::isfinite(proposal))return E_NOINPUT;
#endif
 if(s->shield_rc)return s->shield_rc;
 double action=select(s,proposal),held=s->vd[V_HELD];
 if(!std::isfinite(action))return E_ACTION;
 if((HAS_LOW&&action<LOW)||(HAS_HIGH&&action>HIGH)||(HAS_SLEW&&std::fabs(action-held)>SLEW))return E_RANGE;
#if SHIELD_REACTOR
 bool admitted=false;for(const Piece&p:s->adm)if(p.a<=action&&action<=p.b){admitted=true;break;}
#else
 bool admitted=select(s,action)==action;
#endif
 if(!admitted)return E_FACTS;
 int64_t epoch=s->vi[I_EPOCH];
 Evidence ev=evidence_defaults();ev.check_epoch=epoch;ev.candidate_action=token(action);ev.shield_ok=true;
 ev.endpoint_ok=admitted;ev.actuator_ok=true;ev.enclosure_ok=admitted;
 s->gate=transition_certify(s->gate,ev).state;mirror_gate(s);
 if(s->gate.phase!=PHASE_checked)return E_CERTIFY;
 Evidence ex;ex.bundle_ok=false;ex.initialization_ok=false;ex.binding_ok=true;ex.alarm=false;ex.packet_epoch=0;ex.check_epoch=0;
 ex.shield_ok=false;ex.candidate_action=0;ex.action_finite=true;ex.dispatch_epoch=epoch;ex.delivered_action=token(action);
 ex.endpoint_ok=false;ex.actuator_ok=false;ex.enclosure_ok=false;
 Transition t=transition_execute(s->gate,ex);
 if(!t.authorized)return E_AUTHORIZE;
 s->prev_held=held;s->prev_obs=s->vd[V_OBS];s->prev_disp=s->vi[I_DISPATCH];s->prev_interv=s->vi[I_INTERV];
 s->gate=t.state;mirror_gate(s);
 s->vd[V_ACTION]=action;s->vd[V_PROP]=proposal;s->vd[V_HELD]=action;s->vd[V_OBS]=held;   // V_OBS: the input of the hold the next reading closes
 s->vi[I_DISPATCH]++;s->vi[I_INTERV]+=std::fabs(action-proposal)>1e-7;
 s->vi[I_PENDING]=1;
 return 0;
''',
    'extern "C" void ekf_halt(': r'''
 if(s->vi[I_PENDING]){s->vd[V_HELD]=s->prev_held;s->vd[V_OBS]=s->prev_obs;s->vi[I_DISPATCH]=s->prev_disp;s->vi[I_INTERV]=s->prev_interv;s->vi[I_PENDING]=0;}
 s->gate.phase=PHASE_halted;mirror_gate(s);s->vi[I_REFUSE]++;
''',
    'extern "C" State*ekf_create(': r'''
 State*s=new State();
 std::memset(s->vd,0,sizeof(s->vd));std::memset(s->vi,0,sizeof(s->vi));
 s->lookup=lookup;s->table=table;s->edges[0]=e0;s->edges[1]=e1;s->ne[0]=n0;s->ne[1]=n1;s->offsets=offsets;s->pieces=pieces;
 s->adm.reserve(64);s->w1.reserve(256);s->w2.reserve(256);s->keys.reserve(64);s->mres.reserve(256);s->shield_rc=0;s->tc=false;s->memo=false;s->rows=false;
#if SHIELD_REACTOR
 s->le_lo.resize(n0);s->le_hi.resize(n0);
 for(int64_t i=0;i<n0;i++){I p=imul(LAM,I{e0[i],e0[i]});s->le_lo[i]=p.lo;s->le_hi[i]=p.hi;}
#endif
 for(int n=0;n<8;n++){s->zok[n]=false;s->bxok[n]=false;}
 return s;
''',
    'extern "C" void ekf_cells(': r'''
 for(int64_t i=0;i+1<n0;i++)for(int64_t k=0;k+1<n1;k++){
  double b[4]={e0[i],e0[i+1],e1[k],e1[k+1]},m[2]={(b[0]+b[1])/2,(b[2]+b[3])/2},o[2]={0.0,0.0};
  int64_t c=i*(n1-1)+k;int r=lookup(table,m,b,o);rc[c]=r!=0;lo[c]=o[0];hi[c]=o[1];
 }
''',
    'extern "C" void ekf_rows(': r'''
 int64_t r0=n0-1,r1=n1-1;
 for(int64_t i=0;i<r0;i++){
  nsp[i*(r1+1)]=0;
  for(int64_t k=0;k<r1;k++){
   int64_t c=i*r1+k,cnt=offsets[c+1]-offsets[c];
   nsp[i*(r1+1)+k+1]=nsp[i*(r1+1)+k]+(cnt!=1);
   sa[i*r1+k]=cnt==1?pieces[2*offsets[c]]:-INFINITY;sb[i*r1+k]=cnt==1?pieces[2*offsets[c]+1]:INFINITY;
  }
 }
 for(int l=1;l<levels;l++)for(int64_t i=0;i<r0;i++)for(int64_t k=0;k+(1<<l)<=r1;k++){
  const double*pa=sa+((int64_t)(l-1)*r0+i)*r1,*pb=sb+((int64_t)(l-1)*r0+i)*r1;
  sa[((int64_t)l*r0+i)*r1+k]=std::max(pa[k],pa[k+(1<<(l-1))]);sb[((int64_t)l*r0+i)*r1+k]=std::min(pb[k],pb[k+(1<<(l-1))]);
 }
''',
    'extern "C" void ekf_set_cells(': r'''
 s->te[0]=e0;s->te[1]=e1;s->tn[0]=n0;s->tn[1]=n1;s->clo=lo;s->chi=hi;s->crc=rc;s->tc=true;
''',
    'extern "C" void ekf_set_rows(': r'''s->rows=true;s->levels=levels;s->nsp=nsp;s->sa=sa;s->sb=sb;''',
    'extern "C" void ekf_load(': r'''
 for(int i=0;i<N;i++)s->vd[V_EST+i]=est[i];
 s->vd[V_HELD]=held;s->vd[V_OBS]=held;s->vd[V_CUSUM]=0.0;s->vd[V_ENERGY]=0.0;s->vd[V_MAXC]=0.0;
 s->vi[I_PEPOCH]=-1;s->vi[I_ALARM]=0;s->cen_ok=false;
 s->gate.phase=gate[0];s->gate.step=gate[1];s->gate.verified=gate[2]!=0;s->gate.estimate_epoch=gate[3];s->gate.checked_epoch=gate[4];s->gate.checked_action=(uint64_t)gate[5];
 mirror_gate(s);
''',
    'extern "C" int ekf_initialize(': r'''
#if SHIELD_REACTOR
 for(int n=0;n<NOBS;n++){s->Z[n][0]=z0[0];s->Z[n][1]=z0[1];s->zok[n]=true;s->bx[n][0]=I{box[0],box[1]};s->bx[n][1]=I{box[2],box[3]};s->bxok[n]=true;}
 (void)held;   // the observers start at the start (Band(reset_hold=False)): the first reading measures it
#endif
 Evidence ev=evidence_defaults();ev.initialization_ok=true;
 s->gate=transition_initialize(s->gate,ev).state;mirror_gate(s);
 return s->gate.phase==PHASE_idle?0:E_INIT;
''',
    'extern "C" void ekf_warm(': r'''
 for(int k=0;k<2;k++){State*t=new State(*s);if(!ekf_observe(t,packet_epoch,v))ekf_decide(t,proposal);delete t;}
''',
}

HEAD = {
    'static inline void two_sum(': r'''s=a+b;double z=s-a;e=(a-(s-z))+(b-z);''',
    'static inline void split(': r'''double c=134217729.0*a;h=c-(c-a);l=a-h;''',
    'static inline void two_prod(': r'''p=a*b;double ah,al,bh,bl;split(a,ah,al);split(b,bh,bl);e=((ah*bh-p)+ah*bl+al*bh)+al*bl;''',
    'static inline double up(': r'''
 if(x>=0.0&&x<INFINITY){uint64_t b=bits_of(x);if(b>>63)b=0;return of_bits(b+1);}
 if(x<0.0)return std::nextafter(x,INFINITY);
 return x;
''',
    'static inline double dn(': r'''return -up(-x);''',
    'static inline double add_up(': r'''return up(a+b);''',
    'static inline double mul_up(': r'''return up(a*b);''',
    'static inline double upp(': r'''return of_bits(bits_of(x)+1);''',
    'static inline double addp(': r'''return upp(a+b);''',
    'static inline double mulp(': r'''return upp(a*b);''',
    'static inline double rho_mul(': r'''return upp(UU*std::fabs(v)+ETA);''',
    'static inline double rho_add(': r'''return upp(UU*std::fabs(v));''',
    'static inline void affine(': r'''
 p=c0;s=0.0;double z=0.0,w=d0;int used=0;
 for(int k=0;k<K;k++){
  if(c[k]==0.0&&d[k]==0.0)continue;
  double h,e,q;two_prod(c[k],y[k],h,e);two_sum(p,h,p,q);s=s+(q+e);used++;
  z=add_up(z,add_up(std::fabs(q),std::fabs(e)));
  if(d[k]!=0.0)w=add_up(w,mul_up(d[k],std::fabs(y[k])));
  if(std::fabs(h)<0x1p-900)w=add_up(w,0x1p-890);
 }
 bound=add_up(mul_up(GAMMA[used],z),w);
''',
    'static void exp_encl(': r'''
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
''',
    'static inline B bmulc(': r'''double v=c*y.v;return B{v,addp(mulp(std::fabs(c),y.r),rho_mul(v))};''',
    'static inline B bmul(': r'''double v=x.v*y.v;return B{v,addp(addp(mulp(std::fabs(x.v),y.r),mulp(std::fabs(y.v),x.r)),addp(mulp(x.r,y.r),rho_mul(v)))};''',
    'static inline B badd(': r'''double v=x.v+y.v;return B{v,addp(addp(x.r,y.r),rho_add(v))};''',
    'static inline B badd0(': r'''return B{0.0+t.v,t.r};''',
    'static int bpow(': r'''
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
''',
    'static int bexp(': r'''
 double y=EXP(a.v);
 if(std::isinf(y)&&std::isfinite(a.v))return E_EXPOVER;
 if(!std::isfinite(a.v)||!(a.r<=0.5)){out=B{y,INFINITY};return 0;}
 double lo,hi;exp_encl(a.v,lo,hi);
 double hb=mulp(hi,addp(1.0,addp(a.r,mulp(a.r,a.r))));
 double om=dn(1.0-a.r),lb=om>0.0?dn(lo*om):0.0;if(!(lb>=0.0))lb=0.0;
 out=B{y,std::max(up(hb-y),up(y-lb))};
 return 0;
''',
    'static inline B bsqrt(': r'''
 double m=(0.0>a.v)?0.0:a.v,y=std::sqrt(m);
 double lo=dn(a.v-a.r),hi=up(a.v+a.r);
 double slo=lo>0.0?dn(std::sqrt(lo)):0.0;if(!(slo>=0.0))slo=0.0;
 double shi=hi>0.0?up(std::sqrt(hi)):0.0;
 return B{y,std::max(up(y-slo),up(shi-y))};
''',
    'static inline I iadd(': r'''return I{dn(a.lo+b.lo),up(a.hi+b.hi)};''',
    'static inline I isub(': r'''return I{dn(a.lo-b.hi),up(a.hi-b.lo)};''',
    'static inline I imul(': r'''
 double p1=a.lo*b.lo,p2=a.lo*b.hi,p3=a.hi*b.lo,p4=a.hi*b.hi;
 return I{dn(std::min(std::min(p1,p2),std::min(p3,p4))),up(std::max(std::max(p1,p2),std::max(p3,p4)))};
''',
    'static inline I idivp(': r'''   // b.lo > 0
 double q1=a.lo/b.lo,q2=a.lo/b.hi,q3=a.hi/b.lo,q4=a.hi/b.hi;
 return I{dn(std::min(std::min(q1,q2),std::min(q3,q4))),up(std::max(std::max(q1,q2),std::max(q3,q4)))};
''',
}

LAYOUT = r'''enum{V_EST=0,V_CUSUM=N,V_ENERGY,V_HELD,V_OBS,V_MAXC,V_ACTION,V_BLO,V_BHI,V_PROP,V_CEN,VD=V_CEN+N};
enum{I_PHASE=0,I_STEP,I_VERIFIED,I_EEPOCH,I_CEPOCH,I_CACTION,I_PEPOCH,I_ALARM,I_DISPATCH,I_INTERV,I_REFUSE,I_CHECKS,
     I_BANDOK,I_EPOCH,I_PENDING,I_SHIELD,VI};'''
HEAD_CONSTANTS = r'''static const double UU=0x1.0000000000001p-53,ETA=0x1p-1074;'''
HEAD_LIBM = r'''static double (*volatile POW)(double,double)=::pow;
static double (*volatile EXP)(double)=::exp;'''
