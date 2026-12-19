"""Stratified source-controller data; whole-rollout holdouts and explicit grid quotas."""
import copy,json,math
from pathlib import Path
from collections import Counter
from contextvars import ContextVar
from types import SimpleNamespace
import numpy as np
from clarity.paths import ROOT as REPO
from .utils import sha,save
from clarity.initialization.sysml_teacher import Teacher

OPTIONS=ContextVar('oracle_collection_options',default={})


def sampling(name):
    """The model's pretraining sampling settings (design file, training.pretraining.sampling):
    strata, counts and probe spreads. density multiplies every per-stratum point count (rollout
    stage samples and independent probes); the number of full teacher rollouts is unchanged."""
    from clarity.design import training
    return training(name)['pretraining']['sampling']
from clarity.pendulum.observation_scales import observation_scales
SCALES=observation_scales()
from clarity.uniform_model import model_path
# The model of each method these collectors implement (clarity.methods: detected from the SysML).
from functools import lru_cache
from clarity.methods import only as _only, recovery
_method = lru_cache(None)(recovery)
_FREE, _EXPINV, _CENTRED = _only('free-coordinate'), _only('exp-inverse'), _only('centred')
PENDULUM=model_path(_FREE)


def new_pendulum(seed):
    from continuous_env import ContinuousSysMLEnv
    from clarity.pendulum.shield_factory import make_pendulum_shield
    shield=make_pendulum_shield(PENDULUM,**OPTIONS.get())
    # The episode length: the SysML episode deadline in control steps (as runtime_adapters does).
    from clarity.uniform_model import load
    source=load(PENDULUM);deadline=source.value('controller::episodeDeadlineSeconds',exact_value=True)/source.value('plant::stepDurationSeconds',exact_value=True)
    if deadline.denominator!=1:raise ValueError('pendulum deadline must be a whole number of steps')
    env=ContinuousSysMLEnv(str(PENDULUM),dt=float(shield.h),max_steps=int(deadline),phase=2,rng_seed=seed,
        terminate_on_violation=False,terminating_metadata=frozenset({'Prohibition'}),observation_scales=SCALES)
    shield.configure_environment(env)
    return env,shield


def FirstOrderDevice(name):
    from clarity.prepared_devices.shield import make_device_shield
    return make_device_shield(name,**OPTIONS.get())


def reactor_model():
    from clarity.cstr.model import ReactorModel
    m=ReactorModel()
    for name,value in OPTIONS.get().items():setattr(m,name,value)
    return m

_TEACHERS={}
def teacher(name):
    """The model's pretraining teacher, derived from its SysML (clarity/initialization/sysml_teacher.py)."""
    if name not in _TEACHERS:_TEACHERS[name]=Teacher(name)
    return _TEACHERS[name]

def reactor_teacher(raw,model):
    c,t,previous,target=map(float,raw)
    return teacher(_EXPINV).command((c,t),target,previous)

def coverage_array(values):
    a=np.asarray(values,float)
    return dict(minimum=a.min(0).tolist(),maximum=a.max(0).tolist(),
        quantiles=np.quantile(a,[0,.1,.25,.5,.75,.9,1],axis=0).tolist(),
        positive_counts=(a>0).sum(0).tolist(),negative_counts=(a<0).sum(0).tolist())

def keep_trajectory(samples,stratum,trajectory,store,counts,per_stage):
    # Temporal thirds include the whole rollout, rather than only the first
    # five adjacent decisions. No sample is duplicated across stages/splits.
    if len(samples)<3:raise RuntimeError('trajectory too short for stage coverage')
    for stage,indices in enumerate(np.array_split(np.arange(len(samples)),3)):
        selected=indices[np.unique(np.linspace(0,len(indices)-1,min(per_stage,len(indices))).astype(int))]
        for i in selected:
            obs,action,raw=samples[int(i)]
            store.append((obs,action,raw,trajectory,stratum,stage))
            counts[f'{stratum}/stage-{stage}']+=1

def pendulum_bank(seed,repetitions,probe=False):
    from clarity.pendulum.scenarios import scenario_bank,STATE_KEYS,TARGET,region_value,first_decision_state
    from clarity.facts import facts;_F=facts(_FREE)
    rng=np.random.default_rng(seed);bank=[];S=sampling(_FREE)
    low,high=S['target_degrees'];span=high-low;bins=S['target_bins'];density=S['density']
    # Each repetition contains every family x magnitude bin x direction.
    for rep in range(repetitions):
        block=scenario_bank(S['bank_size'],seed+rep*97,'training')
        for row in block:
            b=min(bins-1,int((abs(row['target_degrees'])-low)/span*bins))
            row=copy.deepcopy(row)
            row['stratum']=f'{row["family"]}/sign-{int(row["target_degrees"]>0)}/target-{b}'
            row['scenario_id']=f'{seed}-{rep}-{row["scenario_id"]}'
            bank.append(row)
    if probe:
        # Independent local physical/observer coordinates remove the strong
        # correlations of a single settling trajectory. These are data-only
        # certified reset probes, not changes to PPO/evaluation resets.
        arm_lo,arm_hi=S['probe_arm_offset_degrees'];tilt=S['probe_pendulum_degrees'];rate=S['probe_rate']
        for b in range(bins):
            for sign in (-1,1):
                for j in range(S['probes_per_bin_sign']*density):
                    target=sign*math.radians(low+span*(b+rng.random())/bins)
                    # per state, in SysML order (clarity.facts): the tracked state near the target, the
                    # bounded state tilted, every other state a rate
                    state=[]
                    for k in _F['states']:
                        if k==_F['tracked']:state.append(target+math.radians(rng.choice([-1,1])*rng.uniform(arm_lo,arm_hi)))
                        elif k in _F['bounds']:state.append(math.radians(rng.uniform(-tilt,tilt)))
                        else:state.append(rng.uniform(-rate,rate))
                    values=dict(zip(STATE_KEYS,state));values[TARGET]=target
                    for r in _F['readings']:values[r['attribute']]=state[_F['states'].index(r['state'])]   # the sensor's memory at the true state
                    bank.append(dict(scenario_id=f'{seed}-local-{b}-{sign}-{j}',family='local_probe',
                        stratum=f'local_probe/sign-{int(sign>0)}/target-{b}',overrides=values))
    return bank

def collect_pendulum(split,seed):
    T=teacher(_FREE);fields=[k.split('::')[-1] for k in T.keys];S=sampling(_FREE)
    bank=pendulum_bank(seed,S['bank_repetitions'][split],probe=True)
    env,shield=new_pendulum(seed);store=[];counts=Counter();rows=[]
    try:
        for trajectory,scenario in enumerate(bank):
            env._sample_scenario=lambda row=scenario:dict(row['overrides'])
            obs=env.reset();samples=[];overrides=0;info={}
            limit=S['rollout_steps'] if scenario['family']!='local_probe' else S['probe_steps']
            for step in range(limit):
                inputs=env.raw_model_inputs
                proposal=T.command([inputs[k] for k in fields],inputs[T.target_name])
                action,_,_=shield.select_for_env(proposal,env)
                raw=np.asarray(obs)*np.asarray(list(SCALES.values()))
                following,_,done,info=env.step([action])
                delivered=float(env.process_state[shield.executed_key])
                if info['error'] or info['evaluation_errors'] or info['unsafe_executed']:
                    raise RuntimeError('unsafe/error oracle sample: '+str(info['error']))
                samples.append((list(map(float,obs)),delivered,raw.tolist()));obs=following
                overrides+=int(abs(delivered-proposal)>shield.comparison_abs_tol)
                if done:break
            keep_trajectory(samples,scenario['stratum'],trajectory,store,counts,S['rollout_samples_per_stage']*S['density'])
            rows.append(dict(id=scenario['scenario_id'],stratum=scenario['stratum'],steps=len(samples),
                success=info.get('outcome')=='SUCCESS',overrides=overrides))
            if trajectory%32==0:print('collect pendulum',split,trajectory,len(bank),flush=True)
    finally:env.close()
    expected=[f'{family}/sign-{s}/target-{b}/stage-{stage}'
        for family in ('nominal_rest','displaced_arm','tilted_pendulum','moving_start','local_probe')
        for s in (0,1) for b in range(S['target_bins']) for stage in range(3)]
    return store,counts,rows,expected

def collect_reactor(split,seed):
    from clarity.cstr.model import ReactorModel
    from clarity.cstr.policy import normalize_observation
    from clarity.numpy_backend.sysml_sim import SysMLSim
    model=reactor_model();env=SysMLSim(_EXPINV,seed=seed)
    from clarity.taylor_lookup.adapters import FirstOrderReactor;shield=FirstOrderReactor(model)
    rng=np.random.default_rng(seed);store=[];counts=Counter();rows=[];trajectory=0
    reads=lambda r:[r[k] for k in model.policy_inputs]   # the SysML controller's inputs
    # The SysML target range in equal bins, and the SysML coolant limits.
    S=sampling(_EXPINV);bins=S['target_bins'];density=S['density']
    target_lo,target_hi=model.target_range;target_bin_width=(target_hi-target_lo)/bins;l=model.limits
    try:
        for b in range(bins):
            for rep in range(S['rollout_repetitions'][split]):
                target=target_lo+target_bin_width*(b+rng.random())
                if split=='train' and rep==0 and b in (0,bins-1):target=target_lo if b==0 else target_hi
                reading=env.reset({model.target_field:target});samples=[];overrides=0
                for step in range(model.max_steps):
                    x,previous=env.state,env.executed;raw=[x[0],x[1],previous,target]
                    command=reactor_teacher(raw,model);observation=normalize_observation(reads(reading),model).tolist()
                    certificate=shield.select(x,command,previous)
                    if not shield.accepts(x,previous,certificate.coolant,certificate.endpoint,certificate.ideal_lower,certificate.ideal_upper):
                        raise RuntimeError('reactor oracle certificate rejected')
                    reading,info=env.step(certificate.coolant)
                    if info['unsafe_executed']:raise RuntimeError('reactor oracle collection failed: '+str(info['violated_requirements']))
                    samples.append((observation,float(certificate.coolant),list(map(float,raw))))
                    overrides+=int(certificate.overridden)
                    if env.completed:break
                if not env.completed:raise RuntimeError('reactor teacher failed target '+str(target))
                stratum=f'rollout/target-{b}';keep_trajectory(samples,stratum,trajectory,store,counts,S['rollout_samples_per_stage']*density)
                rows.append(dict(id=f'{seed}-{trajectory}',stratum=stratum,steps=len(samples),success=True,overrides=overrides));trajectory+=1
            # One-step source transitions from local safe physical states give
            # both signs of tracking error and independent thermal/actuator
            # coordinates. A complete probe is assigned to exactly one split.
            # Quotas cover all 12 target bins and both error signs.
            for sign in (-1,1):
                accepted=0;attempts=0
                c_lo,c_hi=S['probe_concentration_offset']
                while accepted<S['probes_per_bin_sign']*density:
                    attempts+=1
                    if attempts>S['probe_attempts']*density:raise RuntimeError('reactor local-probe quota failed')
                    target=target_lo+target_bin_width*(b+rng.random());c=target+sign*rng.uniform(c_lo,c_hi)
                    # Near the teacher's reference temperature for (c, target), the coolant that
                    # holds that temperature steady (both from the SysML balances).
                    T=teacher(_EXPINV);t=T.reference((c,0.),target)[0]+rng.uniform(-S['probe_temperature_kelvin'],S['probe_temperature_kelvin'])
                    eq=T.input_for((c,t),0.)
                    step=l.slew
                    previous=min(l.input[1],max(l.input[0],eq+rng.uniform(-step,step)))
                    raw=[c,t,previous,target]
                    if model.unsafe((c,t)):continue
                    try:certificate=shield.select((c,t),reactor_teacher(raw,model),previous)
                    except RuntimeError:continue
                    if not shield.accepts((c,t),previous,certificate.coolant,certificate.endpoint,certificate.ideal_lower,certificate.ideal_upper):
                        raise RuntimeError('reactor probe certificate failed')
                    if model.unsafe(certificate.endpoint):raise RuntimeError('reactor probe endpoint unsafe')
                    stratum=f'local_probe/sign-{int(sign>0)}/target-{b}'
                    store.append((normalize_observation(raw,model).tolist(),certificate.coolant,raw,trajectory,stratum,0))
                    counts[stratum+'/stage-0']+=1;accepted+=1;trajectory+=1
                rows.append(dict(id=f'{seed}-local-{b}-{sign}',stratum=stratum,examples=accepted,attempts=attempts))
            print('collect reactor',split,b+1,bins,flush=True)
    finally:env.close()
    expected=[f'rollout/target-{b}/stage-{stage}' for b in range(bins) for stage in range(3)]
    expected += [f'local_probe/sign-{s}/target-{b}/stage-0' for b in range(bins) for s in (0,1)]
    return store,counts,rows,expected

def motor_teacher(state,target,model):
    """The teacher's armature voltage in the policy's action coordinates (voltage / supply)."""
    return float(np.clip(teacher(_CENTRED).command(state,target)/model.V,-1,1))

def motor_env():
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.shield_factory import make_motor_shield
    class Samples:
        def __init__(self):
            self.base=self;self.model=MotorModel();self.shield=make_motor_shield(self.model,**OPTIONS.get())
            self.derivative_scale=abs(self.model.A[0,1])*self.model.I
        def observation(self):
            m=self.model
            return np.array([(self.target-self.state[0])/m.scale[0],self.integral/m.scale[0],self.derivative/self.derivative_scale,
                self.state[1]/m.I,self.volts/m.scale[3],self.target/m.scale[0]],np.float32)
        def reset(self,target,start):
            self.target=float(target);self.state=np.array([start,0.]);self.integral=self.volts=self.derivative=0.
            self.steps=self.dwell=0;self.done=False
            return self.observation()
        def step(self,action):
            before=self.state.copy();selected,overridden=self.shield.select(before,float(action[0]))
            self.state,self.volts=self.model.transition(before,selected)
            self.integral+=self.model.h*(self.target-before[0]);self.derivative=(before[0]-self.state[0])/self.model.h
            self.steps+=1
            band=max(abs(before[0]-self.target),abs(self.state[0]-self.target))<=float(self.model.task.tolerance)
            self.dwell=self.dwell+1 if band else 0;self.done=self.steps>=self.model.max_steps
            info=dict(unsafe=abs(self.state[1])>self.model.I,success=self.dwell>=self.model.hold_steps,
                selected_action=selected,overridden=overridden)
            return self.observation(),0.,self.done,info
    return Samples()

def collect_motor(split,seed):
    from clarity.numpy_backend.sysml_sim import SysMLSim
    env=motor_env();model=env.base.model;shield=env.base.shield;sim=SysMLSim(_CENTRED)
    speed_scale,current_scale=float(model.parameters.speed_scale),float(model.parameters.current_scale)
    from clarity.facts import facts;from fractions import Fraction
    _f=facts(_CENTRED);_i=_f['states'].index(_f['tracked'])
    start_lo,start_hi=min(float(Fraction(g[_i][0])) for g in _f['start_groups']),max(float(Fraction(g[_i][1])) for g in _f['start_groups'])
    # The SysML target range: the normalized reference range times the speed scale.
    target_lo,target_hi=(float(v)*speed_scale for v in (model.reference.low,model.reference.high))
    S=sampling(_CENTRED);sb,tb_,cb=S['start_bins'],S['target_bins'],S['current_bins'];density=S['density']
    target_bin_width=(target_hi-target_lo)/tb_
    rng=np.random.default_rng(seed);store=[];counts=Counter();rows=[];trajectory=0
    for start_bin in range(sb):
        for target_bin in range(tb_):
            # Teacher starts within the SysML start range (eight equal bins).
            start=start_lo+(start_hi-start_lo)/sb*(start_bin+rng.random());target=target_lo+target_bin_width*(target_bin+rng.random())
            # The motor's whole SysML system in the generic simulator; the observation reads its sensor.
            reading=sim.reset({model.speed_field:start,model.target_field:target/speed_scale})
            w,cur=reading[model.speed_reading]*speed_scale,reading[model.current_reading]*current_scale
            integral=derivative=0.;volts=sim.executed;samples=[];overrides=0
            for step in range(model.max_steps):
                x=sim.state
                obs=[(target-w)/model.scale[0],integral/model.scale[0],derivative/env.base.derivative_scale,
                     cur/model.I,volts/model.scale[3],target/model.scale[0]]
                raw=[*x,target,integral,volts]
                selected,overridden=shield.select(x,motor_teacher(x,target,model))
                reading,info=sim.step(selected)
                if info['unsafe_executed']:raise RuntimeError('unsafe motor teacher execution')
                samples.append((list(map(float,obs)),selected,raw));overrides+=int(overridden)
                wn=reading[model.speed_reading]*speed_scale;integral+=model.h*(target-w);derivative=(w-wn)/model.h
                w,cur,volts=wn,reading[model.current_reading]*current_scale,sim.executed
                if sim.completed:break
            if not sim.completed:raise RuntimeError('motor teacher did not stabilize sourced task')
            stratum=f'rollout/start-{start_bin}/target-{target_bin}'
            keep_trajectory(samples,stratum,trajectory,store,counts,S['rollout_samples_per_stage']*density)
            rows.append(dict(stratum=stratum,trajectory=trajectory,steps=len(samples),success=True,overrides=overrides));trajectory+=1
        print('motor rollouts',split,start_bin+1,sb,flush=True)
    # Independent state probes cover speed, target and signed current. History
    # features span their source scales while the instantaneous derivative is
    # calculated from the actual motor dynamics.
    # A stratum the recovery region does not reach (its quota not met within the design's attempts,
    # every probe being inside the region) is reported as unreachable and not required.
    frac,ifrac=S['probe_current_fraction'],S['probe_integral_fraction'];unreachable=set()
    for wb in range(tb_):
        for tb in range(tb_):
            for ib in range(cb):
                stratum=f'probe/speed-{wb}/target-{tb}/current-{ib}'
                accepted=attempts=0
                while accepted<S['probes_per_stratum']*density:
                    attempts+=1
                    if attempts>S['probe_attempts']*density:unreachable.add(stratum);break
                    # Probe speeds and targets over the SysML target range.
                    w=target_lo+target_bin_width*(wb+rng.random());target=target_lo+target_bin_width*(tb+rng.random())
                    current=model.I*(-frac+2*frac*(ib+rng.random())/cb)
                    # Probe states inside the shield recovery region only (as with the old region).
                    if not _motor_region_inside(w,current):continue
                    integral=rng.uniform(-ifrac,ifrac)*model.scale[0]
                    volts=rng.uniform(-model.V,model.V)
                    raw=[w,current,target,integral,volts]
                    obs=[(target-w)/model.scale[0],integral/model.scale[0],
                        -(model.A[0,0]*w+model.A[0,1]*current)/env.base.derivative_scale,
                        current/model.I,volts/model.scale[3],target/model.scale[0]]
                    action,_=shield.select((w,current),motor_teacher((w,current),target,model))
                    endpoint,_=model.transition((w,current),action)
                    if abs(endpoint[1])>model.I:raise RuntimeError('motor probe unsafe')
                    store.append((obs,action,raw,trajectory,stratum,0));trajectory+=1;accepted+=1;counts[stratum+'/stage-0']+=1
                rows.append(dict(stratum=stratum,examples=accepted,attempts=attempts,unreachable=stratum in unreachable))
    if unreachable:print('motor probe strata outside the recovery region:',len(unreachable),sorted(unreachable),flush=True)
    expected=[f'rollout/start-{wb}/target-{tb}/stage-{stage}' for wb in range(sb) for tb in range(tb_) for stage in range(3)]
    expected += [f'probe/speed-{wb}/target-{tb}/current-{ib}/stage-0' for wb in range(tb_) for tb in range(tb_) for ib in range(cb)
                 if f'probe/speed-{wb}/target-{tb}/current-{ib}' not in unreachable]
    return store,counts,rows,expected

def _motor_region_inside(w,current):
    from clarity.dc_motor.taylor_recovery import value
    from fastq import Q
    return value((Q.from_float(float(w)),Q.from_float(float(current))))<=1

def collect_device(name,split,seed):
    from clarity.prepared_devices.shield import GuardedDevice
    from clarity.prepared_devices.policy import observation
    shield=FirstOrderDevice(name);env=GuardedDevice(shield);model=env.model
    rng=np.random.default_rng(seed);store=[];counts=Counter();rows=[];trajectory=0
    # Rollouts from the SysML start set. A model that declares one start (no start groups)
    # has one rollout, in the training split: a repeated start repeats the same rollout.
    S=sampling(name);density=S['density'];xbins,ybins,tbins=S['probe_bins']
    number=S['rollouts'][split] if model.start_groups else (1 if split=='train' else 0)
    from clarity.numpy_backend.sysml_sim import SysMLSim
    sim=SysMLSim(name,seed=seed);names=[key.split(sim.source.system+'::',1)[1] for key in sim.source.state_keys]
    first,second=sim.env._obs_keys[:2];a,b,c,d=model.bounds
    for j in range(number):
        start=None
        if not (split=='train' and j==0):
            # Buck: a SysML start (start groups); tanks unchanged.
            start=model.draw_start(rng)   # the SysML start set
        reading=sim.reset(None if start is None else dict(zip(names,start)))
        initial=sim.state;samples=[];overrides=0;run=held=0
        for step in range(round(model.horizon/model.dt)):
            x=sim.state
            obs=[(reading[first]-(a+b)/2)/((b-a)/2),(reading[second]-model.target)/(d-c),min(1.,held*model.dt/model.hold),min(1.,step*model.dt/model.horizon)]
            raw=[*x,held*model.dt/model.hold,step*model.dt/model.horizon]
            decision=shield.decide(x,teacher(name).command(x,model.target),integrate=True)
            if not decision.accepted:raise RuntimeError('device teacher refused '+str(initial))
            reading,info=sim.step(decision.action)
            if info['unsafe_executed']:raise RuntimeError('device teacher unsafe '+str(initial))
            run=run+1 if reading.get('done') else 0;held=max(0,run-1)
            samples.append((obs,decision.action,raw));overrides+=int(decision.projected)
            if sim.completed:break
        if not sim.completed:raise RuntimeError('device teacher failed '+name+' '+str(initial))
        keep_trajectory(samples,'rollout',trajectory,store,counts,S['rollout_samples_per_stage']*density)
        rows.append(dict(stratum='rollout',trajectory=trajectory,steps=len(samples),success=True,initial=list(initial),overrides=overrides));trajectory+=1
    a,b,c,d=model.bounds
    if _method(name)=='offset':
        # Buck probes cover the shield's recovery region (the table refuses
        # outside it): stratum x = angle sector, y = equal-area ring of the
        # ellipse z'Wz <= 1 around its centre.
        import clarity.prepared_devices.buck_taylor_recovery as BR
        Wf=np.array([[float(v) for v in r] for r in BR.W]);Lc=np.linalg.cholesky(np.linalg.inv(Wf))
        centre=np.array([float(v) for v in BR.BuckTaylorRecovery(model).X0])
    if _method(name)=='concave':
        # Concave-method probes cover the shield's recovery union (the table refuses
        # outside it): stratum x = one of the union's recovery ellipsoids (their number from the
        # computed region, clarity.recovery_synthesis), y = equal-area ring.
        from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
        T_ell=[(np.array([float(v) for v in e.x0]),np.linalg.cholesky(np.linalg.inv(np.array([[float(v) for v in r] for r in e.W])))) for e in TanksTaylorRecovery(model).ellipses]
        xbins=len(T_ell)
    for xb in range(xbins):
        for yb in range(ybins):
            for time_bin in range(tbins):
                stratum=f'probe/x-{xb}/y-{yb}/time-{time_bin}';accepted=attempts=0
                while accepted<S['probes_per_stratum']*density:
                    attempts+=1
                    if attempts>S['probe_attempts']*density:raise RuntimeError('device coverage quota failed '+name+' '+stratum)
                    if _method(name)=='offset':
                        angle=2*math.pi*(xb+rng.random())/xbins;radius=math.sqrt((yb+rng.random())/ybins)
                        x,y=map(float,centre+Lc@np.array([radius*math.cos(angle),radius*math.sin(angle)]))
                    elif _method(name)=='concave':
                        x0,Lc=T_ell[xb];angle=2*math.pi*rng.random();radius=math.sqrt((yb+rng.random())/ybins)
                        x,y=map(float,x0+Lc@np.array([radius*math.cos(angle),radius*math.sin(angle)]))
                    else:x=a+(b-a)*(xb+rng.random())/xbins;y=c+(d-c)*(yb+rng.random())/ybins
                    fraction=(time_bin+rng.random())/tbins
                    env.state=(x,y);env.steps=int(fraction*round(model.horizon/model.dt))
                    env.held=int(rng.random()*model.hold/model.dt) if model.in_band(env.state) else 0
                    env.steps=max(env.steps,env.held)
                    decision=shield.decide(env.state,teacher(name).command(env.state,model.target),integrate=True)
                    if not decision.accepted:continue
                    if not model.safe(decision.next_state):raise RuntimeError('device probe unsafe')
                    raw=[x,y,env.held*model.dt/model.hold,env.steps*model.dt/model.horizon]
                    store.append((observation(env).tolist(),decision.action,raw,trajectory,stratum,0))
                    trajectory+=1;accepted+=1;counts[stratum+'/stage-0']+=1
                rows.append(dict(stratum=stratum,examples=accepted,attempts=attempts))
        print(name,'physical grid',split,xb+1,xbins,flush=True)
    # Extra settling samples independently cover dwell/time coordinates: the tracked state in the
    # completion band, the driven state near its SysML steady value for that tracked value.
    dbins,sbins=S['settling_bins'];track=S['settling_tracked_fraction'];offset=S['settling_driven_offset']
    T=teacher(name);iz,iy=T.keys.index(T.z),T.keys.index(T.y)
    for db in range(dbins):
        for tb in range(sbins):
            stratum=f'settling/dwell-{db}/time-{tb}'
            for _ in range(S['settling_per_stratum']*density):
                y=model.target+rng.uniform(-track,track)*model.tolerance
                x=T.steady(y)[iz]+rng.uniform(-offset,offset)
                env.state=(x,y);env.held=int((db+rng.random())/dbins*model.hold/model.dt)
                env.steps=int((tb+rng.random())/sbins*model.horizon/model.dt)
                env.steps=max(env.steps,env.held)
                decision=shield.decide(env.state,teacher(name).command(env.state,model.target),integrate=True)
                if not decision.accepted or not model.safe(decision.next_state):raise RuntimeError('settling probe failed')
                raw=[x,y,env.held*model.dt/model.hold,env.steps*model.dt/model.horizon]
                store.append((observation(env).tolist(),decision.action,raw,trajectory,stratum,0));trajectory+=1;counts[stratum+'/stage-0']+=1
    expected=[f'rollout/stage-{s}' for s in range(3)] if number else []
    expected += [f'probe/x-{xb}/y-{yb}/time-{tb}/stage-0' for xb in range(xbins) for yb in range(ybins) for tb in range(tbins)]
    expected += [f'settling/dwell-{db}/time-{tb}/stage-0' for db in range(dbins) for tb in range(sbins)]
    return store,counts,rows,expected
