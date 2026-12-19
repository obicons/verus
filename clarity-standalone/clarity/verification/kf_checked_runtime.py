"""Owned detector-to-actuator execution with checked numerical premises."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from dataclasses import dataclass
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math
import copy
import numpy as np
from flint import ctx
from .kf_dispatch import plain,canonical
from .kf_protocol import DispatchGate,action_token,transition,INPUT_TYPES
from .kf_certificate_replay import positive_inverse,mv,dot
from .kf_validated_flow import fq,ends,ValidatedPlant
from .kf_repair import matrix,upperfloat


class Rejected(RuntimeError):pass


@dataclass(frozen=True)
class SensorPacket:
    epoch:int
    values:tuple
    fields:tuple=()
    input_value:object=None


def source_start_memory(program,spec,state):
    """Sensor memory for a SysML #ScenarioInput start, or raise if the start
    is not allowed by the source #ScenarioConstraint constraints.

    The scenario starts from the source defaults; each plant #ScenarioInput
    takes the given start, and any other plant state must equal its declared
    value; each 'a == b' between two scenario inputs copies b into a;
    then every source scenario constraint must hold exactly."""
    from .linear_contract import evaluate
    policy=program.record['policy']
    scenario={k:Q(v) for k,v in policy['scenario_defaults'].items()}
    for key,value,declared in zip(spec['state_keys'],state,spec['initial_state']):
        if key in scenario:scenario[key]=Q(float(value))
        elif Q(float(value))!=Q(declared):
            # Not a #ScenarioInput: the start must be its declared value.
            raise ValueError('reset differs from the SysML initial conditions: '+key+' is not a #ScenarioInput')
    def copies(node):
        if node[0]=='and':return copies(node[1])+copies(node[2])
        if node[0]=='==' and node[1][0]==node[2][0]=='ref' and all(n[1].startswith('scenario:') for n in node[1:]):
            return [(node[1][1][9:],node[2][1][9:])]
        return []
    for node in policy['scenario_constraints']:
        for left,right in copies(node):scenario[left]=scenario[right]
    environment={'scenario:'+k:v for k,v in scenario.items()}
    if not all(evaluate(node,environment,Q) for node in policy['scenario_constraints']):
        raise ValueError('reset differs from the SysML initial conditions: not an allowed #ScenarioInput start')
    return [float(scenario.get(key,Q(v))) for key,v in zip(spec['memory_keys'],spec['initial_memory'])]


class SourceModelIO:
    """Trusted source reset, encoder timing and actuator conversion for tests."""
    def __init__(self,device,model,initial_state=None,*,previous_input=None):
        from .linear_binding import source_path
        from .linear_spec import extract_linear
        from .linear_kf import construct_kf,matrix
        path=source_path(model);spec=extract_linear(path,linear=True)
        expected=construct_kf(spec)
        matched=model.source_spec==spec and model.generated_kf==expected
        if hasattr(model,'Aq'):
            matched &= matrix(model.Aq)==matrix(spec['F']) and list(map(Q,model.Bq))==[Q(row[0]) for row in spec['G']]
            matched &= np.array_equal(model.M,np.array(matrix(expected['physical_phi']),float))
            matched &= np.array_equal(model.G,np.array([Q(row[0]) for row in expected['physical_gamma']],float))
            matched &= Q(model.hq)==Q(spec['period'])
        elif isinstance(getattr(model,'transition',None),np.ndarray):
            matched &= np.array_equal(model.transition,np.array(matrix(expected['A']),float))
            matched &= np.array_equal(model.control,np.array([Q(row[0]) for row in expected['B']],float))
        if not matched:raise ValueError('model coefficients differ from the recorded source')
        self.start_is_declared_default=True
        declared=model.initial_state
        if initial_state is not None and tuple(map(float,initial_state))!=tuple(map(float,declared)):
            # A start other than the default must be an allowed SysML
            # #ScenarioInput start; checked below against the source.
            self.start_is_declared_default=False
        else:initial_state=declared
        if tuple(map(fq,initial_state))!=tuple(map(Q,spec['initial_state'])):
            # A binary64 start that is not exactly the declared rational start
            # (the buck default 1.2 A, 5.7 V) is checked as an allowed SysML start.
            self.start_is_declared_default=False
        self.device=device;self.model=model;self.initial_state=tuple(initial_state)
        if not all(map(math.isfinite,self.initial_state)):raise ValueError('finite reset state required')
        declared_input=float(Q(model.source_spec['initial_input'][0]))
        if previous_input is not None and float(previous_input)!=declared_input:
            raise ValueError('previous input differs from the source reset')
        self.previous_input=declared_input
        self._plant=ValidatedPlant(device,self.model,self.initial_state);self.commits=0;self._owner=None
        from .linear_contract import SourceProgram
        self.program=SourceProgram(path,spec)
        if not self.start_is_declared_default:
            self.program.memory=source_start_memory(self.program,spec,self.initial_state)
        self.delay=self.program.record['sample_delay'];self._samples={};self._sensor_epoch=-1
        self._inputs={0:self.previous_input}
        self._packet=self._reading(0);self.initial_packet=self._packet;self.last_numerical_endpoint=None
    def _reading(self,epoch):
        if epoch in self._samples:return self._samples[epoch]
        values,errors=self._plant.read()
        if any(float(lo)!=float(hi) for lo,hi in map(ends,self._plant.state)):
            raise Rejected('source reading could not be certified correctly rounded')
        if epoch!=self._sensor_epoch+1:raise Rejected('source sampling order mismatch')
        packet=SensorPacket(epoch,self.program.sample(values,[self._inputs[epoch]]),self.program.fields,self._inputs[epoch])
        self._samples[epoch]=packet;self._sensor_epoch=epoch
        for old in list(self._samples):
            if old<epoch-self.delay-1:del self._samples[old]
        return packet
    def input_at(self,epoch):
        if epoch not in self._inputs:raise Rejected('source input history does not contain the measurement epoch')
        return self._inputs[epoch]
    @property
    def packet(self):return self._packet
    def bind(self,owner):
        if self._owner is not None:raise Rejected('source I/O is already owned')
        self._owner=owner
    def preview(self,action):
        action=float(action)
        if not math.isfinite(action):raise Rejected('finite action required')
        from .prepared_events import execute_bound_actuator
        from .linear_binding import source_path
        return float(execute_bound_actuator(source_path(self.model),action,scalar=float)[0])
    def commit(self,owner,action,expected):
        if owner is not self._owner:raise Rejected('source commit owner mismatch')
        executed=self.preview(action)
        if action_token(executed)!=action_token(expected):raise Rejected('source actuator changed the checked command')
        # Plant-side numerical evaluation is not evidence for admission.
        point,errors=self._plant.read()
        if any(float(lo)!=float(hi) for lo,hi in map(ends,self._plant.state)):
            raise Rejected('source numerical input conversion is not certified correctly rounded')
        from .linear_kf import point_map,matrix as exact_matrix
        physical=self.model.generated_kf
        endpoint=tuple(point_map(exact_matrix(physical['physical_phi']),point,exact_matrix(physical['physical_gamma']),[executed],physical['physical_offset']))
        old=list(self._plant.state);old_count=self._plant.commits
        memory=self.program.memory.copy();context=self.program.context.copy();samples=self._samples.copy();sensor_epoch=self._sensor_epoch
        inputs=self._inputs.copy();self._inputs[self.commits+1]=expected
        try:
            after_point=self._plant.advance(expected)
            if self.program.record['transition_sampling'] and self.delay:
                epoch=self.commits
                packet=SensorPacket(epoch,self.program.sample(point,[expected]),self.program.fields,expected)
                self._samples[epoch]=packet;self._sensor_epoch=epoch
                for old_epoch in list(self._samples):
                    if old_epoch<epoch-self.delay-1:del self._samples[old_epoch]
            else:
                following=self._reading(self.commits+1)
                packet=self._samples[max(0,self.commits+1-self.delay)]
            if self.program.received is None:self.program.stage_packet(self._packet.values)
            self.program.advance_context(point,after_point,expected,action,packet.values)
        except Exception:
            self._plant.state=old;self._plant.commits=old_count
            self.program.memory=memory;self.program.context=context;self._samples=samples;self._sensor_epoch=sensor_epoch;self._inputs=inputs
            raise
        self._packet=packet
        self.last_numerical_endpoint=endpoint;self.previous_input=expected;self.commits+=1
        for epoch in list(self._inputs):
            if epoch<self._packet.epoch-1:del self._inputs[epoch]
        return expected
    def audit_state(self):return self._plant.read()[0]


class CheckedSelector:
    def __init__(self,bundle,model,*,linear_selector=None):
        self.bundle=bundle;self.device=bundle.device;self.model=model
        from .linear_factory import SourceBoxSelector
        from .linear_binding import source_path
        supplied=bundle.source_shield
        if supplied is None:
            if _method(self.device) == 'free-coordinate':
                from clarity.taylor_lookup.adapters import FirstOrderPendulum
                supplied=FirstOrderPendulum(source_path(model))
            elif _method(self.device) == 'offset':
                from clarity.taylor_lookup.adapters import FirstOrderDevice
                supplied=FirstOrderDevice(self.device,model_path=source_path(model))
            else:
                from clarity.dc_motor.shield_factory import make_motor_shield
                supplied=make_motor_shield(model,backend='taylor-lookup')
        self.box=(linear_selector or SourceBoxSelector)(source_path(model),supplied,bundle.envelope['radius'])
        self.source=self.box.binding.shield
        self.binding=self.box.binding
        if list(self.binding.indices)!=list(bundle.profile['construction']['bounds']['shield_region']['indices']):
            raise ValueError('runtime shield/source projection mismatch')
    def action(self,proposal,center,previous,epoch,*,radius=None):
        center=tuple(map(float,center))
        return self.box.select(proposal,center,radius)
    def facts(self,center,executed,previous,epoch,*,radius=None):
        ctx.prec=192
        facts=self.box.facts(center,executed,radius)
        endpoint=self.numerical_endpoint_ok(center,radius if radius is not None else self.bundle.envelope['radius'],executed)
        return bool(facts[0] and endpoint),facts[1],facts[2]
    def numerical_endpoint_ok(self,center,radius,executed):
        return self.box.numerical_endpoint_ok(center,radius,executed)


class ProtectedExecution:
    """Own the actual filter, detector, decision evidence and source commit."""
    sources_any_start=False
    def __init__(self,bundle,io,controller=None,*,selector_factory=None,native=None):
        if bundle.profile is None:raise ValueError('continuous-source repaired envelope required')
        if type(io) is not SourceModelIO or io.device!=bundle.device:raise ValueError('bound source I/O required')
        self.bundle=bundle;self.profile=plain(bundle.profile);self.io=io;self.device=bundle.device;self._owner=object();io.bind(self._owner)
        # The runtime's start is certified for the declared source start. An owner that
        # starts from any SysML #ScenarioInput start (sources_any_start) certifies that
        # start itself (the Case B episode certificate).
        if not (self.sources_any_start and not io.start_is_declared_default) and tuple(map(fq,io.initial_state))!=tuple(map(Q,self.profile['source_initial_state'])):raise ValueError('reset differs from certified source initial conditions')
        source_hash=io.model.source_spec['source_sha256']
        if source_hash!=bundle.envelope['model_sha256']:raise ValueError('source model mismatch')
        self.binding=(bundle.content_sha256,source_hash);self.gate=DispatchGate(bundle.horizon,self.binding,bundle_verified=True)
        self._selector_factory=selector_factory or CheckedSelector
        self.selector=self._selector_factory(bundle,io.model);self.controller=controller;self.cusum=Q(0);self.alarm=False;self.initialized=False
        self.estimate=None;self._packet_epoch=-1;self._observer_input=io.previous_input;self._held_input=io.previous_input
        self._arith=Q(self.profile['arithmetic_budget']);self._measure=Q(self.profile['measurement_budget'])
        self.statistics=dict(dispatches=0,interventions=0,refusals=0,maximum_cusum=0.,numerical_checks=0)
        self.a=matrix(self.profile['A']);self.b=list(map(Q,self.profile['B']));self.scale=list(map(Q,self.profile.get('scale',[])))
        self.k=matrix(self.profile['K']);self.s=matrix(self.profile['S']);self.inv=positive_inverse(self.s)
        self.af=np.array(self.a,float);self.bf=np.array(self.b,float)
        # The filter's constant coefficients and bounds, converted to exact rationals once (the same values every step).
        from .linear_kf import matrix as exact_matrix
        self._kf_offset=[Q(v) for v in self.profile['construction']['kf']['offset']]
        self._kf_c=exact_matrix(self.profile['construction']['kf']['C'])
        self._kf_d=exact_matrix(self.profile['construction']['kf']['D'])
        self._kf_observation_offset=list(map(Q,self.profile['construction']['kf']['observation_offset']))
        self._prediction_allowed=list(map(Q,self.profile['construction']['bounds']['prediction_arithmetic']))
        self._correction_allowed=list(map(Q,self.profile['construction']['bounds']['correction_arithmetic']))
        self._cusum_drift=fq(self.profile['config']['cusum_drift'])
        self._cusum_threshold=fq(self.profile['config']['cusum_threshold'])
        self._inverse_coordinates=exact_matrix(self.profile['construction']['kf']['inverse_coordinates'])
        self._coordinate_offset=[Q(v) for v in self.profile['construction']['model']['coordinate_offset']]
        # The native protected decision (clarity/native_step), generated from these records: adopt
        # moves the protected state into its native State and puts NativeExecution in front of the
        # class. The Python methods below stay the reference path (CLARITY_NATIVE_STEP=0 or native=False).
        self._native=None
        from clarity.native_step import enabled,adopt
        if enabled(native):
            from clarity.native_step.generate import Unsupported
            try:adopt(self)
            except Unsupported:
                if native:raise
    def _proposal(self,packet):
        if self.controller is not None:
            from .linear_live import controller_inputs
            return float(self.controller(controller_inputs(self,packet),self))
        return 0.
    def _point_prediction(self,executed,estimate=None):
        estimate=self.estimate if estimate is None else estimate
        exact=[sum(v*fq(x) for v,x in zip(row,estimate))+b*fq(executed)+offset for row,b,offset in zip(self.a,self.b,self._kf_offset)]
        from .linear_kf import point_map
        point=np.array(point_map(self.a,estimate,[[v] for v in self.b],[executed],self.profile['construction']['kf']['offset']))
        error=[abs(fq(x)-v) for x,v in zip(point,exact)]
        allowed=self._prediction_allowed
        if any(v>b for v,b in zip(error,allowed)):raise Rejected('prediction arithmetic enclosure exceeded')
        return np.array(point,float)
    def _observe(self,packet,*,protected=True):
        if packet.epoch!=self._packet_epoch+1:raise Rejected('stale or skipped source packet')
        if len(packet.values)!=len(self.io.program.fields) or not all(math.isfinite(float(v)) for v in packet.values):raise Rejected('invalid source packet')
        prediction=self._point_prediction(self._observer_input)
        k=self.k
        inv=self.inv
        readings=self.io.program.selected(packet.values)
        from .linear_kf import mv as exact_mv
        expected=[a+b+c for a,b,c in zip(exact_mv(self._kf_c,list(map(fq,prediction))),exact_mv(self._kf_d,[fq(packet.input_value if packet.input_value is not None else self._observer_input)]),self._kf_observation_offset)]
        residual=[v-fq(p) for v,p in zip(readings,expected)]
        joint=self.joint_measurements.joint_innovation(packet.values,self._joint_previous,prediction,[packet.input_value if packet.input_value is not None else self._observer_input],residual,self.s,inverse=inv)
        self.joint_residual=tuple(joint['residual']);self.joint_covariance=joint['covariance']
        energy=joint['energy']
        self.innovation_energy=energy
        updated=max(Q(0),self.cusum+energy-self._cusum_drift)
        self.cusum=updated
        # Telemetry conversion must not interrupt the exact detector decision.
        try:displayed=float(updated)
        except OverflowError:displayed=float.fromhex('0x1.fffffffffffffp+1023')
        if not math.isfinite(displayed):displayed=float.fromhex('0x1.fffffffffffffp+1023')
        self.statistics['maximum_cusum']=max(self.statistics['maximum_cusum'],displayed)
        if updated>self._cusum_threshold:self.alarm=True;raise Rejected('CUSUM alarm')
        correction=mv(k,residual);exact=[fq(p)+c for p,c in zip(prediction,correction)];point=np.array(list(map(float,exact)))
        allowed=self._correction_allowed
        if any(abs(fq(v)-r)>b for v,r,b in zip(point,exact,allowed)):raise Rejected('correction arithmetic enclosure exceeded')
        self._joint_previous=tuple(packet.values)
        self.estimate=point;self._packet_epoch=packet.epoch;self.statistics['numerical_checks']+=1
        return k
    def _center(self):
        from .linear_live import decision_center
        return decision_center(self)
    def _commit(self,action,center,epoch,*,radius=None,protected=True,packet=None):
        actual=self.io.preview(action);facts=self.selector.facts(center,actual,self._held_input,epoch,radius=radius)
        if not all(facts):raise Rejected('source endpoint, actuator or whole-interval check failed')
        if protected:
            if not self.gate.certify(binding=self.binding,estimate_epoch=epoch,action=action,shield_ok=True,endpoint_ok=facts[0],actuator_ok=facts[1],enclosure_ok=facts[2]):raise Rejected('source evidence rejected')
            evidence={name:(False if kind=='boolean' else 0) for name,kind in INPUT_TYPES.items()}
            evidence.update(binding_ok=True,action_finite=True,dispatch_epoch=epoch,delivered_action=action_token(action))
            after,authorized=transition(self.gate.state,'execute',evidence,self.gate.horizon)
            if not authorized:raise Rejected('commit authorization failed')
        self.io.program.stage_packet((packet or self.io.packet).values)
        delivered=self.io.commit(self._owner,action,actual)
        if action_token(delivered)!=action_token(actual):raise Rejected('executed input identity failed')
        self._observer_input=self.io.input_at(self.io.packet.epoch)
        self._held_input=delivered
        if protected:self.gate.state=after
        return delivered
    def initialize(self):
        return self._initialize()
    def _initialize(self):
        """The converged start (Assumption A, ASSUMPTIONS.md 4.9), the runtime's only start: the
        KF arrives converged, with the offline steady gain, and knows the start to within the
        start-error bound (design file case_b.initial_error_bound). Its estimate of the time-0
        state, before it reads the time-0 packet, is the start (here exactly; the certificate
        allows the bound). With a sensor delay the time-0 packet reaches the first decision and
        may be attacked, so the KF starts at the algebraic epoch -1, whose prediction is that
        time-0 estimate (the bundle's initial error is the bound at that epoch)."""
        if self.initialized or self.io.commits or self.gate.state['phase']!='uninitialized':raise Rejected('fresh trusted source reset required')
        block=self.profile['construction'];spec,kf=block['model'],block['kf']
        from .linear_kf import matrix as exact_matrix,mv as exact_mv,inverse
        z0=[v+Q(o) for v,o in zip(exact_mv(exact_matrix(kf['coordinates']),list(map(fq,self.io.initial_state))),spec['coordinate_offset'])]
        u0=fq(self.io.previous_input)
        prior=[v-b*u0-Q(c) for v,b,c in zip(z0,self.b,kf['offset'])]
        before=exact_mv(inverse(self.a),prior)
        self.estimate=np.array(list(map(float,before)),float)
        predicted=[sum(r*fq(x) for r,x in zip(row,self.estimate))+b*u0+Q(c) for row,b,c in zip(self.a,self.b,kf['offset'])]
        error=[abs(p-t) for p,t in zip(predicted,z0)]
        if any(e>Q(b) for e,b in zip(error,self.profile['start_error_kf'])):raise Rejected('start estimate error exceeds the start-error bound')
        self._packet_epoch=-1
        self._observer_input=float(u0)
        # The joint detector's sensor model and previous packet, created before the first
        # observation so an attacker acting on the time-0 packet can read them.
        from .linear_sensor import ExtractedSensorModel
        self.joint_measurements=ExtractedSensorModel(self.io.model)
        self.joint_measurements.set_source_domain(self.profile['construction']['bounds'])
        self._joint_previous=tuple(self.io.initial_packet.values)
        # Startup holds: with a sensor delay of d holds, the SysML held input runs for d holds
        # before the first decision. They are not controller decisions, so the shield is not
        # consulted; their safety for every SysML start is the episode certificate's. The
        # commit goes through the same source actuator path as _commit.
        held=float(u0)
        for _ in range(kf['delay_steps']):
            actual=self.io.preview(held)
            if action_token(actual)!=action_token(held):raise Rejected('source actuator changed the SysML startup input')
            self.io.program.stage_packet(self.io.packet.values)
            delivered=self.io.commit(self._owner,held,actual)
            if action_token(delivered)!=action_token(actual):raise Rejected('executed input identity failed')
            self._observer_input=self.io.input_at(self.io.packet.epoch)
            self._held_input=delivered
        if not self.gate.initialize(binding=self.binding,initialization_ok=True):raise Rejected('verified initialization rejected')
        self.initialized=True
        self.statistics.update(startup_holds=self.io.commits,start_error=list(map(str,error)),start_estimate=list(map(str,before)))
        return self
    def step(self,proposal=None,*,attack=None):
        try:
            if not self.initialized:raise Rejected('initialization is required')
            if self.gate.state['phase']!='idle':raise Rejected('protected execution is stopped')
            packet=self.io.packet
            if attack is not None:
                values=tuple(map(float,attack(packet.values,self.gate.state['step']+1,self)))
                packet=SensorPacket(packet.epoch,values,packet.fields,packet.input_value)
            self._observe(packet,protected=True)
            epoch=self.gate.state['step']+1
            if not self.gate.observe(binding=self.binding,packet_epoch=epoch,alarm=self.alarm):raise Rejected('accepted observation rejected')
            center=self._center();proposal=self._proposal(packet) if proposal is None else float(proposal)
            action=self.selector.action(proposal,center,self._held_input,epoch)
            delivered=self._commit(action,center,epoch,packet=packet)
            self.statistics['dispatches']+=1;self.statistics['interventions']+=int(abs(action-proposal)>1e-7)
            return dict(epoch=epoch,action=action,executed=delivered,estimate=tuple(map(float,self.estimate)),center=center,cusum=float(self.cusum))
        except Exception:
            self.gate.state['phase']='halted';self.statistics['refusals']+=1
            raise

    def fork_initialized_test_run(self):
        """Branch a completed source initialization for paired simulation tests."""
        if not self.initialized or self.gate.state['step']!=0 or self.gate.state['phase']!='idle':raise Rejected('only a completed unused initialization may branch')
        other=object.__new__(type(self));other.__dict__=self.__dict__.copy();other._owner=object()
        other.profile=copy.deepcopy(self.profile)
        for name,value in list(other.__dict__.items()):
            if isinstance(value,np.ndarray):other.__dict__[name]=value.copy()
            elif name in ('a','b','k','s','inv','scale'):other.__dict__[name]=copy.deepcopy(value)
        other.io=object.__new__(SourceModelIO);other.io.__dict__=self.io.__dict__.copy();other.io._owner=other._owner
        other.io.program=self.io.program.fork();other.io._samples=self.io._samples.copy();other.io._inputs=self.io._inputs.copy()
        other.io._plant=object.__new__(ValidatedPlant);other.io._plant.__dict__=self.io._plant.__dict__.copy();other.io._plant.state=list(self.io._plant.state)
        other.gate=DispatchGate(self.gate.horizon,self.binding,bundle_verified=True);other.gate.state=self.gate.state.copy()
        other.selector=getattr(self,'_selector_factory',CheckedSelector)(self.bundle,other.io.model);other.statistics=self.statistics.copy()
        if self.controller is not None:
            if not hasattr(self.controller,'fork'):raise Rejected('stateful test controller must define a fork operation')
            other.controller=self.controller.fork()
        return other
