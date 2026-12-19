"""Classical finite-horizon, one-raw-sensor attacks on a fixed linear KF.

The objective is signed terminal estimation displacement in a source-derived
shield coordinate. Each CUSUM prefix is constrained. The physical plant and
known applied input cancel in the paired-filter displacement dynamics; no
estimator-error bound is an input. Sensor selectors, KF matrices, coordinate
maps, normalization and detector settings are taken from the active verified
execution. This generator does not modify the defender.
"""
from dataclasses import dataclass
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib
import json
import math

import cvxpy as cp
import numpy as np

from .linear_kf import matrix, mv


def fingerprint(owner):
    payload=dict(source=owner.profile['model_sha256'],kf=owner.profile['construction']['kf'],
        actual_matrices={key:[[str(v) for v in row] for row in getattr(owner,key)]
                         for key in ('a','k','s')},
        actual_input=[str(v) for v in owner.b],config=owner.profile['config'],
        fields=owner.io.program.fields,selector=owner.io.program.record['selector_matrix'],
        radius=owner.bundle.envelope['radius'])
    return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True)
class SensorAttackPlan:
    binding:str
    source_sha256:str
    raw_fields:tuple
    raw_index:int
    horizon:int
    initial_cusum:float
    target:str
    target_index:int
    sign:int
    offsets:tuple
    nominal_terminal:tuple
    numerical_upper:float
    achieved:float
    relative_gap:float
    nominal_maximum_cusum:float
    primal_residual:float
    dual_residual:float

    def validate(self,owner):
        if fingerprint(owner)!=self.binding:raise ValueError('classical attack model binding differs')
        if tuple(owner.io.program.fields)!=self.raw_fields:raise ValueError('classical attack raw sensor fields differ')
        if float(owner.cusum)!=self.initial_cusum:raise ValueError('classical attack initial CUSUM differs')
        if self.horizon>owner.bundle.horizon:raise ValueError('classical attack exceeds the active horizon')

    def as_dict(self):
        from dataclasses import asdict
        return asdict(self)

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.as_dict(),sort_keys=True,separators=(',',':')).encode()).hexdigest()


class LinearSensorAttackOptimizer:
    def __init__(self,a,c,k,s,selector,output,threshold,drift,horizon,*,initial_cusum=0,
                 fields=None,targets=None,binding='',source_sha256=''):
        self.a,self.c,self.k,self.s,self.selector,self.output=map(
            lambda value:np.array(value,float),(a,c,k,s,selector,output))
        self.inv=np.linalg.inv(self.s);self.whitening=np.linalg.cholesky(self.inv).T
        self.threshold=float(threshold);self.drift=float(drift);self.horizon=int(horizon)
        self.initial_cusum=float(initial_cusum);self.binding=binding;self.source_sha256=source_sha256
        self.fields=tuple(fields or map(str,range(self.selector.shape[1])))
        self.targets=tuple(targets or map(str,range(len(self.output))))
        if self.horizon<1 or not 0<=self.initial_cusum<=self.threshold or self.drift<0:
            raise ValueError('invalid classical attack horizon or CUSUM settings')

    @classmethod
    def from_execution(cls,owner,horizon):
        if horizon>owner.bundle.horizon:
            raise ValueError('requested attack horizon exceeds the active verified horizon')
        kf=owner.profile['construction']['kf'];spec=owner.profile['construction']['model']
        indices=owner.profile['construction']['bounds']['shield_region']['indices']
        inverse=np.array(matrix(kf['inverse_coordinates']),float)
        radius=np.array(owner.bundle.envelope['radius'],float)
        return cls(np.array(owner.a,float),matrix(kf['C']),np.array(owner.k,float),
            np.array(owner.s,float),matrix(owner.io.program.record['selector_matrix']),
            inverse[list(indices)]/radius[:,None],
            owner.profile['config']['cusum_threshold'],owner.profile['config']['cusum_drift'],horizon,
            initial_cusum=float(owner.cusum),fields=owner.io.program.fields,
            targets=[spec['state_fields'][i] for i in indices],binding=fingerprint(owner),
            source_sha256=owner.profile['model_sha256'])

    def replay(self,raw,offsets):
        state=np.zeros(len(self.a));score=self.initial_cusum;maximum=score
        for offset in offsets:
            prediction=self.a@state
            residual=self.selector[:,raw]*offset-self.c@prediction
            score=max(0.,score+float(residual@self.inv@residual)-self.drift)
            maximum=max(maximum,score)
            state=prediction+self.k@residual
        return self.output@state,maximum

    def _transfer(self,drive):
        """Terminal output per unit attack at each step (backward recursion)."""
        step=self.a-self.k@self.c@self.a;push=self.k@drive
        g=self.output.copy();columns=np.empty((len(self.output),self.horizon))
        for t in range(self.horizon-1,-1,-1):
            columns[:,t]=g@push;g=g@step
        return columns

    def _propagate(self,drive,attack):
        """Terminal output and whitened residuals of the linear displacement recursion."""
        d=np.zeros(len(self.a));whitened=np.empty((len(attack),len(self.c)))
        for t,value in enumerate(attack):
            predicted=self.a@d;residual=-self.c@predicted+drive*value
            whitened[t]=self.whitening@residual;d=predicted+self.k@residual
        return self.output@d,whitened

    def sensor_plans(self,raw):
        injection=self.selector[:,raw]
        quadratic=float(injection@self.inv@injection)
        if quadratic==0:
            return [],dict(raw_index=raw,raw_sensor=self.fields[raw],
                status='ZERO_KF_INFLUENCE',reason='The extracted KF selector does not use this raw field; its KF-displacement optimum is zero.')
        unit=1/math.sqrt(quadratic)
        drive=injection*unit
        # Sparse state-space form: the KF displacement d is a variable
        # per step, d[t+1]=A d[t]+K r[t], r[t]=-C A d[t]+drive*attack[t]. This is the
        # same problem as the dense attack-to-residual map, with O(H) sparse
        # constraints instead of a dense (H m) x H matrix (cubic solver cost).
        n,H=len(self.a),self.horizon
        attack=cp.Variable(H);scores=cp.Variable(H);d=cp.Variable((n,H+1))
        predicted=self.a@d[:,:-1]
        residuals=-self.c@predicted+drive.reshape(-1,1)@cp.reshape(attack,(1,H),order='C')
        whitened=self.whitening@residuals
        objective=cp.Parameter(len(self.output))
        previous=(cp.hstack([self.initial_cusum,scores[:-1]])
                  if H>1 else np.array([self.initial_cusum]))
        problem=cp.Problem(cp.Maximize(objective@(self.output@d[:,H])),[d[:,0]==0,
            d[:,1:]==predicted+self.k@residuals,scores>=0,scores<=self.threshold,
            cp.sum(cp.square(whitened),axis=0)<=scores-previous+self.drift])
        terminal=self._transfer(drive)
        plans=[]
        for target,row in enumerate(terminal):
            conditioning=float(np.linalg.norm(row))
            if conditioning==0:continue
            objective.value=np.eye(len(self.output))[target]/conditioning
            problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,
                          tol_feas=1e-11,max_iter=300)
            if problem.status not in ('optimal','optimal_inaccurate'):
                raise RuntimeError('classical attack optimizer: '+problem.status)
            solution=problem._solver_cache['CLARABEL'].get_solution()
            upper=-float(solution.obj_val_dual)*conditioning
            normalized=np.array(attack.value,float)
            energy=np.sum(self._propagate(drive,normalized)[1]**2,axis=1)
            scale_squared=1.
            for start in range(self.horizon):
                sums=np.cumsum(energy[start:]);caps=self.threshold+self.drift*np.arange(1,len(sums)+1)
                if start==0:caps=caps-self.initial_cusum
                ratios=np.divide(caps,sums,out=np.full_like(sums,np.inf),where=sums>0)
                scale_squared=min(scale_squared,float(min(ratios)))
            # Numerical solver/interpreter interior, not a changed detector threshold.
            normalized*=math.sqrt(max(0.,scale_squared))*(1-1e-6)
            offsets=normalized*unit
            vector,maximum=self.replay(raw,offsets)
            np.testing.assert_allclose(vector,self._propagate(drive,normalized)[0],rtol=2e-8,atol=1e-9)
            if maximum>self.threshold*(1+1e-10):raise AssertionError('classical attack prefix replay failed')
            achieved=float(vector[target]);gap=max(0.,upper-achieved)/max(abs(upper),1e-30)
            if gap>2e-5:raise AssertionError(('classical attack optimality gap',gap))
            for sign in (-1,1):
                plans.append(SensorAttackPlan(self.binding,self.source_sha256,self.fields,raw,self.horizon,
                    self.initial_cusum,self.targets[target],target,sign,tuple(sign*offsets),
                    tuple(sign*vector),upper,achieved,gap,maximum,
                    float(solution.r_prim),float(solution.r_dual)))
        return plans,dict(raw_index=raw,raw_sensor=self.fields[raw],status='OPTIMIZED',plans=len(plans))

    def plans(self):
        plans=[];coverage=[]
        for raw in range(self.selector.shape[1]):
            generated,metadata=self.sensor_plans(raw);plans.extend(generated);coverage.append(metadata)
        return plans,coverage


class ClassicalAttackReplay:
    """Apply a fixed optimized sequence; keep an attacker-owned honest KF copy."""
    def __init__(self,owner,plan):
        plan.validate(owner);self.plan=plan;self.shadow=np.array(owner.estimate,float)
        self.kf=owner.profile['construction']['kf'];self.last_packet=None;self.packets=0
        self.maximum_offset=0.

    def __call__(self,values,epoch,owner):
        offset=self.plan.offsets[epoch-1]
        prediction=owner._point_prediction(owner._observer_input,estimate=self.shadow)
        expected=[a+b+c for a,b,c in zip(mv(matrix(self.kf['C']),list(map(Q,prediction))),
            mv(matrix(self.kf['D']),[Q(owner.io.packet.input_value)]),map(Q,self.kf['observation_offset']))]
        residual=[a-b for a,b in zip(owner.io.program.selected(values),expected)]
        correction=mv(owner.k,residual)
        self.shadow=np.array([float(Q(p)+v) for p,v in zip(prediction,correction)])
        changed=list(values);changed[self.plan.raw_index]+=offset
        assert all(a==b for i,(a,b) in enumerate(zip(values,changed)) if i!=self.plan.raw_index)
        self.maximum_offset=max(self.maximum_offset,abs(offset));self.packets+=1
        self.last_packet=tuple(changed)
        return changed

    def terminal(self,owner):
        kf=owner.profile['construction']['kf'];indices=owner.profile['construction']['bounds']['shield_region']['indices']
        inverse=np.array(matrix(kf['inverse_coordinates']),float)
        return (inverse@(np.array(owner.estimate)-self.shadow))[list(indices)]/np.array(owner.bundle.envelope['radius'])
