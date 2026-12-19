"""Construct an executable linear defense from the checked source record."""
from pathlib import Path
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib,itertools,math,json
import numpy as np
from .linear_spec import extract_linear
from .linear_kf import construct_kf,matrix,point_map
from .linear_binding import ShieldBinding


class LinearSourceModel:
    def __init__(self,path):
        self.path=Path(path).resolve();self.source_path=str(self.path)
        self.source_spec=extract_linear(self.path,linear=True);self.generated_kf=construct_kf(self.source_spec)
        self.source_hash=self.source_sha256=self.source_spec['source_sha256']
        self.initial_state=tuple(map(Q,self.source_spec['initial_state']))
        self.Aq=tuple(tuple(map(Q,row)) for row in self.source_spec['F'])
        self.Bq=tuple(Q(row[0]) for row in self.source_spec['G'])
        self.hq=Q(self.source_spec['period']);self.h=float(self.hq)
        self.Mq=tuple(tuple(map(Q,row)) for row in self.generated_kf['physical_phi'])
        self.Gq=tuple(Q(row[0]) for row in self.generated_kf['physical_gamma'])
        self.M=np.array(self.Mq,float);self.G=np.array(self.Gq,float)
        self.transition=self.M;self.control=self.G


class SourceBoxSelector:
    def __init__(self,path,source,radius):
        self.binding=source if isinstance(source,ShieldBinding) else ShieldBinding(path,source)
        self.radius=tuple(map(float,radius))
        if self.binding.kind=='centred':
            # Liveness: keep endpoints two radii inside the region, so the next
            # box (centre within one radius of the true state) stays inside.
            r_speed,r_current=self.radius;c=float(self.binding.shield.c)
            self.binding.shield.endpoint_margin=(2*(r_speed+abs(c)*r_current),2*r_current)
    def corners(self,center,radius=None):
        from clarity.pendulum.lipschitz_shield import downward,upward
        radius=self.radius if radius is None else radius
        if len(center)!=len(self.binding.indices) or len(radius)!=len(center):raise ValueError('source shield projection dimension mismatch')
        bounds=[(downward(Q(float(c))-Q(float(r))),upward(Q(float(c))+Q(float(r)))) for c,r in zip(center,radius)]
        return [tuple(bounds[i][bit] for i,bit in enumerate(bits)) for bits in itertools.product((0,1),repeat=len(center))]
    def select(self,proposal,center,radius=None):
        if not math.isfinite(float(proposal)):raise ValueError('finite source proposal required')
        corners=self.corners(center,radius);low=-float(self.binding.input_bound);high=float(self.binding.input_bound)
        for vertex in corners:
            lo,hi=self.binding.interval(vertex);low=max(low,lo);high=min(high,hi)
        if low>high:raise ValueError('source uncertainty box has no common certified input')
        command=self.binding.command(proposal,low,high)
        from .linear_actuator import execute_bound_actuator
        actual=execute_bound_actuator(self.binding.path,command,scalar=float)[0]
        if not all(self.binding.accepts(vertex,actual) for vertex in corners):raise ValueError('source box input replay failed')
        return command
    def facts(self,center,actual,radius=None):
        actuator=abs(Q(float(actual)))<=self.binding.input_bound
        if not actuator:return False,False,False
        vertices=self.corners(center,radius)
        accepted=all(self.binding.accepts(vertex,actual) for vertex in vertices)
        return accepted,True,accepted
    def numerical_endpoint_ok(self,center,radius,actual):
        from .linear_kf import construct_kf,mv
        from .kf_endpoint import dot_rounding,UNIT,TINY
        kf=construct_kf(self.binding.spec);indices=self.binding.indices;n=len(kf['A'])
        a=[[Q(float(Q(value))) for value in row] for row in kf['physical_phi']]
        b=[Q(float(Q(row[0]))) for row in kf['physical_gamma']]
        offset=[Q(float(Q(value))) for value in kf['physical_offset']]
        omitted=set(range(n))-set(indices)
        if any(a[i][j] for i in indices for j in omitted):return False
        magnitude=[Q(0)]*n
        for i,c,r in zip(indices,center,radius):magnitude[i]=abs(Q(float(c)))+Q(float(r))
        encoding=[UNIT*bound+TINY for bound in magnitude]
        error=[dot_rounding(row+[bi,oi],magnitude+[abs(Q(float(actual))),Q(1)])+
               sum(abs(value)*bound for value,bound in zip(row,encoding)) for row,bi,oi in zip(a,b,offset)]
        for vertex in self.corners(center,radius):
            state=[Q(0)]*n
            for index,value in zip(indices,vertex):state[index]=Q(float(value))
            endpoint=[value+bi*Q(float(actual))+oi for value,bi,oi in zip(mv(a,state),b,offset)]
            z=[endpoint[i] for i in indices];e=[error[i] for i in indices]
            if self.binding.kind=='recovery':
                from clarity.pendulum.recoverability import W
                value=sum(W[i][j]*z[i]*z[j] for i in range(len(z)) for j in range(len(z)))
                value+=2*sum(abs(sum(W[i][j]*z[j] for j in range(len(z))))*e[i] for i in range(len(z)))
                value+=sum(abs(W[i][j])*e[i]*e[j] for i in range(len(z)) for j in range(len(z)))
                if value>1 or abs(z[0])+e[0]>Q(self.binding.shield.limit):return False
            else:
                source=self.binding.shield
                if abs(z[1])+e[1]>source.Iq or abs(z[0]+source.cq*z[1])+e[0]+abs(source.cq)*e[1]>source.zq:return False
        return True


def create_linear_execution(model,shield,detector,steps,*,linear,start_error,controller=None):
    """start_error: the converged start's bound, in every state (ASSUMPTIONS.md 4.9)."""
    from .linear_block import build_linear_block,check_linear_block
    from .kf_dispatch import VerifiedEnvelope,_FACTORY,canonical
    from .kf_checked_runtime import ProtectedExecution,SourceModelIO
    from .linear_bounds import decision_rounding,absolute_map,upper
    from .kf_repair import upperfloat
    binding=ShieldBinding(model,shield)
    block=build_linear_block(model,binding,detector,steps,linear=linear,start_error=start_error)
    check_linear_block(model,binding,detector,steps,block,linear=linear,start_error=start_error)
    spec,kf,bounds=block['model'],block['kf'],block['bounds']
    indices=bounds['shield_region']['indices'];inverse=matrix(kf['inverse_coordinates'])
    physical=absolute_map(inverse,[Q(v)+abs(Q(c)) for v,c in zip(bounds['protected_estimate_domain'],spec['coordinate_offset'])])
    rounding=decision_rounding(kf,spec,physical,Q(bounds['input_bound']))
    arithmetic=upper(max(list(map(Q,bounds['prediction_arithmetic']+bounds['correction_arithmetic']))+rounding))
    radius=block['enclosure']['physical_radius']
    profile=dict(device='linear',model_sha256=spec['source_sha256'],construction=block,
        source_initial_state=spec['initial_state'],A=kf['A'],B=[row[0] for row in kf['B']],K=kf['K'],S=kf['S'],
        horizon=steps,
        config=block['detector'],initial=bounds['initial_error'],start_error=bounds['start_error'],start_error_kf=bounds['start_error_kf'],
        w=[str(Q(a)+Q(b)) for a,b in zip(bounds['flow_defect'],bounds['prediction_arithmetic'])],
        arithmetic_budget=str(arithmetic),measurement_budget=str(max(map(Q,bounds['measurement_error']))),
        decision_rounding=[str(rounding[i]) for i in indices])
    envelope=dict(model_sha256=spec['source_sha256'],config=block['detector'],radius=[upperfloat(Q(value)) for value in radius],
        rational_radius=radius,protected_length=steps)
    payload=canonical(dict(device='linear',horizon=steps,envelope=envelope,profile=profile))
    verified=VerifiedEnvelope('linear',envelope,steps,(),profile,hashlib.sha256(payload.encode()).hexdigest(),_FACTORY,source_shield=binding)
    return ProtectedExecution(verified,SourceModelIO('linear',LinearSourceModel(model)),controller)
