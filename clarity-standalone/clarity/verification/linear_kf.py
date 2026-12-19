"""One source-generated KF construction and deterministic point implementation."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import lru_cache
import copy,json
import math
import numpy as np

from clarity.continuous_hold import held_input_map
from .linear_spec import extract_linear, compile_source
from .kf_certificate_replay import positive_inverse


def matrix(rows): return [[Q(value) for value in row] for row in rows]
def eye(n): return [[Q(i == j) for j in range(n)] for i in range(n)]
def transpose(a): return list(map(list, zip(*a)))
def mm(a,b): return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def mv(a,x): return [sum(v*w for v,w in zip(row,x)) for row in a]
def inverse(a):
    n=len(a)
    rows=[list(row)+unit for row,unit in zip(a,eye(n))]
    for j in range(n):
        pivot=next((i for i in range(j,n) if rows[i][j]),None)
        if pivot is None:raise ValueError('singular source coordinate map')
        rows[j],rows[pivot]=rows[pivot],rows[j]
        v=rows[j][j];rows[j]=[x/v for x in rows[j]]
        for i in range(n):
            if i!=j:
                v=rows[i][j];rows[i]=[x-v*y for x,y in zip(rows[i],rows[j])]
    result=[row[n:] for row in rows]
    if mm(a,result)!=eye(n):raise ValueError('coordinate inverse failed exact checking')
    return result
def rational_point(a): return [[Q(float(v)) for v in row] for row in a]
def strings(a): return [[str(v) for v in row] for row in a]


def discretize(spec):
    f,g=matrix(spec['F']),matrix(spec['G']);h=Q(spec['period']);n=len(f)
    # Precision is an algorithm choice. Series tails are calculated and checked.
    terms=max(40,math.ceil(max(sum(abs(v)*h for v in row) for row in f))+4)
    columns=transpose(g)+[list(map(Q,spec['offset']))]
    results=[held_input_map(f,col,h,terms=terms,digits=30) for col in columns]
    phi=results[0][0]
    gamma=transpose([list(result[1]) for result in results[:-1]])
    offset=list(results[-1][1])
    t=matrix(spec['coordinates']);ti=inverse(t);c0=list(map(Q,spec['coordinate_offset']))
    exact_a=mm(mm(t,phi),ti);exact_b=mm(t,gamma)
    exact_offset=[v+shift-prev for v,shift,prev in zip(mv(t,offset),c0,mv(exact_a,c0))]
    obs=matrix(spec['observation']);c_phys=[row[:n] for row in obs]
    c=mm(c_phys,ti);obs_offset=[v-shift for v,shift in zip(map(Q,spec['observation_offset']),mv(c,c0))]
    u=len(g[0]);d=[row[n:n+u] for row in obs];memory=[row[n+u:] for row in obs]
    if any(any(row) for row in memory):
        raise ValueError('selected KF readings with sensor-memory dependence require explicit state augmentation')
    def covariance(role):
        factor=matrix(spec['noise'][role]['factor'])
        return mm(factor,transpose(factor))
    q,r,p=covariance('KalmanProcessNoise'),covariance('KalmanMeasurementNoise'),covariance('KalmanInitialNoise')
    positive_inverse(r);positive_inverse(p)
    return dict(A=strings(rational_point(exact_a)),B=strings(rational_point(exact_b)),
        offset=list(map(lambda x:str(Q(float(x))),exact_offset)),C=strings(rational_point(c)),D=strings(rational_point(d)),
        observation_offset=list(map(lambda x:str(Q(float(x))),obs_offset)),Q=strings(rational_point(q)),
        R=strings(rational_point(r)),P0=strings(rational_point(p)),coordinates=strings(t),inverse_coordinates=strings(ti),
        physical_phi=strings(phi),physical_gamma=strings(gamma),physical_offset=list(map(str,offset)),
        phi_tail=str(results[0][2]),gamma_tails=[str(result[3]) for result in results],
        series_terms=terms,series_digits=30)


def gain_schedule(kf,steps):
    a,c,q,r,p=(np.array(matrix(kf[key]),float) for key in ('A','C','Q','R','P0'))
    gains=[];scores=[]
    for _ in range(steps):
        prior=a@p@a.T+q
        s=c@prior@c.T+r;s=(s+s.T)/2
        positive_inverse(rational_point(s))
        gain=np.linalg.solve(s,c@prior).T
        correction=np.eye(len(a))-gain@c
        p=correction@prior@correction.T+gain@r@gain.T;p=(p+p.T)/2
        positive_inverse(rational_point(p))
        gains.append(gain);scores.append(s)
    return gains,scores


def construct_kf(spec):
    return copy.deepcopy(_construct_kf(json.dumps(spec,sort_keys=True)))

@lru_cache(maxsize=32)
def _construct_kf(payload):
    spec=json.loads(payload)
    kf=discretize(spec)
    settings=spec['settings']
    steps=Q(settings['gainIterations']);window=Q(settings['stabilityWindow']);tol=Q(settings['stabilityRelativeTolerance'])
    delay=Q(settings['measurementDelaySteps'])
    if steps.denominator!=1 or window.denominator!=1 or not 1<=window<=steps+1 or steps<1 or tol<=0:
        raise ValueError('invalid source KF gain stabilization specification')
    if delay.denominator!=1 or delay<0:raise ValueError('source measurement delay must be a nonnegative integer')
    gains,scores=gain_schedule(kf,int(steps)+1)
    k,s=map(rational_point,(gains[-1],scores[-1]))
    def stability(history,selected):
        magnitude=max(abs(v) for row in selected for v in row)
        delta=max(abs(Q(float(v))-selected[i][j]) for value in history[-int(window):]
                  for i,row in enumerate(value) for j,v in enumerate(row))
        if delta>tol*magnitude:raise ValueError('source KF coefficient stabilization has not been attained')
        return str(delta),str(magnitude)
    kc,km=stability(gains,k);sc,sm=stability(scores,s)
    kf.update(K=strings(k),S=strings(s),gain_iterations=int(steps),delay_steps=int(delay),
        convergence=dict(window=int(window),relative_tolerance=str(tol),gain_absolute_change=kc,gain_magnitude=km,
            score_absolute_change=sc,score_magnitude=sm,meaning='the offline steady gain: relative coefficient stability of the Riccati recursion'))
    return kf


def point_map(a,x,b=None,u=None,offset=None):
    result=[]
    for i,row in enumerate(a):
        value=0.0
        for coefficient,argument in zip(row,x):value+=float(Q(coefficient))*float(argument)
        if b is not None:
            for coefficient,argument in zip(b[i],u):value+=float(Q(coefficient))*float(argument)
        if offset is not None:value+=float(Q(offset[i]))
        result.append(value)
    if not all(map(math.isfinite,result)):raise ValueError('nonfinite generated point operation')
    return result


class LinearKF:
    """Own the generated filter and unchanged exact-score CUSUM recurrence."""
    def __init__(self,kf,detector,estimate):
        if set(detector)!= {'cusum_threshold','cusum_drift'}:raise ValueError('only declared CUSUM tuning is accepted here')
        self.threshold=Q(detector['cusum_threshold']);self.drift=Q(detector['cusum_drift'])
        if min(self.threshold,self.drift)<=0:raise ValueError('positive CUSUM settings are required')
        self.kf=kf;self.estimate=list(map(float,estimate));self.score=Q(0)
        self.a,self.b,self.c,self.d,self.k=map(lambda key:matrix(kf[key]),('A','B','C','D','K'))
        self.inv=positive_inverse(matrix(kf['S']))
    def observe(self,reading,executed_input):
        if len(reading)!=len(self.c) or len(executed_input)!=len(self.b[0]) or not all(math.isfinite(float(v)) for v in list(reading)+list(executed_input)):
            raise ValueError('invalid generated filter input dimensions or values')
        prediction=point_map(self.a,self.estimate,self.b,executed_input,self.kf['offset'])
        expected=[v+w+z for v,w,z in zip(mv(self.c,list(map(Q,prediction))),mv(self.d,list(map(Q,executed_input))),map(Q,self.kf['observation_offset']))]
        residual=[(v if isinstance(v,Q) else Q(float(v)))-p for v,p in zip(reading,expected)]
        energy=sum(v*w for v,w in zip(residual,mv(self.inv,residual)))
        score=max(Q(0),self.score+energy-self.drift)
        self.score=score
        if score>self.threshold:return dict(alarm=True,residual=residual,score=score)
        correction=mv(self.k,residual)
        self.estimate=[float(Q(p)+v) for p,v in zip(prediction,correction)]
        return dict(alarm=False,residual=residual,score=score,estimate=self.estimate.copy(),prediction=prediction)
