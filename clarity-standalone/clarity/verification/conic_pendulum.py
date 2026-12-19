"""Conservative linear-support and SDP quadratic guards; no corner enumeration.

The existing, verified coordinate-error bounds are retained. A diagonal SDP
multiplier certificate covers every uncertainty satisfying those bounds. Solver
outputs only propose multipliers; exact rational positive-definiteness and the
completed-square identity are authoritative. All SDP work is preparation-time.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math
import numpy as np
from .linear_kf import matrix,mm,mv,transpose
from .kf_certificate_replay import positive_inverse
from .linear_bounds import sqrt_upper
from .linear_binding import ShieldBinding
from clarity.pendulum.recoverability import W,ETA,sqrt_bounds


def dot(x,y):return sum((a*b for a,b in zip(x,y)),Q(0))
def quadratic(p,x):return dot(x,mv(p,x))
def add(a,b):return [[x+y for x,y in zip(row,col)] for row,col in zip(a,b)]
def diag(values):return [[v if i==j else Q(0) for j in range(len(values))] for i,v in enumerate(values)]
def scale_radius(p,r):return [[v*r[i]*r[j] for j,v in enumerate(row)] for i,row in enumerate(p)]
def upper_float(v):
    f=float(v)
    return math.nextafter(f,math.inf) if Q(f)<v else f

def coefficients(weight,flow,radius,tau):
    q=scale_radius(mm(mm(transpose(flow),weight),flow),radius)
    slack=[[Q(i==j)*tau[i]-q[i][j] for j in range(len(q))] for i in range(len(q))]
    inv=positive_inverse(slack)
    cross=[[v*radius[j] for j,v in enumerate(row)] for row in mm(weight,flow)]
    effective=add(weight,mm(mm(cross,inv),transpose(cross)))
    return effective,sum(tau),slack


def prepare_banks(weight,flow,radius,*,sdp=True):
    """Every returned certificate is valid for every center, not just its seed."""
    q=scale_radius(mm(mm(transpose(flow),weight),flow),radius)
    rows=[sum(map(abs,row)) for row in q]
    if any(v<=0 for v in rows):raise ValueError('positive uncertainty axes required')
    proposals=[];sdp_count=0
    for gamma in (Q(1001,1000),Q(3,2),Q(2),Q(4),Q(8),Q(16),Q(32)):
        proposals.append([gamma*v for v in rows])
    if sdp:
        import cvxpy as cp
        w=np.array(weight,float);f=np.array(flow,float);rr=np.array(radius,float)
        qf=np.array(q,float);unit=max(float(sum(rows)),1e-30)
        qn=qf/unit;chol=np.linalg.cholesky(w)
        # Seeds tune a bank of global certificates. They are never used as
        # assumptions restricting an online center or an attacker.
        tau=cp.Variable(len(radius),nonneg=True);bound=cp.Variable();linear=cp.Parameter(len(radius));base=cp.Parameter()
        block=cp.bmat([[cp.diag(tau)-qn,cp.reshape(-linear,(len(radius),1),order='C')],
                       [cp.reshape(-linear,(1,len(radius)),order='C'),cp.reshape(bound-base-cp.sum(tau),(1,1),order='C')]])
        problem=cp.Problem(cp.Minimize(bound),[block >> 1e-7*np.eye(len(radius)+1)])
        # State directions, not uncertainty-box vertices.
        seeds=[np.zeros(len(radius))]
        for axis in range(len(radius)):
            direction=np.zeros(len(radius));direction[axis]=1
            seeds.append(np.linalg.solve(chol.T,direction)*.6)
        seeds.append(np.linalg.solve(chol.T,np.ones(len(radius))/math.sqrt(len(radius)))*.6)
        for z in seeds:
            linear.value=(np.diag(rr)@f.T@w@z)/unit;base.value=float(z@w@z)/unit
            try:problem.solve(solver='CLARABEL',tol_feas=1e-9,tol_gap_abs=1e-8,tol_gap_rel=1e-8,max_iter=150)
            except cp.error.SolverError:continue
            if problem.status not in ('optimal','optimal_inaccurate'):continue
            sdp_count+=1
            proposals.append([Q(float(v)*unit) for v in tau.value])
    result=[];seen=set()
    for proposed in proposals:
        # Solver accuracy cannot authorize a matrix. Repair with a positive
        # diagonal if needed, then check the repaired matrix exactly.
        trial=list(proposed);pad=max(sum(rows)*Q(1,10**8),Q(1,10**100))
        for _ in range(12):
            try:effective,cost,slack=coefficients(weight,flow,radius,trial);break
            except ValueError:trial=[v+pad for v in trial];pad*=10
        else:continue
        key=tuple(trial)
        if key in seen:continue
        seen.add(key);result.append(dict(tau=trial,effective=effective,cost=cost,slack=slack))
    if not result:raise ValueError('no exact SDP multiplier certificate')
    return result,sdp_count


class ConicPendulumSelector:
    """Same certified plant/actuator/hold requirements, checked without corners."""
    _prepared={}
    def __init__(self,path,source,radius):
        self.binding=source if isinstance(source,ShieldBinding) else ShieldBinding(path,source)
        if self.binding.kind!='recovery' or len(radius)!=3:raise ValueError('pendulum source required')
        self.radius=tuple(Q(float(v)) for v in radius);self.w=matrix(W)
        guard=self.binding.shield.recovery
        self.flow=matrix(guard.M);self.control=list(map(Q,guard.N))
        key=(self.binding.source_hash,self.radius)
        if key not in self._prepared:
            self._prepared[key]=(prepare_banks(self.w,diag([Q(1)]*3),self.radius),prepare_banks(self.w,self.flow,self.radius))
        (self.current,self.current_sdps),(self.endpoint,self.endpoint_sdps)=self._prepared[key]
        from clarity.pendulum.recoverability import _enclose
        for row in self.current+self.endpoint:
            if 'float_effective' not in row:row['float_effective']=tuple(tuple(_enclose(v) for v in rr) for rr in row['effective'])
        self.threshold=(Q(1)-ETA)**2
        self.bounds=list(map(Q,guard.bounds));self.period=Q(self.binding.spec['period'])
        peak=Q(math.nextafter(float(guard.report['full_hold_angle_bound_radians']),math.inf))
        self.remainder=peak-self.bounds[0]-self.period*self.bounds[2]
        if self.remainder<0:raise ValueError('source whole-hold remainder reconstruction failed')
        self.cap=Q(self.binding.shield.limit);self.calls=0;self.corner_evaluations=0
        self.statistics=dict(linear_checks=0,quadratic_checks=0,offline_sdps=self.current_sdps+self.endpoint_sdps)
        self._numeric_budget()
        from .prepared_events import prepare
        prepare(self.binding.path)
    def _numeric_budget(self):
        # Rebind the actual generated point map, including its coefficient and
        # input conversion errors, to the cached source-flow map. No vertices.
        from .linear_kf import construct_kf
        from .kf_endpoint import dot_rounding,UNIT,TINY
        kf=construct_kf(self.binding.spec);indices=self.binding.indices;n=len(kf['A'])
        full=matrix(kf['physical_phi']);control=matrix(kf['physical_gamma']);offset=list(map(Q,kf['physical_offset']))
        omitted=set(range(n))-set(indices)
        if any(full[i][j] for i in indices for j in omitted):raise ValueError('physical shield subsystem not closed')
        errors=[]
        for row_index,i in enumerate(indices):
            row=[Q(float(full[i][j])) for j in indices];bi=Q(float(control[i][0]));oi=Q(float(offset[i]))
            magnitude=self.bounds+[self.binding.input_bound,Q(1)]
            mismatch=sum(abs(v-w)*b for v,w,b in zip(row,self.flow[row_index],self.bounds))
            mismatch+=abs(bi-self.control[row_index])*self.binding.input_bound+abs(oi)
            arithmetic=dot_rounding(row+[bi,oi],magnitude)
            arithmetic+=sum(abs(v)*(UNIT*b+TINY) for v,b in zip(row,self.bounds))
            errors.append(mismatch+arithmetic)
        budget=sum(sqrt_upper(self.w[i][i])*v for i,v in enumerate(errors))
        if budget>=ETA:raise ValueError('actual numerical endpoint exceeds source ETA budget')
        self.numeric_endpoint_budget=budget
    def _linear(self,center,radius):
        self.statistics['linear_checks']+=1
        # Exact support of each coordinate and first-order angle term under
        # the retained certified error bounds. The remainder covers all held
        # voltages in the original actuator domain from the source W region.
        angle=abs(center[0])+radius[0]
        speed=abs(center[2])+radius[2]
        return angle+self.period*speed+self.remainder<=self.cap
    def _domain(self,center,radius,warm):
        self.statistics['quadratic_checks']+=1
        if warm:
            rho=sum(sqrt_upper(self.w[i][i])*r for i,r in enumerate(radius))
            left=Q(1)-rho
            return left>=0 and quadratic(self.w,center)<=left*left
        return any(self._bank_ok(row,center,Q(1)) for row in self.current)
    def _bank_ok(self,row,point,threshold):
        from clarity.pendulum.recoverability import _quadratic_upper,_enclose,_hi
        intervals=tuple((float(v),float(v)) for v in point)
        # point values are exact binary64 runtime values or exact rational
        # affine endpoints. Enclose the latter before evaluating the bound.
        intervals=tuple(_enclose(v) for v in point)
        upper=_hi(_quadratic_upper(row['float_effective'],intervals)+_enclose(row['cost'])[1])
        if upper<=_enclose(threshold)[0]:return True
        return quadratic(row['effective'],point)+row['cost']<=threshold
    def _rows(self,radius,warm):
        if not warm:return [(row['effective'],self.threshold-row['cost']) for row in self.endpoint]
        q=mm(mm(transpose(self.flow),self.w),self.flow)
        rho=sum(sqrt_upper(q[i][i])*r for i,r in enumerate(radius))
        left=Q(1)-ETA-rho
        return [] if left<0 else [(self.w,left*left)]
    def _point(self,center,radius):
        center=tuple(Q(float(v)) for v in center)
        if len(center)!=3 or not all(math.isfinite(float(v)) for v in center):raise ValueError('invalid conic shield center')
        warm=radius is not None
        radius=tuple(Q(float(v)) for v in radius) if warm else self.radius
        if len(radius)!=3 or any(v<0 for v in radius):raise ValueError('invalid uncertainty bounds')
        return center,radius,warm
    def intervals(self,center,radius=None):
        center,radius,warm=self._point(center,radius)
        if not self._domain(center,radius,warm) or not self._linear(center,radius):return []
        z=mv(self.flow,center);out=[]
        for weight,threshold in self._rows(radius,warm):
            if threshold<0:continue
            a=quadratic(weight,self.control);b=2*dot(self.control,mv(weight,z));c=quadratic(weight,z)-threshold
            disc=b*b-4*a*c
            if a<=0 or disc<0:continue
            root=sqrt_bounds(disc)[0]
            lo=max(-self.binding.input_bound,(-b-root)/(2*a));hi=min(self.binding.input_bound,(-b+root)/(2*a))
            if lo<=hi:out.append((lo,hi))
        return out
    def select(self,proposal,center,radius=None):
        if not math.isfinite(float(proposal)):raise ValueError('finite conic proposal required')
        self.calls+=1;choices=[]
        from .prepared_events import execute_bound_actuator
        proposed=min(float(self.binding.high),max(float(self.binding.low),float(proposal)))
        executed=execute_bound_actuator(self.binding.path,proposed,scalar=float)[0]
        if all(self.facts(center,executed,radius)):return proposed
        for lo,hi in self.intervals(center,radius):
            # Try a direct command before the generic source-actuator inverse
            # search. No identity/affinity assumption authorizes this guess:
            # the actual source execution must lie inside the exact interval.
            candidate=min(self.binding.high,max(self.binding.low,min(hi,max(lo,Q(proposed)))))
            command=float(candidate)
            if Q(command)<lo:command=math.nextafter(command,math.inf)
            if Q(command)>hi:command=math.nextafter(command,-math.inf)
            actual=execute_bound_actuator(self.binding.path,command,scalar=float)[0]
            if not (self.binding.low<=Q(command)<=self.binding.high and lo<=Q(actual)<=hi):
                command=self.binding.command(proposal,lo,hi)
            from .prepared_events import execute_bound_actuator
            actual=execute_bound_actuator(self.binding.path,command,scalar=float)[0]
            if lo<=Q(actual)<=hi:choices.append((abs(command-float(proposal)),command))
        if not choices:raise ValueError('linear/SDP checks admit no certified input')
        command=min(choices)[1]
        from .prepared_events import execute_bound_actuator
        actual=execute_bound_actuator(self.binding.path,command,scalar=float)[0]
        if not all(self.facts(center,actual,radius)):raise ValueError('conic action exact replay failed')
        return command
    def facts(self,center,actual,radius=None):
        center,radius,warm=self._point(center,radius);actual=Q(float(actual))
        actuator=abs(actual)<=self.binding.input_bound
        domain=self._domain(center,radius,warm);tube=domain and self._linear(center,radius)
        z=[v+b*actual for v,b in zip(mv(self.flow,center),self.control)]
        self.statistics['quadratic_checks']+=1
        if warm:endpoint=domain and any(quadratic(weight,z)<=threshold for weight,threshold in self._rows(radius,warm))
        else:endpoint=domain and any(self._bank_ok(row,z,self.threshold) for row in self.endpoint)
        return bool(endpoint and actuator),bool(actuator),bool(tube)
    def numerical_endpoint_ok(self,center,radius,actual):
        # The uniform point-map budget is verified at preparation. Both the
        # numerical endpoint and true source flow are covered by ETA.
        return self.facts(center,actual,None if tuple(map(float,radius))==tuple(map(float,self.radius)) else radius)[0]
    def certificate(self):
        def strings(x):
            if isinstance(x,Q):return str(x)
            if isinstance(x,list):return list(map(strings,x))
            if isinstance(x,dict):return {k:strings(v) for k,v in x.items() if not k.startswith('float_')}
            return x
        return strings(dict(schema='clarity.pendulum-linear-sdp.v1',model_sha256=self.binding.source_hash,
            uncertainty_radius=list(self.radius),current=self.current,endpoint=self.endpoint,
            endpoint_threshold=self.threshold,numeric_endpoint_budget=self.numeric_endpoint_budget,
            whole_hold_remainder=self.remainder,linear_support='exact for the retained certified coordinate bounds',
            quadratic_support='sufficient SDP multiplier certificates, checked with exact rational inverses',
            online_corner_enumeration=False,online_optimization=False,offline_sdps=self.current_sdps+self.endpoint_sdps))


def conic_selector_factory(bundle,model):
    from .kf_checked_runtime import CheckedSelector
    return CheckedSelector(bundle,model,linear_selector=ConicPendulumSelector)
