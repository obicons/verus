"""Calculated flow, binary64 and converged-start error enclosures."""
from pathlib import Path
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math
import sys

from calculations import expression_tree
from clarity.continuous_hold import held_input_map
from .linear_spec import compile_source
from .linear_kf import matrix, mm, mv, inverse, eye, transpose, point_map
from .kf_endpoint import dot_rounding, check_arithmetic

UNIT=Q(1,2**53)
TINY=Q(1,2**1075)


def upper(value,digits=28):
    value=Q(value);scale=10**digits
    return Q(-((-value.numerator*scale)//value.denominator),scale)
def absolute_map(a,x):return [sum(abs(v)*b for v,b in zip(row,x)) for row in a]
def sqrt_upper(value):
    if value<0:raise ValueError('negative enclosure square')
    point=Q(math.sqrt(float(value)))
    while point*point<value:point=Q(math.nextafter(float(point),math.inf))
    return upper(point)


class FloatBound:
    """Exact nominal interval plus a proved absolute binary64 evaluation error."""
    def __init__(self,value=0,*,lo=None,hi=None,error=None):
        if isinstance(value,FloatBound):
            self.lo,self.hi,self.error=value.lo,value.hi,value.error
        elif lo is not None:
            self.lo,self.hi,self.error=Q(lo),Q(hi),Q(error)
        else:
            self.lo=self.hi=Q(value)
            point=float(self.lo)
            if not math.isfinite(point):raise ValueError('source constant overflows binary64')
            self.error=abs(Q(point)-self.lo)
        if self.lo>self.hi or self.error<0:raise ValueError('invalid floating enclosure')
        if max(abs(self.lo),abs(self.hi))+self.error>=Q(sys.float_info.max):
            raise ValueError('source graph may overflow binary64')
    @property
    def magnitude(self):return max(abs(self.lo),abs(self.hi))
    @classmethod
    def variable(cls,bound):
        bound=Q(bound)
        return cls(lo=-bound,hi=bound,error=UNIT*bound+TINY)
    def __add__(self,other):
        other=FloatBound(other);lo,hi=self.lo+other.lo,self.hi+other.hi
        error=self.error+other.error
        error+=UNIT*(max(abs(lo),abs(hi))+error)+TINY
        return FloatBound(lo=lo,hi=hi,error=error)
    __radd__=__add__
    def __neg__(self):return FloatBound(lo=-self.hi,hi=-self.lo,error=self.error)
    def __sub__(self,other):return self+-FloatBound(other)
    def __rsub__(self,other):return FloatBound(other)+-self
    def __mul__(self,other):
        other=FloatBound(other);products=[a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        error=self.magnitude*other.error+other.magnitude*self.error+self.error*other.error
        error+=UNIT*(self.magnitude+self.error)*(other.magnitude+other.error)+TINY
        return FloatBound(lo=min(products),hi=max(products),error=error)
    __rmul__=__mul__
    def __truediv__(self,other):
        other=FloatBound(other)
        if other.lo<=0<=other.hi:raise ValueError('source denominator enclosure contains zero')
        minimum=min(abs(other.lo),abs(other.hi));available=minimum-other.error
        if available<=0:raise ValueError('rounded denominator enclosure contains zero')
        quotients=[a/b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        error=self.error/available+self.magnitude*other.error/(minimum*available)
        error+=UNIT*(self.magnitude+self.error)/available+TINY
        return FloatBound(lo=min(quotients),hi=max(quotients),error=error)
    def __rtruediv__(self,other):return FloatBound(other)/self
    def _compare(self,other,operation):
        other=FloatBound(other)
        if self.lo!=self.hi or other.lo!=other.hi:raise ValueError('source comparison needs interval control-flow extraction')
        result=operation(self.lo,other.lo)
        if not all(operation(a,b)==result for a in (self.lo-self.error,self.hi+self.error)
                   for b in (other.lo-other.error,other.hi+other.error)):
            raise ValueError('source branch is sensitive to floating rounding')
        return result
    def __lt__(self,other):return self._compare(other,lambda a,b:a<b)
    def __le__(self,other):return self._compare(other,lambda a,b:a<=b)
    def __gt__(self,other):return self._compare(other,lambda a,b:a>b)
    def __ge__(self,other):return self._compare(other,lambda a,b:a>=b)
    def __eq__(self,other):
        other=FloatBound(other)
        if self.lo!=self.hi or other.lo!=other.hi:raise ValueError('source equality needs interval control-flow extraction')
        if self.error or other.error:
            if self.hi+self.error>=other.lo-other.error and other.hi+other.error>=self.lo-self.error:
                raise ValueError('source branch is sensitive to floating rounding')
            return False
        return self.lo==other.lo
    def __ne__(self,other):return not self==other
    def __bool__(self):return self!=0


def safety_indices(path,spec):
    from clarity.uniform_model import load
    from .linear_spec import requirement_keys
    u=load(path)
    state={key:i for i,key in enumerate(spec['state_keys'])}
    relevant=set()
    for key in requirement_keys(u):
        if key in state:relevant.add(state[key])
        elif 'u:'+key in spec['input_symbols']:pass
        elif u.is_mutable(key):raise ValueError('unresolved dynamic safety requirement: '+key)
    f=matrix(spec['F'])
    while True:
        enlarged=relevant|{j for i in relevant for j,value in enumerate(f[i]) if value}
        if enlarged==relevant:return sorted(relevant)
        relevant=enlarged


def shield_domain(path,spec,shield):
    """Check source equations and requirements against the supplied shield."""
    from .linear_binding import ShieldBinding
    binding=shield if isinstance(shield,ShieldBinding) else ShieldBinding(path,shield)
    if binding.spec!=spec:raise ValueError('supplied shield and SysML source identity mismatch')
    return binding.checked_domain()


def start_extent(path,spec):
    """|x_i| over the SysML start set (the #ScenarioConstraint's start groups, as clarity.facts and
    the episode check read them), per state in the spec's order; the declared initial state where
    the SysML gives no start groups."""
    from clarity.uniform_model import load,model_path,start_groups
    u=load(Path(path) if isinstance(path,Path) or '/' in str(path) else model_path(path))
    rel=[k.split(u.system+'::',1)[1] for k in spec['state_keys']]
    initial=[Q(v) for v in spec['initial_state']]
    groups=start_groups(u.path,tuple(rel),initial={f'{u.parser.system_part}::{r}':float(v) for r,v in zip(rel,initial)})
    out=[abs(v) for v in initial]
    for g in groups or ():
        out=[max(o,abs(Q.from_float(float(lo))),abs(Q.from_float(float(hi)))) for o,(lo,hi) in zip(out,g)]
    return out


def complete_physical_domain(spec,partial,input_bound,steps,start=None):
    """start: |x_i| at the start, per state (start_extent; the declared initial state if None)."""
    f,g=matrix(spec['F']),matrix(spec['G']);n=len(f);dt=Q(spec['period']);h=dt*steps
    unknown=[i for i,b in enumerate(partial) if b is None];known=[i for i,b in enumerate(partial) if b is not None]
    bounds=list(partial)
    # The recovery region bounds decision endpoints. Enclose the complete hold
    # before using rate bounds to integrate coordinates outside that region.
    if any(f[i][j] for i in known for j in unknown):raise ValueError('shield state subsystem is not closed')
    comparison=[[abs(f[i][j]) for j in known] for i in known]
    forcing=[sum(abs(v)*input_bound for v in g[i])+abs(Q(spec['offset'][i])) for i in known]
    terms=max(40,math.ceil(max(sum(row)*dt for row in comparison))+4)
    phi,gamma,ep,eg=held_input_map(comparison,forcing,dt,terms=terms,digits=40)
    for index,i in enumerate(known):bounds[i]=upper(sum((abs(v)+ep)*partial[j] for v,j in zip(phi[index],known))+abs(gamma[index])+eg)
    if unknown:
        comparison=[[abs(f[i][j]) for j in unknown] for i in unknown]
        forcing=[sum(abs(f[i][j])*bounds[j] for j in known)+sum(abs(v)*input_bound for v in g[i])+abs(Q(spec['offset'][i])) for i in unknown]
        norm=max(sum(row)*h for row in comparison)
        terms=max(40,math.ceil(norm)+4)
        phi,gamma,ep,eg=held_input_map(comparison,forcing,h,terms=terms,digits=40)
        # every SysML start, not only the declared initial state: a free coordinate's domain is
        # integrated from its largest start value
        start=[start[i] if start is not None else abs(Q(spec['initial_state'][i])) for i in unknown]
        for index,i in enumerate(unknown):bounds[i]=upper(sum((abs(v)+ep)*b for v,b in zip(phi[index],start))+abs(gamma[index])+eg)
    if any(v is None or v<0 for v in bounds):raise ValueError('source reachable-state enclosure did not close')
    return bounds


def memory_domain(spec,physical,input_bound,steps):
    n=len(physical);u=len(spec['input_symbols']);rows=matrix(spec['memory_update'])
    current=list(map(lambda x:abs(Q(x)),spec['initial_memory']));maximum=current[:]
    for _ in range(steps):
        current=[upper(sum(abs(v)*b for v,b in zip(row,physical+[input_bound]*u+current))+abs(Q(offset))) for row,offset in zip(rows,spec['memory_offset'])]
        maximum=[max(a,b) for a,b in zip(maximum,current)]
    return maximum


def measurement_errors(path,spec,physical,input_bound,memory):
    values={name:bound for name,bound in zip(['x:'+field for field in spec['state_fields']],physical)}
    values.update({name:input_bound for name in spec['input_symbols']})
    values.update({'m:'+name:bound for name,bound in zip(spec['memory_keys'],memory)})
    compiled=compile_source(path,scalar=FloatBound,variable=lambda name:FloatBound.variable(values.get(name,Q(1))))
    return [upper(value.error) for value in compiled['readings']]


def flow_defect(spec,kf,physical,input_bound):
    f=matrix(spec['F']);phi=matrix(kf['physical_phi']);gamma=matrix(kf['physical_gamma']);off=list(map(Q,kf['physical_offset']))
    t=matrix(kf['coordinates']);a=matrix(kf['A']);b=matrix(kf['B']);shift=list(map(Q,spec['coordinate_offset']));n=len(f)
    reach=[[i==j or bool(f[i][j]) for j in range(n)] for i in range(n)]
    for mid in range(n):
        for i in range(n):
            for j in range(n):reach[i][j]=reach[i][j] or (reach[i][mid] and reach[mid][j])
    ep=Q(kf['phi_tail'])
    phi_errors=[[Q(0) if (not reach[i][j] or all(not row[j] for row in f)) else ep for j in range(n)] for i in range(n)]
    source_g=matrix(spec['G']);tails=list(map(Q,kf['gamma_tails']))
    gamma_errors=[[tails[j] if any(reach[i][l] and source_g[l][j] for l in range(n)) else Q(0) for j in range(len(b[0]))] for i in range(n)]
    offset_error=[tails[-1] if any(reach[i][l] and Q(spec['offset'][l]) for l in range(n)) else Q(0) for i in range(n)]
    expected=mm(t,phi);implemented=mm(a,t);control=mm(t,gamma)
    nominal_offset=[v+s-w-p for v,s,w,p in zip(mv(t,off),shift,mv(a,shift),map(Q,kf['offset']))]
    result=[]
    for i in range(n):
        value=sum((abs(expected[i][j]-implemented[i][j])+sum(abs(t[i][l])*phi_errors[l][j] for l in range(n)))*physical[j] for j in range(n))
        value+=sum((abs(control[i][j]-b[i][j])+sum(abs(t[i][l])*gamma_errors[l][j] for l in range(n)))*input_bound for j in range(len(b[0])))
        value+=abs(nominal_offset[i])+sum(abs(t[i][l])*offset_error[l] for l in range(n))
        result.append(upper(value))
    return result


def measurement_model_defect(spec,kf,physical,input_bound):
    n=len(physical);t=matrix(kf['coordinates']);c=matrix(kf['C']);d=matrix(kf['D']);expected=matrix(spec['observation']);point=mm(c,t)
    shifts=mv(c,list(map(Q,spec['coordinate_offset'])))
    return [upper(sum(abs(row[j]-point[i][j])*physical[j] for j in range(n))+
            sum(abs(v-w)*input_bound for v,w in zip(row[n:n+len(d[0])],d[i]))+
            abs(Q(spec['observation_offset'][i])-shifts[i]-Q(kf['observation_offset'][i]))) for i,row in enumerate(expected)]


def arithmetic(kf,estimate_domain,input_bound,gain,score,threshold,drift):
    a,b=matrix(kf['A']),matrix(kf['B']);offset=list(map(Q,kf['offset']))
    magnitude=estimate_domain+[input_bound]*len(b[0])+[Q(1)]
    prediction=[upper(dot_rounding(row+bi+[oi],magnitude)) for row,bi,oi in zip(a,b,offset)]
    center=[sum(abs(v)*x for v,x in zip(row+bi+[oi],magnitude))+err for row,bi,oi,err in zip(a,b,offset,prediction)]
    support=[sqrt_upper((threshold+drift)*sum(row[i]*score[i][j]*row[j] for i in range(len(row)) for j in range(len(row)))) for row in gain]
    correction=[upper(UNIT*(value+extra)+TINY) for value,extra in zip(center,support)]
    return prediction,correction,support


def decision_rounding(kf,spec,physical_estimate,input_bound):
    """Error of the composed point prediction and physical-coordinate conversion."""
    t,ti=matrix(kf['coordinates']),matrix(kf['inverse_coordinates'])
    shift=list(map(Q,spec['coordinate_offset']))
    radii=absolute_map(t,physical_estimate)
    values=[FloatBound(lo=s-r,hi=s+r,error=0) for s,r in zip(shift,radii)]
    inputs=[FloatBound(lo=-input_bound,hi=input_bound,error=0)]*len(kf['B'][0])
    for _ in range(kf['delay_steps']):
        following=[]
        for row,br,offset in zip(matrix(kf['A']),matrix(kf['B']),map(Q,kf['offset'])):
            value=FloatBound(0)
            for coefficient,argument in zip(row,values):value=value+FloatBound(coefficient)*argument
            for coefficient,argument in zip(br,inputs):value=value+FloatBound(coefficient)*argument
            following.append(value+FloatBound(offset))
        values=following
    physical_shift=mv(ti,shift)
    result=[]
    for row,offset in zip(ti,physical_shift):
        value=FloatBound(0)
        for coefficient,argument in zip(row,values):value=value+FloatBound(coefficient)*argument
        result.append((value-FloatBound(offset)).error)
    return result


def start_error_kf(kf,start_error):
    """A start-error bound (physical units, one per state) in KF coordinates z = T x + c: |T| eps."""
    t=matrix(kf['coordinates'])
    return [sum(abs(a)*Q(e) for a,e in zip(row,start_error)) for row in t]


def epoch_minus_one_error(kf,eps_kf,w):
    """The converged start's error bound at the algebraic epoch -1: |A^-1| (eps + w). The KF's
    prediction from epoch -1 is its time-0 estimate; the fictitious hold from -1 to 0 has the
    per-step defect bound w (case-b/certificate/episode_error.py derives the same bound)."""
    ai=inverse(matrix(kf['A']))
    return [sum(abs(v)*(e+d) for v,e,d in zip(row,eps_kf,w)) for row in ai]


def derive_bounds(path,spec,kf,shield,detector,steps,start_error):
    """The error bounds of the protected horizon from the converged start (Assumption A): the KF
    arrives converged, with the offline steady gain, its time-0 error within start_error in every
    state (physical units; design file case_b.initial_error_bound)."""
    check_arithmetic()
    if type(steps) is not int or steps<1:raise ValueError('a positive N-step threat horizon is required')
    if set(detector)!={'cusum_threshold','cusum_drift'}:raise ValueError('only CUSUM threshold and drift are accepted')
    threshold,drift=Q(detector['cusum_threshold']),Q(detector['cusum_drift'])
    if min(threshold,drift)<=0:raise ValueError('positive detector tuning required')
    if Q(start_error)<0:raise ValueError('a nonnegative start-error bound is required')
    eps=[Q(start_error)]*len(spec['state_fields'])
    partial,input_bound,region=shield_domain(path,spec,shield)
    total=steps+kf['delay_steps']+1
    physical=complete_physical_domain(spec,partial,input_bound,total,start_extent(path,spec))
    memory=memory_domain(spec,physical,input_bound,total)
    measurement=measurement_errors(path,spec,physical,input_bound,memory)
    measurement=[a+b for a,b in zip(measurement,measurement_model_defect(spec,kf,physical,input_bound))]
    defect=flow_defect(spec,kf,physical,input_bound)
    t=matrix(kf['coordinates']);true_domain=[a+abs(Q(b)) for a,b in zip(absolute_map(t,physical),spec['coordinate_offset'])]
    a,c=matrix(kf['A']),matrix(kf['C']);n=len(a)
    eps_kf=start_error_kf(kf,eps)
    # Prior estimate domains follow checked decision-center containment. Source
    # coordinates outside that region are bounded by N applications of the
    # actual estimator map and the accepted CUSUM correction-energy bound.
    ti=matrix(kf['inverse_coordinates']);physical_a=mm(mm(ti,a),t);physical_b=mm(ti,matrix(kf['B']))
    fixed=[i for i,value in enumerate(partial) if value is not None];free=[i for i,value in enumerate(partial) if value is None]
    decision=eye(n)
    for _ in range(kf['delay_steps']):decision=mm(physical_a,decision)
    if any(decision[i][j] for i in fixed for j in free):raise ValueError('unbounded coordinates enter shield decision coordinates')
    inverse_fixed=inverse([[decision[i][j] for j in fixed] for i in fixed])
    held=[Q(0)]*n;power=eye(n)
    for _ in range(kf['delay_steps']):
        held=[v+w for v,w in zip(held,absolute_map(mm(power,physical_b),[input_bound]*len(physical_b[0])))];power=mm(physical_a,power)
    shift=list(map(Q,spec['coordinate_offset']))
    physical_offset=mv(ti,[v+b-s for v,b,s in zip(mv(a,shift),map(Q,kf['offset']),shift)])
    held_offset=[Q(0)]*n;power=eye(n)
    for _ in range(kf['delay_steps']):
        held_offset=[v+w for v,w in zip(held_offset,absolute_map(power,list(map(abs,physical_offset))))];power=mm(physical_a,power)
    zero=[Q(0)]*n;rounding_zero=decision_rounding(kf,spec,zero,input_bound)
    rounding_columns=[]
    for j in range(n):
        basis=zero[:];basis[j]=Q(1)
        value=decision_rounding(kf,spec,basis,input_bound)
        rounding_columns.append([a-b for a,b in zip(value,rounding_zero)])
    if any(rounding_columns[j][i] for i in fixed for j in free):raise ValueError('decision conversion couples an unbounded estimate coordinate')
    rounding_matrix=[[rounding_columns[j][i] for j in fixed] for i in fixed]
    comparison=mm([[abs(v) for v in row] for row in inverse_fixed],rounding_matrix)
    closure=inverse([[Q(i==j)-comparison[i][j] for j in range(len(fixed))] for i in range(len(fixed))])
    if any(v<0 for row in closure for v in row):raise ValueError('decision rounding enclosure does not close')
    fixed_bounds=mv(closure,absolute_map(inverse_fixed,[partial[i]+held[i]+held_offset[i]+rounding_zero[i] for i in fixed]))
    check_domain=zero[:]
    for i,value in zip(fixed,fixed_bounds):check_domain[i]=value
    actual_rounding=decision_rounding(kf,spec,check_domain,input_bound)
    required=absolute_map(inverse_fixed,[partial[i]+held[i]+held_offset[i]+actual_rounding[i] for i in fixed])
    if any(a<b for a,b in zip(fixed_bounds,required)):raise ValueError('decision rounding fixed point failed checking')
    def protected(initialization):
        """The protected estimate domains and arithmetic bounds from an initial error domain."""
        maximum_prediction=[Q(0)]*n;maximum_correction=[Q(0)]*n
        physical_estimate=absolute_map(ti,[bound+err for bound,err in zip(true_domain,initialization)])
        for i,value in zip(fixed,fixed_bounds):physical_estimate[i]=value
        gain,score=matrix(kf['K']),matrix(kf['S']);maximum_domain=[Q(0)]*n
        for _ in range(steps+1):
            estimate_domain=[v+abs(Q(shift)) for v,shift in zip(absolute_map(t,physical_estimate),spec['coordinate_offset'])]
            maximum_domain=[max(a,b) for a,b in zip(maximum_domain,estimate_domain)]
            pred,corr,support=arithmetic(kf,estimate_domain,input_bound,gain,score,threshold,drift)
            maximum_prediction=[max(a,b) for a,b in zip(maximum_prediction,pred)];maximum_correction=[max(a,b) for a,b in zip(maximum_correction,corr)]
            additive=absolute_map(ti,[p+c+s for p,c,s in zip(pred,corr,support)])
            following=[upper(sum(abs(physical_a[i][j])*physical_estimate[j] for j in range(n))+sum(abs(v)*input_bound for v in physical_b[i])+abs(physical_offset[i])+additive[i]) for i in range(n)]
            for i,value in zip(fixed,fixed_bounds):following[i]=value
            physical_estimate=following
        return maximum_prediction,maximum_correction,maximum_domain
    # The initial error domain is a checked fixed point: the epoch -1 bound needs the prediction
    # rounding bound, which grows with the domain.
    slack=1+Q(1,2**20)
    initialization=[upper(v*slack) for v in epoch_minus_one_error(kf,eps_kf,defect)]
    for _ in range(4):
        maximum_prediction,maximum_correction,maximum_domain=protected(initialization)
        initial=epoch_minus_one_error(kf,eps_kf,[d+p for d,p in zip(defect,maximum_prediction)])
        if all(v<=b for v,b in zip(initial,initialization)):break
        initialization=[upper(v*slack) for v in initial]
    else:raise ValueError('the start-error domain fixed point did not close')
    raw_encoding=[upper(UNIT*bound+TINY) for bound in physical]
    return dict(schema='clarity.linear-error-calculation.v1',horizon=steps,source_domain=list(map(str,physical)),
        input_bound=str(input_bound),sensor_memory_domain=list(map(str,memory)),shield_region=region,
        start_error=list(map(str,eps)),start_error_kf=list(map(str,eps_kf)),
        initialization_domain=list(map(str,initialization)),
        initial_error=list(map(str,initial)),flow_defect=list(map(str,defect)),
        prediction_arithmetic=list(map(str,maximum_prediction)),correction_arithmetic=list(map(str,maximum_correction)),
        measurement_error=list(map(str,measurement)),physical_encoding=list(map(str,raw_encoding)),
        protected_estimate_domain=list(map(str,maximum_domain)),
        provenance='source equations, source filter design, the converged start, checked supplied shield region and binary64 operation bounds')
