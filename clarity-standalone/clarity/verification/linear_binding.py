"""Computational correspondence between a supplied shield and source variables."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import itertools,json,re,math
from clarity.uniform_model import load
from .linear_spec import extract_linear,requirement_rows,command_domain_bounds
from .linear_kf import matrix


def source_path(model):
    value=getattr(model,'source_path',None) or getattr(model,'path',None)
    if value is None:raise ValueError('a source-bound model path is required')
    return Path(value).resolve()


def requirement_signature(path,spec,permutation):
    """The #Prohibitions as affine rows over the state in reference order and
    the executed input, so two sources compare by mathematics, not names."""
    n=len(spec['state_keys']);m=len(spec['input_symbols'])
    symbols=['state:'+str(permutation[i]) for i in range(n)]+['input:'+str(j) for j in range(m)]
    order=['state:'+str(i) for i in range(n)]+['input:'+str(j) for j in range(m)]
    rows=[]
    for _,coefficients,offset,op in requirement_rows(load(path),spec,symbols):
        by_symbol=dict(zip(symbols,coefficients))
        rows.append(json.dumps([op,[str(by_symbol[s]) for s in order],str(offset)]))
    return sorted(rows)


def state_correspondence(path,reference_path):
    actual=extract_linear(path,linear=True);reference=extract_linear(reference_path,linear=True)
    n=len(actual['state_fields'])
    if len(actual['input_symbols'])!=1:raise ValueError('the supplied shield has a scalar executed-input interface')
    if len(reference['state_fields'])!=n or actual['period']!=reference['period']:
        raise ValueError('supplied shield/source state or period mismatch')
    f,g=matrix(actual['F']),matrix(actual['G']);rf,rg=matrix(reference['F']),matrix(reference['G'])
    identity=tuple(range(n));expected=requirement_signature(reference_path,reference,identity)
    for permutation in itertools.permutations(range(n)):
        if (all(f[i][j]==rf[permutation[i]][permutation[j]] for i in range(n) for j in range(n))
            and all(g[i]==rg[permutation[i]] and Q(actual['offset'][i])==Q(reference['offset'][permutation[i]]) for i in range(n))
            and requirement_signature(path,actual,permutation)==expected):
            return actual,reference,permutation
    raise ValueError('supplied shield/source equations or safety requirements differ')


def extract_command_domain(path):
    low,low_open,high,high_open=command_domain_bounds(load(path))
    def inward(value,lower,strict):
        point=float(value)
        if not math.isfinite(point):raise ValueError('source command domain overflows binary64')
        rounded=Q(point)
        outside=(rounded<=value if strict else rounded<value) if lower else (rounded>=value if strict else rounded>value)
        if outside:point=math.nextafter(point,math.inf if lower else -math.inf)
        if not math.isfinite(point):raise ValueError('source command domain has no finite endpoint')
        return Q(point)
    lower=inward(low,True,low_open);upper=inward(high,False,high_open)
    if lower>upper:raise ValueError('source command domain contains no binary64 command')
    return dict(lower=str(low),upper=str(high),lower_open=low_open,upper_open=high_open,
                binary64_lower=str(lower),binary64_upper=str(upper))


def command_domain(path):
    record=extract_command_domain(path)
    return Q(record['binary64_lower']),Q(record['binary64_upper'])



def _offset(shield):
    """Whether the shield is the table shield of the offset recovery method (clarity.methods)."""
    name = getattr(getattr(shield, 'model', None), 'name', None)
    if name is None:
        return False
    from clarity.methods import of
    return of(name) == 'offset'

class ShieldBinding:
    def __init__(self,path,shield):
        self.path=Path(path).resolve();self.shield=shield
        ref=getattr(shield,'model_path',None)
        if ref is None:ref=source_path(shield.model)
        self.spec,self.reference,self.permutation=state_correspondence(self.path,ref)
        self.source_hash=self.spec['source_sha256']
        from .linear_bounds import safety_indices
        candidates=safety_indices(ref,self.reference)
        f,g=matrix(self.reference['F']),matrix(self.reference['G'])
        if hasattr(shield,'recovery'):
            a,b=matrix(shield.A),list(map(Q,shield.B));self.kind='recovery'
        elif _offset(shield):
            # Buck table shield (FirstOrderDevice): exact A, B from the SysML.
            from clarity.prepared_devices.buck_taylor_recovery import source_system
            A,B=source_system(shield.model)[:2];a,b=[list(r) for r in A],list(B);self.kind='table'
        else:
            a,b=matrix(shield.model.Aq),list(map(Q,shield.model.Bq));self.kind='centred'
        orders=[order for order in itertools.permutations(candidates) if [[f[i][j] for j in order] for i in order]==a and [g[i][0] for i in order]==b]
        if not orders:raise ValueError('supplied shield state layout does not match its source equations')
        reference_order=orders[0];self.indices=tuple(self.permutation.index(i) for i in reference_order)
        self.state_keys=tuple(self.spec['state_keys'][i] for i in self.indices)
        self.command_domain=extract_command_domain(self.path)
        self.low,self.high=Q(self.command_domain['binary64_lower']),Q(self.command_domain['binary64_upper'])
        # The proof's domain and rounding bounds use |u| <= input_bound; the buck's
        # duty domain (SysML) is inside |u| <= 1.
        self.input_bound=Q(shield.voltage) if self.kind=='recovery' else max(abs(self.low),abs(self.high)) if self.kind=='table' else Q(shield.Vq)
        self.model=getattr(shield,'model',None)
        if any(Q(self.spec['offset'][i]) for i in self.indices):raise ValueError('supplied shield does not certify this affine forcing')
        self.prepared_bindings=verify_prepared_shield(self.path,self.spec,self.indices,shield)
    def checked_domain(self):
        from .linear_bounds import upper
        if self.kind=='recovery':
            from clarity.pendulum.recoverability import RecoveryCertificate,value
            checked=RecoveryCertificate(self.shield);finite=list(checked.bounds)
            if value(tuple(Q(self.spec['initial_state'][i]) for i in self.indices))>1:raise ValueError('source reset outside supplied shield region')
            witness=checked.report['sha256']
        elif self.kind=='centred':
            # Table shield: the motor's Taylor-checked recovery
            # region (dc_motor/taylor_recovery.py); its coordinate extents.
            from clarity.dc_motor.taylor_recovery import MotorTaylorRecovery,W as MW,inverse2,sqrt_upper,value as mvalue
            checked=MotorTaylorRecovery(self.shield.model);initial=tuple(Q(self.spec['initial_state'][i]) for i in self.indices)
            if mvalue(initial)>1:raise ValueError('source reset outside supplied shield region')
            inv=inverse2(MW);finite=[sqrt_upper(inv[0][0]),sqrt_upper(inv[1][1])];witness=dict(checked.report)
        box=input_box=None
        if self.kind=='table':
            # Buck: the Taylor-checked recovery ellipsoid around X0;
            # magnitude bounds |X0_i| + extent_i, and the exact box X0_i +- extent_i.
            from clarity.prepared_devices.buck_taylor_recovery import BuckTaylorRecovery,W as BW,inverse2 as binv,sqrt_upper as bsqrt,value as bvalue
            checked=BuckTaylorRecovery(self.shield.model);initial=tuple(Q(self.spec['initial_state'][i]) for i in self.indices)
            if bvalue(checked.z(initial))>1:raise ValueError('source reset outside supplied shield region')
            inv=binv(BW);extent=[bsqrt(inv[0][0]),bsqrt(inv[1][1])];X0=checked.X0
            finite=[abs(c)+e for c,e in zip(X0,extent)];witness=dict(checked.report)
            box={i:(c-e,c+e) for i,c,e in zip(self.indices,X0,extent)};input_box=(self.low,self.high)
        partial=[None]*len(self.spec['state_fields'])
        for i,value in zip(self.indices,finite):partial[i]=Q(value)
        from .linear_limits import verify_region
        verify_region(self.path,self.spec,partial,self.input_bound,box=box,input_box=input_box)
        return partial,self.input_bound,dict(kind='source-checked supplied shield',command_domain=self.command_domain,prepared_bindings=self.prepared_bindings,indices=list(self.indices),bounds=[None if v is None else str(v) for v in partial],
            input_bound=str(self.input_bound),witness=witness,applicability='source equations, safety requirements and supplied shield acceptance checks')
    def interval(self,state):
        if self.kind=='recovery':
            self.shield.select_state(0.,state);return float(self.shield.last['lower']),float(self.shield.last['upper'])
        if self.kind=='table':return self.shield.prediction.interval(state)
        return self.shield.interval(state)
    def accepts(self,state,voltage):
        try:
            if self.kind=='recovery':return self.shield.select_state(float(voltage),state)[0]==float(voltage)
            if self.kind=='table':
                lo,hi=self.shield.prediction.interval(state);return lo<=float(voltage)<=hi
            lo,hi=self.shield.interval(state)
            return lo<=float(voltage)<=hi and self.shield.taylor.accepts(state,float(voltage))
        except (ValueError,ArithmeticError,RuntimeError):return False
    def command(self,proposal,low,high):
        from .linear_actuator import execute_bound_actuator
        def output(command):return float(execute_bound_actuator(self.path,command,scalar=float)[0])
        command=min(float(self.high),max(float(self.low),float(proposal)));actual=output(command)
        if low<=actual<=high:return command
        target=min(high,max(low,actual));left,right=float(self.low),float(self.high)
        fl,fr=output(left),output(right)
        if not min(fl,fr)<=target<=max(fl,fr):raise ValueError('source actuator cannot realize certified input interval')
        increasing=fl<=fr;feasible=[]
        for candidate,value in ((left,fl),(right,fr)):
            if low<=value<=high:feasible.append((abs(value-target),candidate))
        for _ in range(128):
            mid=left+(right-left)/2
            if mid==left or mid==right:break
            value=output(mid)
            if low<=value<=high:feasible.append((abs(value-target),mid))
            if value==target:return mid
            if (value<target)==increasing:left=mid
            else:right=mid
        for candidate in (left,right):
            value=output(candidate)
            if low<=value<=high:feasible.append((abs(value-target),candidate))
        if feasible:return min(feasible)[1]
        raise ValueError('no source command found inside the certified physical-input interval')


def verify_prepared_shield(path,spec,indices,shield):
    """Bind retained first-order certificates by mathematics, rather than bytes."""
    tables=[]
    prediction=getattr(shield,'prediction',None)
    if prediction is not None and hasattr(prediction,'manifest'):tables.append(prediction)
    prepared=getattr(getattr(shield,'taylor',None),'prepared',None)
    if prepared is not None:tables.append(prepared)
    if not tables:return []
    from .linear_limits import source_limits
    from clarity.taylor_lookup.common import HERE,sha
    limits,_=source_limits(path,spec);n=len(spec['state_fields'])
    f=matrix(spec['F']);g=matrix(spec['G']);bindings=[]
    for table in tables:
        relative='inputs/'+table.name+'.json';recipe_path=HERE/relative
        digest=sha(recipe_path)
        if table.manifest['files'].get(relative)!=digest:raise ValueError('prepared shield mathematical inputs changed')
        recipe=json.loads(recipe_path.read_text())
        if (recipe.get('kind')!='lti' or recipe['n']!=len(indices) or Q(recipe['h'])!=Q(spec['period']) or
            matrix(recipe['A'])!=[[f[i][j] for j in indices] for i in indices] or
            list(map(Q,recipe['B']))!=[g[i][0] for i in indices] or
            any(Q(spec['offset'][i]) or any(f[i][j] for j in set(range(n))-set(indices)) for i in indices)):
            raise ValueError('prepared shield dynamics or timing differ from the SysML source')
        if _offset(shield):
            from .linear_spec import command_domain_bounds
            low,_,high,_=command_domain_bounds(load(path))
            if [Q(v) for v in recipe['action']]!=[low,high]:raise ValueError('prepared shield input range is not the source command domain')
        else:
            bound=Q(shield.voltage if hasattr(shield,'recovery') else shield.Vq)
            if not Q(recipe['action'][0])<=-bound<=bound<=Q(recipe['action'][1]):
                raise ValueError('prepared shield input range does not cover the supplied shield')
        for coordinate,interval in zip(recipe['yi'],recipe['limits']):
            actual=limits.get(indices[coordinate])
            if actual is None or actual[0] is None or actual[1] is None or not actual[0]<=Q(interval[0])<=Q(interval[1])<=actual[1]:
                raise ValueError('prepared shield limits do not imply the SysML source prohibitions')
        bindings.append(dict(model=table.name,mathematical_inputs_sha256=digest,
            prepared_payload_sha256=table.spec['sha256'],indices=list(indices)))
    return bindings
