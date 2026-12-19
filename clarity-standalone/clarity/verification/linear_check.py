"""Independent affine arithmetic checks source-to-matrix correspondence.

The builder uses sparse polynomials. This checker instead propagates a constant
and named linear contributions, rejecting products of variable contributions.
Both consume the same fully parsed source equations, without floating samples.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import hashlib
from .linear_spec import compile_source, source_contract, solve_initial_input


class LinearForm:
    def __init__(self,value=0,coefficients=None):
        if isinstance(value,LinearForm):
            self.value,self.coefficients=value.value,value.coefficients.copy()
        else:
            if isinstance(value,float):raise ValueError('inexact source literal')
            self.value=Q(value);self.coefficients={k:Q(v) for k,v in (coefficients or {}).items() if v}
    @classmethod
    def variable(cls,name):return cls(0,{name:Q(1)})
    def __add__(self,other):
        other=LinearForm(other);coefficients=self.coefficients.copy()
        for key,value in other.coefficients.items():coefficients[key]=coefficients.get(key,Q(0))+value
        return LinearForm(self.value+other.value,coefficients)
    __radd__=__add__
    def __neg__(self):return LinearForm(-self.value,{k:-v for k,v in self.coefficients.items()})
    def __sub__(self,other):return self+-LinearForm(other)
    def __rsub__(self,other):return LinearForm(other)+-self
    def __mul__(self,other):
        other=LinearForm(other)
        if self.coefficients and other.coefficients:raise ValueError('nonlinear source product')
        coefficients={k:v*other.value for k,v in self.coefficients.items()}
        coefficients.update({k:v*self.value for k,v in other.coefficients.items()})
        return LinearForm(self.value*other.value,coefficients)
    __rmul__=__mul__
    def __truediv__(self,other):
        other=LinearForm(other)
        if other.coefficients or not other.value:raise ValueError('invalid affine source denominator')
        return LinearForm(self.value/other.value,{k:v/other.value for k,v in self.coefficients.items()})
    def __rtruediv__(self,other):return LinearForm(other)/self
    def _compare(self,other):
        difference=self-LinearForm(other)
        if difference.coefficients:raise ValueError('symbolic condition is not a linear equation')
        return difference.value
    def __lt__(self,other):return self._compare(other)<0
    def __le__(self,other):return self._compare(other)<=0
    def __gt__(self,other):return self._compare(other)>0
    def __ge__(self,other):return self._compare(other)>=0
    def __eq__(self,other):return self._compare(other)==0
    def __ne__(self,other):return self._compare(other)!=0
    def __bool__(self):return bool(self._compare(0))


def check_extraction(path,record):
    from .linear_execution_check import check_execution
    check_execution(path,record)
    s=compile_source(path,scalar=LinearForm,variable=LinearForm.variable)
    x,u,m=s['state_symbols'],s['input_symbols'],s['memory_symbols']
    checked_keys=set()
    def equal(key,expected):
        checked_keys.add(key)
        if record.get(key)!=expected:raise ValueError('source extraction mismatch: '+key)
    def equations(matrix_key,offset_key,expressions,symbols):
        rows=[];constants=[]
        for expression in expressions:
            expression=LinearForm(expression)
            if set(expression.coefficients)-set(symbols):raise ValueError('unexpected source dependency')
            rows.append([str(expression.coefficients.get(name,Q(0))) for name in symbols])
            constants.append(str(expression.value))
        equal(matrix_key,rows);equal(offset_key,constants)
    equal('schema','clarity.extracted-linear.v1')
    equal('source_sha256',hashlib.sha256(Path(path).read_bytes()).hexdigest())
    equal('state_fields',s['states']);equal('state_keys',s['state_keys']);equal('input_symbols',u)
    equal('measurement_fields',s['measurements']);equal('memory_keys',s['memory_keys'])
    equal('initial_state',list(map(str,s['initial_state'])));equal('initial_memory',list(map(str,s['memory_initial'])))
    equal('period',str(s['period']));equal('settings',{k:str(v) for k,v in s['settings'].items()})
    equal('origins',s['equation_origin'])
    equal('measurement_selection',s['measurement_selection'])
    equal('quantization',{k[2:]:str(v) for k,v in s.get('quantization',{}).items()})
    equal('source_contract',source_contract(s['document']))
    n=len(x)
    f=[];g=[];offset=[]
    for expression in s['rates']:
        if set(expression.coefficients)-set(x+u):raise ValueError('unexpected source dynamics dependency')
        f.append([str(expression.coefficients.get(name,Q(0))) for name in x])
        g.append([str(expression.coefficients.get(name,Q(0))) for name in u])
        offset.append(str(expression.value))
    equal('F',f);equal('G',g);equal('offset',offset)
    equations('observation','observation_offset',s['readings'],x+u+m)
    equal('full_reading_fields',list(s['full_readings']))
    equations('full_observation','full_observation_offset',list(s['full_readings'].values()),x+u+m)
    initial_input=s['initial_input']
    if initial_input is None:
        rows=[];rhs=[]
        for expression,observed in zip(s['full_readings'].values(),s['initial_observation']):
            rows.append([expression.coefficients.get(name,Q(0)) for name in u])
            known=dict(zip(x+m,list(s['initial_state'])+list(s['memory_initial'])))
            rhs.append(observed-expression.value-sum(expression.coefficients.get(name,Q(0))*value for name,value in known.items()))
        initial_input=solve_initial_input(rows,rhs,len(u))
    equal('initial_input',list(map(str,initial_input)))
    equations('coordinates','coordinate_offset',s['coordinates'],x)
    equations('memory_update','memory_offset',s['memory_next'],x+u+m)
    if set(record['noise'])!=set(s['noise_maps']):raise ValueError('source covariance maps mismatch')
    for role,(expressions,symbols) in s['noise_maps'].items():
        expected=[]
        for value in expressions:
            if value.value or set(value.coefficients)-set(symbols):raise ValueError('invalid source noise factor')
            expected.append([str(value.coefficients.get(name,Q(0))) for name in symbols])
        if record['noise'][role]!=dict(factor=expected,symbols=symbols):raise ValueError('source noise factor mismatch')
    if set(record)!=checked_keys|{'noise'}:raise ValueError('source extraction schema mismatch')
    return dict(verified=True,equations=len(x)+len(s['readings'])+len(s['full_readings'])+len(m),
                method='exact linear-contribution arithmetic independent of polynomial extraction')
