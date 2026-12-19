"""Source-ordered sensor execution, raw measurement selection and attack maps."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import lru_cache
from pathlib import Path
import hashlib,json,re,operator,math
from calculations import Record,expression_tree
from .linear_kf import matrix,eye


OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv,
     '<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge,
     '==':operator.eq,'!=':operator.ne,'and':lambda a,b:bool(a and b),'or':lambda a,b:bool(a or b)}


_COMPILED={}


def evaluate(node,values,scalar=float):
    """The node's value in the given arithmetic, in source operation order: compiled once per node and
    arithmetic (its constants converted once), then evaluated; the same operations as _evaluate."""
    hit=_COMPILED.get((id(node),scalar))
    if hit is None or hit[0] is not node:
        hit=_COMPILED[(id(node),scalar)]=(node,_compile(node,scalar))
    return hit[1](values)


def _compile(node,scalar):
    kind=node[0]
    if kind=='integer':
        v=int(node[1]);return lambda values:v
    if kind=='number':
        v=node[1] if isinstance(node[1],bool) else scalar(Q(node[1]));return lambda values:v
    if kind=='ref':
        name=node[1]
        def ref(values):
            if name not in values:raise ValueError('unbound source runtime symbol: '+name)
            return values[name]
        return ref
    if kind=='neg':
        a=_compile(node[1],scalar);return lambda values:-a(values)
    if kind=='not':
        a=_compile(node[1],scalar);return lambda values:not a(values)
    if kind=='if':
        c,a,b=_compile(node[1],scalar),_compile(node[2],scalar),_compile(node[3],scalar);return lambda values:a(values) if c(values) else b(values)
    if kind in OPS:
        f,a,b=OPS[kind],_compile(node[1],scalar),_compile(node[2],scalar);return lambda values:f(a(values),b(values))
    raise ValueError('unsupported source runtime operation: '+kind)


def _evaluate(node,values,scalar=float):
    """The reference interpreter (the definition the compiled evaluation follows)."""
    kind=node[0]
    if kind=='integer':return int(node[1])
    if kind=='number':return node[1] if isinstance(node[1],bool) else scalar(Q(node[1]))
    if kind=='ref':
        if node[1] not in values:raise ValueError('unbound source runtime symbol: '+node[1])
        return values[node[1]]
    if kind=='neg':return -_evaluate(node[1],values,scalar)
    if kind=='not':return not _evaluate(node[1],values,scalar)
    if kind=='if':return _evaluate(node[2] if _evaluate(node[1],values,scalar) else node[3],values,scalar)
    if kind in OPS:return OPS[kind](_evaluate(node[1],values,scalar),_evaluate(node[2],values,scalar))
    raise ValueError('unsupported source runtime operation: '+kind)


class Expression:
    def __init__(self,value=0,*,node=None):
        self.node=value.node if isinstance(value,Expression) else node if node is not None else ['number',value] if isinstance(value,bool) else ['number',str(Q(value))]
    @classmethod
    def variable(cls,name):return cls(node=['ref',name])
    def binary(self,other,op):return Expression(node=[op,self.node,Expression(other).node])
    def __add__(self,other):return self.binary(other,'+')
    __radd__=__add__
    def __sub__(self,other):return self.binary(other,'-')
    def __rsub__(self,other):return Expression(other).binary(self,'-')
    def __mul__(self,other):return self.binary(other,'*')
    __rmul__=__mul__
    def __truediv__(self,other):return self.binary(other,'/')
    def __rtruediv__(self,other):return Expression(other).binary(self,'/')
    def __neg__(self):return Expression(node=['neg',self.node])
    def __lt__(self,other):return self.binary(other,'<')
    def __le__(self,other):return self.binary(other,'<=')
    def __gt__(self,other):return self.binary(other,'>')
    def __ge__(self,other):return self.binary(other,'>=')
    def __eq__(self,other):return self.binary(other,'==')
    def __ne__(self,other):return self.binary(other,'!=')
    def __and__(self,other):return self.binary(other,'and')
    def __or__(self,other):return self.binary(other,'or')
    def negation(self):return Expression(node=['not',self.node])
    def __bool__(self):return bool(evaluate(self.node,{},Q))


def policy_bindings(u,spec):
    from .linear_policy import compile_policy
    return compile_policy(u,spec)


def attack_cases(selector,fields):
    rows=matrix(selector);m=len(rows);cases=[]
    for column,field in enumerate(fields):
        influence=[row[column] for row in rows]
        pivot=next((i for i,value in enumerate(influence) if value),None)
        if pivot is None:honest=eye(m)
        else:
            honest=[]
            for i in range(m):
                if i==pivot:continue
                row=[Q(j==i) for j in range(m)];row[pivot]=-influence[i]/influence[pivot];honest.append(row)
        assert all(sum(a*b for a,b in zip(row,influence))==0 for row in honest)
        cases.append(dict(source_field=field,influence=list(map(str,influence)),honest_projection=[[str(v) for v in row] for row in honest]))
    return cases


def selector_nodes(spec,scalar,variable):
    """The KF's measurements as functions of the raw packet: the record's
    measurement selection, a linear combination of reported readings each."""
    result=[]
    for terms in spec['measurement_selection']:
        total=None
        for field,c in terms.items():
            c=Q(c)
            if not c:continue
            term=variable('raw:'+field) if c==1 else scalar(c)*variable('raw:'+field)
            total=term if total is None else total+term
        result.append(scalar(0) if total is None else total)
    return result


def extract_contract(path,spec):
    from .linear_spec import compile_source,Polynomial,rational_rows
    source=compile_source(path,scalar=Expression,variable=Expression.variable);u=source['document']
    raw_symbols=['raw:'+field for field in spec['full_reading_fields']]
    selected=selector_nodes(spec,Expression,Expression.variable)
    selector,offset=rational_rows(selector_nodes(spec,Polynomial,Polynomial.variable),raw_symbols)
    phase=spec['origins']['execution']['delay_steps']
    if Q(spec['settings']['measurementDelaySteps'])!=phase:raise ValueError('source sampling phase and estimator delay differ')
    return dict(schema='clarity.linear-runtime-contract.v1',raw_fields=spec['full_reading_fields'],state_fields=spec['state_fields'],
        state_symbols=source['state_symbols'],input_symbols=source['input_symbols'],memory_symbols=source['memory_symbols'],
        sensor=[Expression(value).node for value in source['full_readings'].values()],
        memory=[Expression(value).node for value in source['memory_next']],
        selector=[Expression(value).node for value in selected],
        selector_matrix=selector,selector_offset=offset,
        policy=policy_bindings(u,spec),attack_cases=attack_cases(selector,spec['full_reading_fields']),
        sample_delay=phase,transition_sampling=False,initial_memory=spec['initial_memory'])


def check_contract(path,spec,contract):
    from .linear_check import LinearForm
    symbols=['raw:'+field for field in spec['full_reading_fields']]
    values=selector_nodes(spec,LinearForm,LinearForm.variable)
    rows=[];offset=[]
    for value in values:
        value=LinearForm(value);rows.append([str(value.coefficients.get(name,Q(0))) for name in symbols]);offset.append(str(value.value))
    if rows!=contract['selector_matrix'] or offset!=contract['selector_offset']:raise ValueError('independent raw-sensor selector mismatch')
    for case,field in zip(contract['attack_cases'],spec['full_reading_fields']):
        if case['source_field']!=field:raise ValueError('independent attack case identity mismatch')
        column=spec['full_reading_fields'].index(field);g=[Q(row[column]) for row in rows]
        if list(map(Q,case['influence']))!=g:raise ValueError('independent raw attack influence mismatch')
        h=matrix(case['honest_projection'])
        if any(sum(a*b for a,b in zip(row,g)) for row in h):raise ValueError('independent honest projection does not eliminate attack')
    if extract_contract(path,spec)!=contract:raise ValueError('source runtime program reconstruction mismatch')
    return dict(verified=True,source_fields=len(symbols),attack_cases=len(contract['attack_cases']))


class SourceProgram:
    def __init__(self,path,spec,contract=None):
        self.path=Path(path).resolve();self.spec=spec;self.record=contract or extract_contract(path,spec)
        self.fields=tuple(self.record['raw_fields']);self.memory=list(map(float,map(Q,self.record['initial_memory'])))
        policy=self.record['policy']
        self.scenario={key:Q(value) for key,value in policy['scenario_defaults'].items()}
        environment={'scenario:'+key:value for key,value in self.scenario.items()}
        self.context={key:self._context_value(key,evaluate(node,environment,Q)) for key,node in policy['context_program'].items()}
        self.received=None
    def _context_value(self,key,value):
        kind=self.record['policy']['context_types'][key]
        if kind=='Boolean':
            if not isinstance(value,bool):raise ValueError('source Boolean controller state is not Boolean')
            return value
        if kind=='Integer':
            if value!=int(value):raise ValueError('source Integer controller state is not integral')
            return int(value)
        result=float(value)
        if not math.isfinite(result):raise ValueError('nonfinite source controller state')
        return result
    def stage_packet(self,values):
        if len(values)!=len(self.fields):raise ValueError('source controller packet dimension mismatch')
        self.received=tuple(map(float,values))
    def advance_context(self,before,after,executed,command,next_packet):
        if self.received is None:raise ValueError('source controller packet was not staged')
        values={'context:'+key:value for key,value in self.context.items()}
        values.update({'raw:'+field:value for field,value in zip(self.fields,self.received)})
        values.update({'next_raw:'+field:value for field,value in zip(self.fields,next_packet)})
        values.update({'before:'+field:float(value) for field,value in zip(self.spec['state_fields'],before)})
        values.update({'after:'+field:float(value) for field,value in zip(self.spec['state_fields'],after)})
        values.update({'command:'+self.record['policy']['output']:float(command)})
        following={key:self._context_value(key,evaluate(node,values)) for key,node in self.record['policy']['context_updates'].items()}
        self.context=following

    def sample(self,state,executed_input,*,advance=True):
        r=self.record;values=dict(zip(r['state_symbols'],map(float,state)))
        values.update(zip(r['input_symbols'],map(float,executed_input)))
        values.update(zip(r['memory_symbols'],self.memory))
        reading=tuple(float(evaluate(node,values)) for node in r['sensor'])
        if advance:self.memory=[float(evaluate(node,values)) for node in r['memory']]
        return reading
    def selected(self,packet,*,floating=False):
        if len(packet)!=len(self.fields):raise ValueError('source sensor packet dimension mismatch')
        values={'raw:'+field:Q(float(value)) for field,value in zip(self.fields,packet)}
        result=[evaluate(node,values,Q) for node in self.record['selector']]
        return list(map(float,result)) if floating else result
    def source_context(self,requested=None):
        from .linear_spec import Polynomial
        from .linear_sensor import solve
        policy=self.record['policy'];requested=requested or {}
        if not requested:return self.context.copy()
        if set(requested)-set(policy['context']):raise ValueError('undeclared source controller context override')
        defaults=self.scenario.copy();names=list(defaults)
        symbolic={'scenario:'+key:Polynomial.variable(key) for key in names}
        rows=[];rhs=[]
        from .linear_policy import references
        for key,value in requested.items():
            if not any(ref.startswith('scenario:') for ref in references(policy['context_program'][key])):
                if value!=self.context[key]:raise ValueError('controller state is not a source scenario input')
                continue
            expression=Polynomial(evaluate(policy['context_program'][key],symbolic,Polynomial))
            row,offset=expression.affine(names)
            rows.append(row);rhs.append(Q(float(value))-offset-sum(a*defaults[name] for a,name in zip(row,names)))
        if rows:
            changes=solve(rows,rhs)
            defaults={name:defaults[name]+change for name,change in zip(names,changes)}
        environment={'scenario:'+key:value for key,value in defaults.items()}
        if not all(evaluate(node,environment,Q) for node in policy['scenario_constraints']):raise ValueError('source scenario constraints do not hold')
        changed=self.context.copy()
        if rows:
            for key,node in policy['context_program'].items():
                if any(ref.startswith('scenario:') for ref in references(node)):changed[key]=evaluate(node,environment,Q)
        self.scenario=defaults;self.context=changed
        return self.context.copy()
    def controller_inputs(self,packet,context):
        if len(packet)!=len(self.fields):raise ValueError('source controller packet dimension mismatch')
        values={'raw:'+field:float(value) for field,value in zip(self.fields,packet)}
        required=self.record['policy']['context']
        if set(context)!=set(required):raise ValueError('source controller context keys mismatch')
        values.update({'context:'+key:value for key,value in context.items()})
        return Record({field:evaluate(node,values) for field,node in self.record['policy']['bindings'].items()})
    def fork(self):
        other=object.__new__(type(self));other.__dict__=self.__dict__.copy();other.memory=self.memory.copy();other.context=self.context.copy();other.scenario=self.scenario.copy();return other
