"""Quantitative interfaces and source bindings for final composition."""
import ast
import copy
import hashlib
import json
import math
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import require, matrix, mm, mv
from .runtime_equations import EquationBinding, canonical
from .backend_bindings import return_value


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def absolute(a,x):
    return [sum(abs(v)*b for v,b in zip(row,x)) for row in a]


def context(device,directory,domains):
    """The quantitative interface of a linear model's protected loop, from the converged start
    (Assumption A): start epoch -1, the bundle's epoch -1 error bound, CUSUM 0."""
    profile=json.loads((directory/'setup.json').read_text())['profile']
    envelope=json.loads((directory/'envelope.json').read_text())
    rows=[json.loads(line) for line in (directory/'certificates.jsonl').read_text().splitlines()]
    bound=Q(profile['construction']['bounds']['input_bound'])
    result=dict(device=device,horizon=profile['horizon'],start_epoch=-1,
                delay=profile['construction']['kf']['delay_steps'],
                threshold=str(Q(float(profile['config']['cusum_threshold']))),
                drift=str(Q(float(profile['config']['cusum_drift']))),cases=[],
                channels=len(profile['S']),input_limits=[str(-bound),str(bound)],
                initial_input=profile['construction']['model']['initial_input'][0])
    if _method(device) == 'free-coordinate':
        result.update(region_limits=[['0','1']],safety_limits=[str(-Q(domains['tables'][device]['angle_limit'])),domains['tables'][device]['angle_limit']],
                      free_coordinate=domains['free_coordinates'][0])
    elif _method(device) == 'centred':
        limit=domains['tables'][device]['safety_limit']
        result.update(region_limits=[['0','1']],safety_limits=[str(-Q(limit)),limit])
    else:
        # Buck: two safety quantities; the first (current) is listed, the voltage
        # limits are in table_limits (both checked by the table certificate).
        limits=domains['tables'][device]['table_limits']
        result.update(region_limits=[['0','1']],safety_limits=list(limits[0]),table_limits=limits)
    indices=profile['construction']['bounds']['shield_region']['indices']
    radius=list(map(lambda v:Q(float(v)),envelope['radius']))
    margin=list(map(Q,profile['decision_rounding']))
    for h in range(result['channels']):
        raw=[]
        for index in indices:
            values=[Q(row['bound']) for row in rows if row['honest']==h and row['coordinate']==index]
            require(values,'missing final support coordinate')
            scale=Q(profile['scale'][index])   # the SysML reading scale (1 for unscaled readings)
            raw.append(max(values)*scale)
        require(len(radius)==len(raw)==len(margin),'final interface dimension mismatch')
        require(all(0<=b and 0<=m and b+m<=r for b,m,r in zip(raw,margin,radius)),'published radius does not cover actual raw support plus admitted conversion')
        result['cases'].append(dict(honest=h,raw_bounds=list(map(str,raw)),conversion=list(map(str,margin)),
                                    runtime_radius=list(map(str,radius)),initial_error=profile['initial'],nonlinear=None))
    return result


def linear_domain_tube(profile):
    """Uniform source-domain bounds for all times in a safe source hold."""
    from clarity.continuous_hold import held_input_map
    block=profile['construction']
    spec,bounds=block['model'],block['bounds']
    indices=bounds['shield_region']['indices']
    f,g=matrix(spec['F']),matrix(spec['G'])
    omitted=set(range(len(f)))-set(indices)
    require(all(not f[i][j] for i in indices for j in omitted),'final source tube has an unclosed subsystem')
    a=[[abs(f[i][j]) for j in indices] for i in indices]
    initial=[Q(bounds['shield_region']['bounds'][i]) for i in indices]
    forcing=[sum(abs(v)*Q(bounds['input_bound']) for v in g[i])+abs(Q(spec['offset'][i])) for i in indices]
    h=Q(spec['period'])
    terms=max(40,math.ceil(max(sum(row)*h for row in a))+4)
    phi,gamma,ep,eg=held_input_map(a,forcing,h,terms=terms,digits=40)
    required=[sum((abs(v)+ep)*r for v,r in zip(row,initial))+abs(b)+eg for row,b in zip(phi,gamma)]
    allocated=[Q(bounds['source_domain'][i]) for i in indices]
    require(all(v<=b for v,b in zip(required,allocated)),'whole-hold source comparison exceeds the transition-defect domain')
    return dict(verified=True,source_sha256=profile['model_sha256'],indices=indices,
                required=list(map(str,required)),allocated=list(map(str,allocated)),
                all_times=True,comparison='Nonnegative source power series and its monotone tail at h bound every time in [0,h].')


def bind_composition(root):
    b=EquationBinding(root)
    runtime='clarity/verification/kf_checked_runtime.py'
    constructor=b.method(runtime,'ProtectedExecution','__init__')
    b.assign(constructor,'self.binding','(bundle.content_sha256,source_hash)')
    b.assign(constructor,'self.gate','DispatchGate(bundle.horizon,self.binding,bundle_verified=True)')
    step=b.method(runtime,'ProtectedExecution','step')
    body=step.body[0].body
    proxy=copy.deepcopy(step);proxy.body=body
    b.assign(proxy,'epoch',"self.gate.state['step']+1")
    b.assign(proxy,'center','self._center()')
    b.immutable_locals(step,{'center':1,'epoch':1,'action':1})
    commit=b.method(runtime,'ProtectedExecution','_commit')
    b.assign(commit,'actual','self.io.preview(action)')
    b.assign(commit,'facts','self.selector.facts(center,actual,self._held_input,epoch,radius=radius)')
    b.guard(commit,'not all(facts)')
    b.guard(commit,'action_token(delivered)!=action_token(actual)')
    protected=next(n for n in commit.body if isinstance(n,ast.If) and ast.unparse(n.test)=='protected')
    proxy.body=protected.body
    b.assign(proxy,'after, authorized',"transition(self.gate.state,'execute',evidence,self.gate.horizon)")
    b.guard(proxy,'not authorized')
    post=[n for n in commit.body if isinstance(n,ast.If) and ast.unparse(n.test)=='protected'][-1]
    proxy.body=post.body
    b.assign(proxy,'self.gate.state','after')
    require(not any(isinstance(n,ast.Assign) and any(ast.unparse(t) in ('self.estimate','self._packet_epoch') for t in n.targets)
                    for n in ast.walk(commit)),'commit overwrites the certified filter snapshot')
    # Table shield: the runtime selector is the table shield.
    factory=b.function('clarity/verification/taylor_box.py','taylor_selector_factory')
    return_value(factory,'CheckedSelector(bundle, model, linear_selector=TaylorBoxSelector)')
    # The exact positive-inverse checker and Python/SMV operator interpreter
    # are in the explicit checker boundary, with their source identities bound.
    for relative in ('clarity/verification/kf_protocol.py','clarity/verification/kf_certificate_replay.py'):
        b.paths[relative]=hashlib.sha256((root/relative).read_bytes()).hexdigest()
    proto='clarity/verification/kf_protocol.py'
    event=b.method(proto,'DispatchGate','event')
    b.assign(event,'self.state, authorized','transition(self.state,event,defaults,self.horizon)')
    transition=b.function(proto,'transition')
    b.assign(transition,'guards, updates','rules()')
    b.assign(transition,'values','dict(state,**inputs,horizon=horizon)')
    evaluate=b.method(proto,'Expr','evaluate')
    b.assign(evaluate,'args','[a.evaluate(values) if isinstance(a,Expr) else a for a in self.args]')
    expected_ops={'field':'values[args[0]]','literal':'args[0]','and':'all(args)','not':'not args[0]',
                  'eq':'args[0]==args[1]','lt':'args[0]<args[1]','add':'args[0]+args[1]',
                  'ite':'args[1] if args[0] else args[2]'}
    branches=[n for n in evaluate.body if isinstance(n,ast.If)]
    require(len(branches)==len(expected_ops),'runtime protocol expression language changed')
    for node in branches:
        name=node.test.comparators[0].value if isinstance(node.test,ast.Compare) else None
        require(name in expected_ops and ast.dump(node.test,include_attributes=False)==canonical("self.op=="+repr(name))
                and len(node.body)==1 and isinstance(node.body[0],ast.Return)
                and ast.dump(node.body[0].value,include_attributes=False)==canonical(expected_ops[name]),
                'runtime protocol operator meaning changed: '+str(name))
    smv=b.method(proto,'Expr','smv')
    return_value(smv,"'('+args[0]+{'eq':' = ','lt':' < ','add':' + '}[self.op]+args[1]+')'")
    for name,expression in (
        ('and',"'('+' & '.join(args)+')'"),('not',"'(!'+args[0]+')'"),
        ('ite',"'(case '+args[0]+' : '+args[1]+'; TRUE : '+args[2]+'; esac)'")):
        node=next(n for n in smv.body if isinstance(n,ast.If) and ast.dump(n.test,include_attributes=False)==canonical('self.op=='+repr(name)))
        require(len(node.body)==1 and isinstance(node.body[0],ast.Return) and ast.dump(node.body[0].value,include_attributes=False)==canonical(expression),
                'SMV protocol operator meaning changed: '+name)
    token=b.function(proto,'action_token')
    b.guard(token,'not math.isfinite(value)')
    return_value(token,"struct.unpack('!Q',struct.pack('!d',value))[0]")
    return dict(verified=True,source_sha256=b.paths,checked_relations=b.records,
                table_shield_selector_bound=True,
                runtime_context=['same bundle/source','current packet and estimate epochs','same command token','same converted physical input'],
                trusted_atomic_helpers='Controller/attack callbacks return proposals/packets; they do not mutate protected state or advance the plant.')
