"""Shared transition rules for the protected dispatcher and its SMV model."""
from dataclasses import dataclass
import math
import struct


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple

    def evaluate(self, values):
        args = [a.evaluate(values) if isinstance(a, Expr) else a for a in self.args]
        if self.op == 'field': return values[args[0]]
        if self.op == 'literal': return args[0]
        if self.op == 'and': return all(args)
        if self.op == 'not': return not args[0]
        if self.op == 'eq': return args[0] == args[1]
        if self.op == 'lt': return args[0] < args[1]
        if self.op == 'add': return args[0]+args[1]
        if self.op == 'ite': return args[1] if args[0] else args[2]
        raise ValueError(self.op)

    def smv(self):
        if self.op == 'field': return self.args[0]
        if self.op == 'literal':
            value = self.args[0]
            return ('TRUE' if value else 'FALSE') if isinstance(value, bool) else str(value)
        args = [a.smv() for a in self.args]
        if self.op == 'and': return '('+' & '.join(args)+')'
        if self.op == 'not': return '(!'+args[0]+')'
        if self.op == 'ite': return '(case '+args[0]+' : '+args[1]+'; TRUE : '+args[2]+'; esac)'
        return '('+args[0]+{'eq':' = ', 'lt':' < ', 'add':' + '}[self.op]+args[1]+')'


def field(name): return Expr('field',(name,))
def lit(value): return Expr('literal',(value,))
def eq(a,b): return Expr('eq',(a,b))
def lt(a,b): return Expr('lt',(a,b))
def add(a,b): return Expr('add',(a,b))
def both(*args): return Expr('and',args)
def neg(a): return Expr('not',(a,))
def ite(a,b,c): return Expr('ite',(a,b,c))


INITIAL = dict(phase='uninitialized',step=0,verified=False,
               estimate_epoch=-1,checked_epoch=-1,checked_action=0)
INPUT_TYPES = dict(bundle_ok='boolean',initialization_ok='boolean',binding_ok='boolean',
    alarm='boolean',packet_epoch='integer',check_epoch='integer',shield_ok='boolean',
    candidate_action='integer',action_finite='boolean',dispatch_epoch='integer',delivered_action='integer',
    endpoint_ok='boolean',actuator_ok='boolean',enclosure_ok='boolean')
STATE_TYPES = dict(phase='{uninitialized, idle, observed, checked, halted, expired}',
    step='integer',verified='boolean',estimate_epoch='integer',checked_epoch='integer',checked_action='integer')

def rules(variant='correct'):
    f=field
    guards={
        'initialize':both(eq(f('phase'),lit('uninitialized')),f('bundle_ok'),f('initialization_ok'),f('binding_ok')),
        'observe':both(eq(f('phase'),lit('idle')),f('verified'),f('binding_ok'),lt(f('step'),f('horizon')),
            neg(f('alarm')),eq(f('packet_epoch'),add(f('step'),lit(1)))),
        'certify':both(eq(f('phase'),lit('observed')),f('binding_ok'),f('shield_ok'),f('action_finite'),
            f('endpoint_ok'),f('actuator_ok'),f('enclosure_ok'),
            eq(f('check_epoch'),f('estimate_epoch'))),
        'execute':both(eq(f('phase'),lit('checked')),f('verified'),f('binding_ok'),f('action_finite'),
            lt(f('step'),f('horizon')),eq(f('dispatch_epoch'),f('estimate_epoch')),
            eq(f('checked_epoch'),f('estimate_epoch')),eq(f('delivered_action'),f('checked_action'))),
    }
    if variant=='ignore_alarm':
        guards['observe']=Expr('and',tuple(x for x in guards['observe'].args if x!=neg(f('alarm'))))
    if variant=='stale_estimate':
        guards['certify']=Expr('and',tuple(x for x in guards['certify'].args if x!=eq(f('check_epoch'),f('estimate_epoch'))))
    if variant=='changed_action':
        guards['execute']=Expr('and',tuple(x for x in guards['execute'].args if x!=eq(f('delivered_action'),f('checked_action'))))
    for name in ('endpoint_ok','actuator_ok','enclosure_ok'):
        if variant=='omit_'+name:guards['certify']=Expr('and',tuple(x for x in guards['certify'].args if x!=f(name)))
    updates={
        'initialize':dict(phase=lit('idle'),verified=lit(True)),
        'observe':dict(phase=lit('observed'),estimate_epoch=f('packet_epoch')),
        'certify':dict(phase=lit('checked'),checked_epoch=f('check_epoch'),checked_action=f('candidate_action')),
        'execute':dict(phase=ite(lt(add(f('step'),lit(1)),f('horizon')),lit('idle'),lit('expired')),
            step=add(f('step'),lit(1))),
    }
    return guards,updates


def transition(state,event,inputs,horizon):
    if type(horizon) is not int or horizon<1: raise ValueError('positive integer horizon required')
    if set(inputs)!=set(INPUT_TYPES): raise ValueError('all evidence fields are required')
    for name,kind in INPUT_TYPES.items():
        expected=bool if kind=='boolean' else int
        if type(inputs[name]) is not expected: raise ValueError('invalid evidence type: '+name)
    if event not in ('idle','initialize','observe','certify','execute'): raise ValueError('unknown event')
    values=dict(state,**inputs,horizon=horizon)
    if event=='idle': return dict(state),False
    guards,updates=rules()
    if not guards[event].evaluate(values): return dict(state,phase='halted'),False
    result=dict(state)
    result.update({name:expr.evaluate(values) for name,expr in updates[event].items()})
    return result,event=='execute'


def action_token(action):
    value=float(action)
    if not math.isfinite(value): raise ValueError('finite action required')
    return struct.unpack('!Q',struct.pack('!d',value))[0]


class DispatchGate:
    """Execute the same rule table emitted to nuXmv."""
    def __init__(self,horizon,binding,*,bundle_verified):
        if type(horizon) is not int or horizon<1 or not bundle_verified: raise ValueError('verified bundle and positive integer horizon required')
        self.horizon=int(horizon);self.binding=binding;self.state=dict(INITIAL)

    def event(self,event,*,binding,**evidence):
        defaults=dict(bundle_ok=True,initialization_ok=False,binding_ok=binding==self.binding,
            alarm=True,packet_epoch=-1,check_epoch=-1,shield_ok=False,candidate_action=0,
            action_finite=True,dispatch_epoch=-1,delivered_action=0,endpoint_ok=False,actuator_ok=False,enclosure_ok=False)
        forbidden=set(evidence)-set(INPUT_TYPES)
        if forbidden or 'binding_ok' in evidence or 'bundle_ok' in evidence:
            raise ValueError('invalid evidence fields')
        defaults.update(evidence)
        self.state,authorized=transition(self.state,event,defaults,self.horizon)
        return authorized

    def initialize(self,*,binding,initialization_ok):
        self.event('initialize',binding=binding,initialization_ok=bool(initialization_ok))
        return self.state['phase']=='idle'

    def observe(self,*,binding,packet_epoch,alarm):
        self.event('observe',binding=binding,packet_epoch=packet_epoch,alarm=bool(alarm))
        return self.state['phase']=='observed'

    def certify(self,*,binding,estimate_epoch,action,shield_ok,endpoint_ok=False,actuator_ok=False,enclosure_ok=False):
        try: token=action_token(action)
        except ValueError:
            self.state['phase']='halted'
            raise
        self.event('certify',binding=binding,check_epoch=estimate_epoch,
            candidate_action=token,shield_ok=bool(shield_ok),endpoint_ok=endpoint_ok,actuator_ok=actuator_ok,enclosure_ok=enclosure_ok)
        return self.state['phase']=='checked'

    def execute(self,*,binding,estimate_epoch,action):
        try: token=action_token(action)
        except ValueError:
            self.state['phase']='halted'
            raise
        if not self.event('execute',binding=binding,dispatch_epoch=estimate_epoch,delivered_action=token):
            raise RuntimeError('dispatch rejected')
        return float(action)
