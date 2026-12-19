"""Source-call trace refinement for the numerical composition automaton."""
import ast
from collections import defaultdict,deque
from .algebra import require
from .runtime_order import ControlSlice,FLAGS,text

ORDER={'observe':('ready','seen'),'gate_observe':('seen','gated'),
       'center':('gated','centered'),'select':('centered','selected'),
       'preview':('selected','previewed'),'facts':('previewed','facts_ready'),
       'gate_certify':('facts_ready','checked'),'authorize':('checked','authorized'),
       'physical_advance':('authorized','post')}
STAGES=tuple(dict.fromkeys([p for pair in ORDER.values() for p in pair]+['stopped']))


class TraceSlice(ControlSlice):
    def statement(self,statement,following,context):
        value=getattr(statement,'value',None)
        if isinstance(value,ast.Call):
            name=text(value.func)
            if name=='self._center' and context=='step':
                require(not value.args and not value.keywords,'source center call changed')
                return self.simple('center',following)
            if name=='self.io.preview' and context=='commit':
                require([text(a) for a in value.args]==['action'],'source physical preview uses a different command')
                return self.simple('preview',following)
        return super().statement(statement,following,context)


def guard_value(source,values):
    expression=source.replace('TRUE','True').replace('FALSE','False').replace('!',' not ').replace('&',' and ').replace('|',' or ').strip()
    tree=ast.parse(expression,mode='eval')
    require(all(isinstance(n,(ast.Expression,ast.BoolOp,ast.UnaryOp,ast.And,ast.Or,ast.Not,ast.Name,ast.Load,ast.Constant)) for n in ast.walk(tree)),
            'unsupported source trace guard')
    require(all(n.id in values for n in ast.walk(tree) if isinstance(n,ast.Name)),'unbound source trace guard')
    return eval(compile(tree,'<source-trace-guard>','eval'),{'__builtins__':{}},values)


def trace_model(source,*,broken=False,native=None):
    """The trace model of the Python step (TraceSlice) or, with native=(native source, core.h),
    of the native decision (runtime_order.NativeControlSlice, whose core.h events carry the same
    names: observe, gate_observe, center, select, preview, facts, gate_certify, authorize)."""
    mutation='omit_authorization_guard' if broken else None
    if native is None:control=TraceSlice(source,mutation=mutation)
    else:
        from .runtime_order import NativeControlSlice
        control=NativeControlSlice(source,native[0],native[1],mutation=mutation)
    reset={name:'FALSE' for name in (*FLAGS,'facts_ok','authorized_value')}
    control.nodes[control.done]['edges']=[('TRUE',control.entry,reset)]
    seed=(control.entry,'ready',False,False,0)
    reached={seed};queue=deque([seed])
    while queue:
        pc,stage,facts,authorized,mask=queue.popleft()
        for raises in (False,True):
            for choice in (False,True):
                values=dict(raises=raises,choice=choice,facts_ok=facts,authorized_value=authorized)
                for guard,destination,updates in control.nodes[pc]['edges']:
                    if not guard_value(guard,values):
                        continue
                    if destination==control.error:
                        target='stopped'
                    elif pc==control.done:
                        target='ready'
                    elif not raises and control.nodes[pc]['event'] in ORDER and (
                        control.nodes[pc]['event'] not in ('gate_observe','gate_certify','authorize') or choice):
                        target=ORDER[control.nodes[pc]['event']][1]
                    else:
                        target=stage
                    next_flags={name:bool(mask&(1<<i)) for i,name in enumerate(FLAGS)}
                    next_facts,next_authorized=facts,authorized
                    for name,expression in updates.items():
                        value=guard_value(expression,values)
                        if name in next_flags:next_flags[name]=value
                        elif name=='facts_ok':next_facts=value
                        elif name=='authorized_value':next_authorized=value
                    next_mask=sum((1<<i) for i,name in enumerate(FLAGS) if next_flags[name])
                    state=(destination,target,next_facts,next_authorized,next_mask)
                    if state not in reached:
                        reached.add(state);queue.append(state)
    # This reachable-state set is a candidate invariant, not an INVAR
    # assumption. nuXmv proves its base and closure from the source graph.
    by_pc=defaultdict(list)
    for pc,stage,facts,authorized,mask in sorted(reached):
        terms=[f'macro_stage = m_{stage}', 'facts_ok' if facts else '!facts_ok',
               'authorized_value' if authorized else '!authorized_value']
        terms += [name if mask&(1<<i) else '!'+name for i,name in enumerate(FLAGS)]
        by_pc[pc].append('('+' & '.join(terms)+')')
    clauses=[f'(pc = {pc} -> ('+' | '.join(states)+'))' for pc,states in sorted(by_pc.items())]
    clauses.append('('+' | '.join(f'pc = {pc}' for pc in sorted(by_pc))+')')
    event_guards=[]
    for pc,node in enumerate(control.nodes):
        if node['event'] in ORDER:
            required,target=ORDER[node['event']]
            accepted='' if node['event']=='physical_advance' else ' & !raises'
            if node['event'] in ('gate_observe','gate_certify','authorize'):accepted+=' & choice'
            clauses.append(f'((pc = {pc}{accepted}) -> macro_stage = m_{required})')
            event_guards.append(f'pc = {pc} & !raises'+(' & choice' if node['event'] in ('gate_observe','gate_certify','authorize') else '')+f' : m_{target};')
    clauses += [f'(pc = {control.done} -> macro_stage = m_post)',
                '(advancing -> '+' & '.join(FLAGS)+')']
    base='\n'.join(line for line in control.model().splitlines() if not line.startswith('INVARSPEC'))+'\n'
    base=base.replace('DEFINE advancing :=','VAR macro_stage : {'+', '.join('m_'+stage for stage in STAGES)+'};\nDEFINE advancing :=',1)
    errors=' | '.join(f'(pc = {pc} & ({guard}))' for pc,node in enumerate(control.nodes) for guard,dest,_ in node['edges'] if dest==control.error)
    base+='ASSIGN\n  init(macro_stage) := m_ready;\n  next(macro_stage) := case '+errors+' : m_stopped; '
    base+=f'pc = {control.done} : m_ready; '+' '.join(event_guards)+' TRUE : macro_stage; esac;\n'
    base+='INVARSPEC NAME source_call_trace_refines_composition := '+' & '.join(clauses)+';\n'
    return base,dict(verified=True,source_sha256=control.binding()['source_sha256'],
                     nodes=len(control.nodes),finite_trace_states=len(reached),macro_order=ORDER,
                     source_methods=control.binding()['methods'],
                     atomic_helper_boundary=control.binding()['atomic_helper_assumptions'])
