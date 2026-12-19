"""Conservative control-flow slice of the actual protected source methods.

Numeric expressions and atomic helper calls may fail nondeterministically.
Their mathematical meanings are not proved here. This slice proves the order
of successful checks before the physical advance in one protected attempt.
"""
import ast
import copy
import hashlib
from .algebra import require


FLAGS = ('observed', 'accepted', 'selected', 'facts_checked', 'gate_checked',
         'authorized_checked', 'owner_checked', 'actuator_checked')


def text(node):
    return ast.unparse(node)


class ControlSlice:
    def __init__(self, source, *, mutation=None):
        self.source = source
        tree = ast.parse(source)
        self.methods = {(c.name, f.name): f for c in tree.body if isinstance(c, ast.ClassDef)
                        for f in c.body if isinstance(f, ast.FunctionDef)}
        for key in (('ProtectedExecution', 'step'), ('ProtectedExecution', '_commit'), ('SourceModelIO', 'commit')):
            require(sum(isinstance(n, ast.Return) for n in ast.walk(self.methods[key])) == 1,
                    'source control slice requires the supported single-exit methods')
        protected = self.methods['ProtectedExecution', '_commit']
        io = self.methods['SourceModelIO', 'commit']
        step = self.methods['ProtectedExecution', 'step']
        for function, counts in ((step, {'self._observe': 1, 'self.gate.observe': 1, 'self.selector.action': 1, 'self._commit': 1}),
                                 (protected, {'self.io.preview': 1, 'self.selector.facts': 1, 'self.gate.certify': 1, 'transition': 1, 'self.io.commit': 1}),
                                 (io, {'self.preview': 1, 'self._plant.advance': 1})):
            calls = [text(n.func) for n in ast.walk(function) if isinstance(n, ast.Call)]
            require(all(calls.count(name) == count for name, count in counts.items()), 'unsupported source safety-call multiplicity')
        for function, counts in ((step, {'action': 1}),
                                 (protected, {'actual': 1, 'facts': 1, 'after': 1, 'authorized': 1, 'action': 0, 'center': 0, 'epoch': 0}),
                                 (io, {'expected': 0, 'action': 0, 'owner': 0, 'executed': 1})):
            stores = [n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            require(all(stores.count(name) == count for name, count in counts.items()), 'checked local value is reassigned in the source')
        self.nodes = []
        self.error = self.node('terminated')
        self.done = self.node('completed')
        self.nodes[self.error]['edges'] = [('TRUE', self.error, {})]
        self.nodes[self.done]['edges'] = [('TRUE', self.done, {})]
        step = self.methods['ProtectedExecution', 'step']
        require(len(step.body) == 1 and isinstance(step.body[0], ast.Try), 'protected attempt requires its source exception boundary')
        handler = step.body[0].handlers
        require(len(handler) == 1 and text(handler[0].type) == 'Exception', 'unsupported protected exception boundary')
        require(any(isinstance(n, ast.Assign) and [text(t) for t in n.targets] == ["self.gate.state['phase']"]
                    and isinstance(n.value, ast.Constant) and n.value.value == 'halted' for n in handler[0].body),
                'source exception path does not halt execution')
        if mutation == 'omit_authorization_guard':
            f = copy.deepcopy(self.methods['ProtectedExecution', '_commit'])
            class Remove(ast.NodeTransformer):
                def visit_If(self, node):
                    if text(node.test) == 'not authorized':
                        return []
                    return self.generic_visit(node)
            self.methods['ProtectedExecution', '_commit'] = Remove().visit(f)
        require(mutation in (None, 'omit_authorization_guard'), 'unknown runtime-order mutation')
        self.entry = self.body(step.body, self.done, 'step')

    def node(self, event, edges=None):
        self.nodes.append(dict(event=event, edges=edges or []))
        return len(self.nodes)-1

    def body(self, statements, following, context):
        for statement in reversed(statements):
            following = self.statement(statement, following, context)
        return following

    def simple(self, event, following, updates=None):
        return self.node(event, [('raises', self.error, {}), ('!raises', following, updates or {})])

    def statement(self, statement, following, context):
        if isinstance(statement, ast.Raise):
            return self.error
        if isinstance(statement, ast.Return):
            return self.simple('return_value', following)
        if isinstance(statement, ast.Try):
            require(not statement.finalbody and not statement.orelse, 'unsupported try/finally in source control slice')
            for handler in statement.handlers:
                require(handler.body and isinstance(handler.body[-1], ast.Raise), 'source exception handler resumes execution')
                require(not any(isinstance(n, ast.Call) and text(n.func) in
                                ('self._plant.advance', 'self.io.commit', 'self._commit')
                                for n in ast.walk(handler)), 'source exception handler advances the plant')
            return self.body(statement.body, following, context)
        if isinstance(statement, (ast.For, ast.While)):
            header = self.node('data_loop')
            after_loop = self.body(statement.orelse, following, context)
            inside = self.body(statement.body, header, context)
            self.nodes[header]['edges'] = [('raises', self.error, {}),
                                          ('!raises & choice', inside, {}), ('!raises & !choice', after_loop, {})]
            return header
        if isinstance(statement, ast.If):
            yes = self.body(statement.body, following, context)
            no = self.body(statement.orelse, following, context)
            condition, passed, event = self.condition(statement.test, context)
            return self.node(event, [('raises', self.error, {}),
                                     ('!raises & ('+condition+')', yes, {}),
                                     ('!raises & !('+condition+')', no, passed)])
        require(isinstance(statement, (ast.Assign, ast.AugAssign, ast.Expr, ast.Delete, ast.Pass, ast.Import, ast.ImportFrom)),
                'unsupported source statement: '+type(statement).__name__)
        value = getattr(statement, 'value', None)
        call = value if isinstance(value, ast.Call) else None
        name = text(call.func) if call is not None else ''
        if name == 'self._commit':
            require(context == 'step' and [text(a) for a in call.args] == ['action', 'center', 'epoch'],
                    'protected commit argument binding changed')
            require(not any(k.arg == 'protected' and text(k.value) != 'True' for k in call.keywords),
                    'protected commit disabled by source call')
            return self.body(self.methods['ProtectedExecution', '_commit'].body, following, 'commit')
        if name == 'self.io.commit':
            require(context == 'commit' and [text(a) for a in call.args] == ['self._owner', 'action', 'actual'],
                    'checked physical-input binding changed')
            return self.body(self.methods['SourceModelIO', 'commit'].body, following, 'io')
        if name == 'self._plant.advance':
            require(context == 'io' and [text(a) for a in call.args] == ['expected'],
                    'source advances an unchecked physical input')
            return self.simple('physical_advance', following)
        if name == 'self._observe':
            require(context == 'step' and [text(a) for a in call.args] == ['packet']
                    and any(k.arg == 'protected' and text(k.value) == 'True' for k in call.keywords),
                    'protected observation binding changed')
            return self.simple('observe', following, {'observed': 'TRUE'})
        if name == 'self.selector.action':
            require(context == 'step' and [text(a) for a in call.args] == ['proposal', 'center', 'self._held_input', 'epoch']
                    and not call.keywords, 'selector action/center/epoch binding changed')
            return self.simple('select', following, {'selected': 'TRUE'})
        if name == 'self.selector.facts':
            require(context == 'commit' and [text(a) for a in call.args] == ['center', 'actual', 'self._held_input', 'epoch'],
                    'guard facts do not concern the current center/input/epoch')
            return self.simple('facts', following, {'facts_ok': 'choice'})
        if name == 'transition':
            require(context == 'commit' and [text(a) for a in call.args] ==
                    ['self.gate.state', "'execute'", 'evidence', 'self.gate.horizon'],
                    'execute authorization binding changed')
            return self.simple('authorize', following, {'authorized_value': 'choice'})
        if name == 'evidence.update':
            require(context == 'commit' and {k.arg: text(k.value) for k in call.keywords} ==
                    {'binding_ok': 'True', 'action_finite': 'True', 'dispatch_epoch': 'epoch',
                     'delivered_action': 'action_token(action)'}, 'dispatch evidence uses a different command or epoch')
        # Safety-bearing operations cannot be hidden in a data expression.
        require(not any(isinstance(n, ast.Call) and text(n.func) in
                        ('self._plant.advance', 'self.io.commit', 'self._commit', 'self._observe',
                         'self.gate.observe', 'self.gate.certify') for n in ast.walk(statement)),
                'uncompiled safety-bearing source operation')
        return self.simple('data', following)

    def condition(self, expression, context):
        condition = text(expression)
        if condition == 'protected':
            return 'TRUE', {}, 'protected_branch'
        if context == 'step' and condition == 'not self.initialized':
            return 'FALSE', {}, 'trusted_initialization'
        if context == 'commit' and condition == 'not all(facts)':
            return '!facts_ok', {'facts_checked': 'TRUE'}, 'check_facts'
        if context == 'commit' and condition == 'not authorized':
            return '!authorized_value', {'authorized_checked': 'TRUE'}, 'check_authorization'
        if context == 'io' and condition == 'owner is not self._owner':
            return 'choice', {'owner_checked': 'TRUE'}, 'check_owner'
        if context == 'io' and condition == 'action_token(executed) != action_token(expected)':
            return 'choice', {'actuator_checked': 'TRUE'}, 'check_physical_input_identity'
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not) and isinstance(expression.operand, ast.Call):
            call = expression.operand
            name = text(call.func)
            if name == 'self.gate.observe':
                require(context == 'step' and {k.arg: text(k.value) for k in call.keywords} ==
                        {'binding': 'self.binding', 'packet_epoch': 'epoch', 'alarm': 'self.alarm'},
                        'accepted observation/epoch binding changed')
                return '!choice', {'accepted': 'TRUE'}, 'gate_observe'
            if name == 'self.gate.certify':
                require(context == 'commit' and {k.arg: text(k.value) for k in call.keywords} ==
                        {'binding': 'self.binding', 'estimate_epoch': 'epoch', 'action': 'action', 'shield_ok': 'True',
                         'endpoint_ok': 'facts[0]', 'actuator_ok': 'facts[1]', 'enclosure_ok': 'facts[2]'},
                        'checked shield/command/epoch binding changed')
                return '!choice', {'gate_checked': 'TRUE'}, 'gate_certify'
        require(not any(isinstance(n, ast.Call) and text(n.func) in
                        ('self.gate.observe', 'self.gate.certify', 'self._plant.advance', 'self.io.commit', 'self._commit')
                        for n in ast.walk(expression)), 'unsupported safety-bearing source condition')
        return 'choice', {}, 'data_branch'

    def model(self):
        rows = ['MODULE main', f'VAR pc : 0..{len(self.nodes)-1};',
                'VAR choice : boolean;', 'VAR raises : boolean;',
                'VAR facts_ok : boolean;', 'VAR authorized_value : boolean;']
        rows += [f'VAR {name} : boolean;' for name in FLAGS]
        rows += ['DEFINE advancing := '+(' | '.join(f'pc = {i}' for i, n in enumerate(self.nodes) if n['event'] == 'physical_advance') or 'FALSE')+';',
                 'ASSIGN', f'  init(pc) := {self.entry};']
        cases = [f'pc = {i} & ({guard}) : {dest};' for i, node in enumerate(self.nodes)
                 for guard, dest, _ in node['edges']]
        rows.append('  next(pc) := case '+' '.join(cases)+' TRUE : pc; esac;')
        for flag in (*FLAGS, 'facts_ok', 'authorized_value'):
            rows.append(f'  init({flag}) := FALSE;')
            updates = [f'pc = {i} & ({guard}) : {values[flag]};' for i, node in enumerate(self.nodes)
                       for guard, _, values in node['edges'] if flag in values]
            rows.append(f'  next({flag}) := case '+' '.join(updates)+f' TRUE : {flag}; esac;')
        for flag in FLAGS:
            rows.append(f'INVARSPEC NAME {flag}_before_physical_advance := advancing -> {flag};')
        rows.append(f'INVARSPEC NAME termination_has_no_advance := pc = {self.error} -> !advancing;')
        return '\n'.join(rows)+'\n'

    def binding(self):
        return dict(source_sha256=hashlib.sha256(self.source.encode()).hexdigest(),
                    methods=['ProtectedExecution.step', 'ProtectedExecution._commit', 'SourceModelIO.commit'],
                    nodes=len(self.nodes), physical_advance_sites=sum(n['event'] == 'physical_advance' for n in self.nodes),
                    scope='Control order and selected argument bindings in one initialized protected attempt; numeric helper semantics remain external.',
                    abstraction='Uninterpreted numeric conditions and helper failures are nondeterministic; protected=True and successful trusted initialization are fixed.',
                    atomic_helper_assumptions=['uninterpreted helpers do not advance the plant or mutate caller locals',
                                               'raised helper exceptions propagate to the source terminal handler'],
                    proves_numeric_error_envelope=False, proves_numeric_hold_enclosure=False)


class NativeControlSlice(ControlSlice):
    """The native decision's control slice: NativeExecution.step (clarity/native_step/__init__.py)
    through core.h's step_begin and step_finish, whose statements (native_application.entry_points,
    from the pinned text) become the events of their order, then SourceModelIO.commit as in the
    Python slice. Each native call is followed by 'if rc: raise native.fail(rc)', so every nonzero
    return of a check leads to the terminal handler; the handler calls step_halt, which halts the
    gate (native_application.check_core). A helper or check may fail nondeterministically."""
    def __init__(self, source, native, core, *, mutation=None):
        from .native_application import entry_points
        self.source, self.native, self.core = source, native, core
        runtime = {(c.name, f.name): f for c in ast.parse(source).body if isinstance(c, ast.ClassDef)
                   for f in c.body if isinstance(f, ast.FunctionDef)}
        mine = {(c.name, f.name): f for c in ast.parse(native).body if isinstance(c, ast.ClassDef)
                for f in c.body if isinstance(f, ast.FunctionDef)}
        self.methods = {('SourceModelIO', 'commit'): runtime['SourceModelIO', 'commit'], ('NativeExecution', 'step'): mine['NativeExecution', 'step']}
        step, io = self.methods['NativeExecution', 'step'], self.methods['SourceModelIO', 'commit']
        for function in (step, io):
            require(sum(isinstance(n, ast.Return) for n in ast.walk(function)) == 1, 'native control slice requires single-exit methods')
        calls = [text(n.func) for n in ast.walk(step) if isinstance(n, ast.Call)]
        require(all(calls.count(name) == count for name, count in {'native.begin': 1, 'native.finish': 1, 'io.commit': 1, 'native.halt': 1}.items())
                and not any(name.startswith(('self.gate.', 'self._observe', 'self._commit', 'self.selector.', 'self._plant')) for name in calls),
                'unsupported native safety-call multiplicity')
        calls = [text(n.func) for n in ast.walk(io) if isinstance(n, ast.Call)]
        require(calls.count('self.preview') == 1 and calls.count('self._plant.advance') == 1, 'unsupported source safety-call multiplicity')
        stores = [n.id for n in ast.walk(step) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        require(all(stores.count(name) == 1 for name in ('action', 'actual', 'delivered', 'io', 'b', 'native', 'q')), 'checked native value is reassigned')
        stores = [n.id for n in ast.walk(io) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        require(all(stores.count(name) == count for name, count in {'expected': 0, 'action': 0, 'owner': 0, 'executed': 1}.items()),
                'checked local value is reassigned in the source')
        if mutation == 'omit_authorization_guard':
            core = core.replace('REQUIRE(gate_authorize(s),E_AUTHORIZE);', 'gate_authorize(s);', 1)
        require(mutation in (None, 'omit_authorization_guard'), 'unknown runtime-order mutation')
        self.cpp = dict(zip(('native.begin', 'native.finish'), entry_points(core)))
        self.nodes = []
        self.error = self.node('terminated')
        self.done = self.node('completed')
        self.nodes[self.error]['edges'] = [('TRUE', self.error, {})]
        self.nodes[self.done]['edges'] = [('TRUE', self.done, {})]
        try_ = step.body[-1]
        require(isinstance(try_, ast.Try) and all(isinstance(s, ast.Assign) and not any(isinstance(n, ast.Call) and text(n.func) not in
                ('self._bound',) for n in ast.walk(s)) for s in step.body[:-1]), 'native attempt requires its exception boundary')
        handler = try_.handlers
        require(len(handler) == 1 and text(handler[0].type) == 'Exception' and [text(s) for s in handler[0].body] == ['native.halt(b.ptr)', 'raise'],
                'native exception path does not halt execution')
        require(not try_.finalbody and not try_.orelse, 'unsupported try/finally in native control slice')
        self.entry = self.body(step.body[:-1]+try_.body, self.done, 'step')

    def body(self, statements, following, context):
        units, i = [], 0
        while i < len(statements):
            s = statements[i]
            call = s.value if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) else None
            if context == 'step' and call is not None and text(call.func) in self.cpp:
                require([text(t) for t in s.targets] == ['rc'] and text(call.args[0]) == 'b.ptr', 'native call binding changed')
                require(text(call.func) == 'native.begin' and len(call.args) == 1 or
                        text(call.func) == 'native.finish' and [text(a) for a in call.args] == ['b.ptr', 'proposal'], 'native call arguments changed')
                guard = statements[i+1] if i+1 < len(statements) else None
                require(isinstance(guard, ast.If) and text(guard.test) == 'rc' and not guard.orelse and len(guard.body) == 1
                        and isinstance(guard.body[0], ast.Raise) and text(guard.body[0].exc) == 'native.fail(rc)',
                        'native result is not checked right after the call')
                units.append(('native', text(call.func))); i += 2
            else:
                units.append(('python', s)); i += 1
        for kind, unit in reversed(units):
            following = self.native_chain(self.cpp[unit], following) if kind == 'native' else self.statement(unit, following, context)
        return following

    def native_chain(self, statements, following):
        err = self.error; nxt = following
        for event, statement in reversed(statements):
            if event == 'success':
                nxt = following
            elif event in ('data',):
                nxt = self.simple('data', nxt)
            elif event in ('data_exit', 'data_check'):
                nxt = self.node(event, [('raises', err, {}), ('!raises & choice', err, {}), ('!raises & !choice', nxt, {})])
            elif event == 'observe':
                nxt = self.simple('observe', nxt)
            elif event == 'observe_result':
                nxt = self.node('observe_result', [('raises', err, {}), ('!raises & choice', err, {}), ('!raises & !choice', nxt, {'observed': 'TRUE'})])
            elif event == 'gate_observe':
                nxt = self.node('gate_observe', [('raises', err, {}), ('!raises & !choice', err, {}), ('!raises & choice', nxt, {'accepted': 'TRUE'})])
            elif event == 'center':
                nxt = self.simple('center', nxt)
            elif event == 'select':
                nxt = self.simple('select', nxt, {'selected': 'TRUE'})
            elif event == 'preview':
                nxt = self.simple('preview', nxt)
            elif event == 'facts':
                nxt = self.simple('facts', nxt, {'facts_ok': 'choice'})
            elif event == 'check_facts':
                nxt = self.node('check_facts', [('raises', err, {}), ('!raises & (!facts_ok)', err, {}),
                                                ('!raises & !(!facts_ok)', nxt, {'facts_checked': 'TRUE'})])
            elif event == 'gate_certify':
                nxt = self.node('gate_certify', [('raises', err, {}), ('!raises & !choice', err, {}), ('!raises & choice', nxt, {'gate_checked': 'TRUE'})])
            elif event == 'authorize':
                nxt = self.node('authorize', [('raises', err, {}), ('!raises & !choice', err, {}),
                                              ('!raises & choice', nxt, {'authorized_value': 'TRUE', 'authorized_checked': 'TRUE'})])
            elif event == 'authorize_unchecked':
                nxt = self.node('authorize', [('raises', err, {}), ('!raises', nxt, {'authorized_value': 'choice'})])
            else:
                require(False, 'unsupported native event '+event)
        return nxt

    def statement(self, statement, following, context):
        value = getattr(statement, 'value', None)
        name = text(value.func) if isinstance(value, ast.Call) else ''
        if context == 'step' and name == 'io.commit':
            require([text(t) for t in statement.targets] == ['delivered'] and [text(a) for a in value.args] == ['self._owner', 'action', 'actual'],
                    'checked physical-input binding changed')
            return self.body(self.methods['SourceModelIO', 'commit'].body, following, 'io')
        if context == 'step':
            require(not any(isinstance(n, ast.Call) and text(n.func) in ('native.begin', 'native.finish', 'io.commit', 'native.halt',
                    'self.io.commit', 'self._plant.advance') for n in ast.walk(statement)), 'uncompiled native safety-bearing operation')
            if isinstance(statement, ast.Assign):
                targets = [text(t) for t in statement.targets]
                if targets == ['action']:
                    require(text(statement.value) == 'd[native.o_action]', 'native command is not the certified one')
                if targets == ['actual']:
                    require(text(statement.value) == 'd[native.o_actual]', 'native executed input is not the certified one')
                if targets == ['io']:
                    require(text(statement.value) == 'self.io', 'native source I/O binding changed')
        return super().statement(statement, following, context)

    def binding(self):
        return dict(source_sha256=hashlib.sha256((self.source+self.native+self.core).encode()).hexdigest(),
                    runtime_sha256=hashlib.sha256(self.source.encode()).hexdigest(), native_sha256=hashlib.sha256(self.native.encode()).hexdigest(),
                    core_sha256=hashlib.sha256(self.core.encode()).hexdigest(),
                    methods=['NativeExecution.step', 'core.h step_begin', 'core.h step_finish', 'core.h step_halt', 'SourceModelIO.commit'],
                    nodes=len(self.nodes), physical_advance_sites=sum(n['event'] == 'physical_advance' for n in self.nodes),
                    scope='Control order of one initialized native attempt: the Python step, the order of the checks in core.h, the source commit.',
                    abstraction='Uninterpreted numeric conditions and native helper results are nondeterministic; successful trusted initialization is fixed.',
                    atomic_helper_assumptions=['uninterpreted helpers do not advance the plant or mutate caller locals',
                                               'raised helper exceptions and nonzero native results reach the terminal handler'],
                    proves_numeric_error_envelope=False, proves_numeric_hold_enclosure=False)
