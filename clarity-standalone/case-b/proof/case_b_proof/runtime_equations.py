"""Bind guarded runtime operations to their mathematical update equations.

This is a restricted source-to-contract compiler. It recognizes the actual
guarded exact/rational expressions and their data flow; unsupported changes
are rejected. Python primitives and validated interval arithmetic remain in
the declared numerical trusted boundary.
"""
import ast
import copy
import hashlib
from .algebra import require


def canonical(source):
    return ast.dump(ast.parse(source, mode='eval').body, include_attributes=False)


class EquationBinding:
    def __init__(self, root):
        self.root = root
        self.records = []
        self.paths = {}

    def method(self, relative, cls, name):
        path = self.root/relative
        source = path.read_text()
        self.paths[relative] = hashlib.sha256(source.encode()).hexdigest()
        tree = ast.parse(source)
        owner = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls)
        fn = next(f for f in owner.body if isinstance(f, ast.FunctionDef) and f.name == name)
        return fn

    def function(self, relative, name):
        source = (self.root/relative).read_text()
        self.paths[relative] = hashlib.sha256(source.encode()).hexdigest()
        return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)

    def assign(self, function, target, expression, *, occurrence=0):
        target = ast.unparse(ast.parse(target, mode='eval').body)
        nodes = [n for n in function.body if isinstance(n, ast.Assign)
                 and any(ast.unparse(t) == target for t in n.targets)]
        require(len(nodes) > occurrence, 'missing source equation: '+target)
        node = nodes[occurrence]
        require(ast.dump(node.value, include_attributes=False) == canonical(expression),
                'source equation changed: '+target)
        self.records.append(dict(kind='equation', function=function.name, target=target, line=node.lineno,
                                 expression=ast.unparse(node.value)))
        return node.lineno

    def guard(self, function, expression):
        matches = [n for n in function.body if isinstance(n, ast.If)
                   and ast.dump(n.test, include_attributes=False) == canonical(expression)]
        require(len(matches) == 1 and matches[0].body and isinstance(matches[0].body[-1], ast.Raise),
                'missing or non-rejecting runtime guard: '+expression)
        require(not matches[0].orelse, 'unsupported runtime guard else branch')
        self.records.append(dict(kind='guard', function=function.name, line=matches[0].lineno,
                                 reject_when=ast.unparse(matches[0].test)))
        return matches[0].lineno

    def immutable_locals(self, function, counts):
        stores = [n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        require(all(stores.count(key) == value for key, value in counts.items()),
                'guarded runtime value is reassigned: '+function.name)

    def check(self):
        runtime = 'clarity/verification/kf_checked_runtime.py'
        original = self.method(runtime, 'ProtectedExecution', '_observe')
        defaults = {a.arg: ast.unparse(v) for a, v in zip(original.args.kwonlyargs, original.args.kw_defaults)}
        require(defaults == {'protected': 'True'}, 'protected observer defaults changed')
        step = self.method(runtime, 'ProtectedExecution', 'step')
        calls = [n for n in ast.walk(step) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'self._observe']
        require(len(calls) == 1 and {k.arg: ast.unparse(k.value) for k in calls[0].keywords} == {'protected': 'True'},
                'protected runtime overrides the certified gain or covariance')
        commits = [n for n in ast.walk(step) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'self._commit']
        require(len(commits) == 1 and {k.arg: ast.unparse(k.value) for k in commits[0].keywords} == {'packet': 'packet'},
                'protected runtime overrides the certified uncertainty radius')
        prediction = self.method(runtime, 'ProtectedExecution', '_point_prediction')
        observe = self.method(runtime, 'ProtectedExecution', '_observe')
        require(sum(isinstance(n, ast.Return) for n in ast.walk(observe)) == 1,
                'protected observation has an uncompiled early return')
        for attribute in ('self.estimate', 'self.cusum', 'self._packet_epoch'):
            require(sum(isinstance(n, ast.Assign) and any(ast.unparse(t) == attribute for t in n.targets)
                        for n in ast.walk(observe)) == 1, 'protected observer state has an extra write: '+attribute)
        self.assign(prediction, 'estimate', 'self.estimate if estimate is None else estimate')
        self.assign(prediction, 'exact', "[sum(v*fq(x) for v,x in zip(row,estimate))+b*fq(executed)+offset for row,b,offset in zip(self.a,self.b,self._kf_offset)]")
        self.assign(prediction, 'point', "np.array(point_map(self.a,estimate,[[v] for v in self.b],[executed],self.profile['construction']['kf']['offset']))")
        self.assign(prediction, 'error', '[abs(fq(x)-v) for x,v in zip(point,exact)]')
        self.assign(prediction, 'allowed', 'self._prediction_allowed')
        self.assign(observe, 'k', 'self.k')
        self.assign(observe, 'inv', 'self.inv')
        self.assign(observe, 'readings', 'self.io.program.selected(packet.values)')
        self.assign(observe, 'expected', "[a+b+c for a,b,c in zip(exact_mv(self._kf_c,list(map(fq,prediction))),exact_mv(self._kf_d,[fq(packet.input_value if packet.input_value is not None else self._observer_input)]),self._kf_observation_offset)]")
        self.assign(observe, 'residual', '[v-fq(p) for v,p in zip(readings,expected)]')
        self.assign(observe, 'energy', "joint['energy']")
        self.assign(observe, 'joint', 'self.joint_measurements.joint_innovation(packet.values,self._joint_previous,prediction,[packet.input_value if packet.input_value is not None else self._observer_input],residual,self.s,inverse=inv)')
        self.assign(observe, 'allowed', 'self._correction_allowed')
        guard = self.guard(prediction, 'any(v>b for v,b in zip(error,allowed))')
        returns = [n for n in prediction.body if isinstance(n, ast.Return)]
        require(len(returns) == 1 and ast.unparse(returns[0].value) == 'np.array(point, float)'
                and returns[0].lineno > guard, 'prediction returns an unguarded value')
        require(sum(isinstance(n, ast.Return) for n in ast.walk(prediction)) == 1,
                'prediction has an uncompiled early return')
        self.immutable_locals(prediction, {'error': 1, 'allowed': 1, 'point': 1})
        epoch = self.guard(observe, 'packet.epoch!=self._packet_epoch+1')
        pred = self.assign(observe, 'prediction', 'self._point_prediction(self._observer_input)')
        cusum = self.assign(observe, 'updated', 'max(Q(0),self.cusum+energy-self._cusum_drift)')
        self.assign(observe, 'self.cusum', 'updated')
        alarm = self.guard(observe, 'updated>self._cusum_threshold')
        correction = self.assign(observe, 'correction', 'mv(k,residual)')
        exact = self.assign(observe, 'exact', '[fq(p)+c for p,c in zip(prediction,correction)]')
        self.assign(observe, 'point', 'np.array(list(map(float,exact)))')
        checked = self.guard(observe, 'any(abs(fq(v)-r)>b for v,r,b in zip(point,exact,allowed))')
        store = self.assign(observe, 'self.estimate', 'point')
        self.assign(observe, 'self._packet_epoch', 'packet.epoch')
        require(epoch < pred < cusum < alarm < correction <= exact < checked < store,
                'actual observation/correction does not follow its checked equations')
        self.immutable_locals(observe, {'prediction': 1, 'residual': 1, 'correction': 1, 'exact': 1, 'point': 1, 'updated': 1})
        joint = self.method('clarity/verification/linear_sensor.py', 'ExtractedSensorModel', 'joint_innovation')
        self.assign(joint, 'selected', 'convert(selected_residual)')
        self.assign(joint, 'reduced', 'mv(self._selectorq,residual)')
        self.guard(joint, 'reduced!=selected')
        branches = [n for n in joint.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'any((abs(v) > a for v, a in zip(mismatch, allowance)))']
        require(len(branches) == 1, 'joint support rejection changed')
        proxy = copy.deepcopy(joint)
        proxy.body = branches[0].body
        self.assign(proxy, 'energy', 'math.inf')
        proxy.body = branches[0].orelse
        self.assign(proxy, 'energy', 'sum(a*b for a,b in zip(reduced,mv(inv,reduced)))')
        require(len([n for n in ast.walk(joint) if isinstance(n, ast.Return)]) == 1
                and any(k.arg == 'energy' and ast.unparse(k.value) == 'energy'
                        for n in joint.body if isinstance(n, ast.Return) for k in n.value.keywords),
                'joint detector returns a different score')
        constructor = self.method(runtime, 'ProtectedExecution', '__init__')
        for target, expr in (('self.a', "matrix(self.profile['A'])"), ('self.b', "list(map(Q,self.profile['B']))"),
                             ('self.k', "matrix(self.profile['K'])"), ('self.s', "matrix(self.profile['S'])"),
                             ('self.inv', 'positive_inverse(self.s)'),
                             # the filter's constants, converted once (the per-step equations read them)
                             ('self._kf_offset', "[Q(v) for v in self.profile['construction']['kf']['offset']]"),
                             ('self._kf_c', "exact_matrix(self.profile['construction']['kf']['C'])"),
                             ('self._kf_d', "exact_matrix(self.profile['construction']['kf']['D'])"),
                             ('self._kf_observation_offset', "list(map(Q,self.profile['construction']['kf']['observation_offset']))"),
                             ('self._prediction_allowed', "list(map(Q,self.profile['construction']['bounds']['prediction_arithmetic']))"),
                             ('self._correction_allowed', "list(map(Q,self.profile['construction']['bounds']['correction_arithmetic']))"),
                             ('self._cusum_drift', "fq(self.profile['config']['cusum_drift'])"),
                             ('self._cusum_threshold', "fq(self.profile['config']['cusum_threshold'])"),
                             ('self._inverse_coordinates', "exact_matrix(self.profile['construction']['kf']['inverse_coordinates'])"),
                             ('self._coordinate_offset', "[Q(v) for v in self.profile['construction']['model']['coordinate_offset']]")):
            self.assign(constructor, target, expr)
        commit = self.method(runtime, 'ProtectedExecution', '_commit')
        self.assign(commit, 'self._observer_input', 'self.io.input_at(self.io.packet.epoch)')
        self.assign(commit, 'self._held_input', 'delivered')
        motor = self.method('clarity/dc_motor/shield.py', 'MotorShield', 'in_region')
        self.assign(motor, 'w, i', 'map(float,state)')
        returns = [n for n in motor.body if isinstance(n, ast.Return)]
        require(len(returns) == 1 and ast.dump(returns[0].value, include_attributes=False) ==
                canonical('math.isfinite(w+i) and abs(i)<=self.model.I and abs(w+self.c*i)<=self.z'),
                'motor admitted-center membership equation changed')
        interval = self.method('clarity/dc_motor/shield.py', 'MotorShield', 'interval')
        self.guard(interval, 'not self.in_region(state)')
        io = self.method(runtime, 'SourceModelIO', 'commit')
        self.assign(io, 'self._inputs[self.commits+1]', 'expected')
        self.assign(io, 'self._packet', 'packet')
        increments = [n for n in io.body if isinstance(n, ast.AugAssign) and ast.unparse(n.target) == 'self.commits']
        require(len(increments) == 1 and isinstance(increments[0].op, ast.Add) and ast.unparse(increments[0].value) == '1',
                'source physical epoch increment changed')
        tries = [n for n in io.body if isinstance(n, ast.Try)]
        choices = [n for n in tries[0].body if isinstance(n, ast.If) and "self.program.record['transition_sampling']" in ast.unparse(n.test)]
        require(len(choices) == 1, 'source delayed sample selection changed')
        proxy = copy.deepcopy(io)
        proxy.body = choices[0].orelse
        self.assign(proxy, 'following', 'self._reading(self.commits+1)')
        self.assign(proxy, 'packet', 'self._samples[max(0,self.commits+1-self.delay)]')
        # The converged start (bound in full by history_application.bind_history): the filter
        # starts at the algebraic epoch -1 and the start dispatches no controller decision.
        initialization = self.method(runtime, 'ProtectedExecution', '_initialize')
        self.assign(initialization, 'self._packet_epoch', '-1')
        require(not any(isinstance(n, ast.While) for n in ast.walk(initialization)), 'the start runs an update loop')
        require(not any(isinstance(n, ast.Call) and ast.unparse(n.func) in ('self._commit', 'self._observe') for n in ast.walk(initialization)),
                'the start observes or dispatches before protection')
        center = self.method(runtime, 'ProtectedExecution', '_center')
        returns = [n for n in ast.walk(center) if isinstance(n, ast.Return)]
        require(len(returns) == 1 and ast.dump(returns[0].value, include_attributes=False) == canonical('decision_center(self)'),
                'runtime shield center differs from the KF decision value')
        live = 'clarity/verification/linear_live.py'
        decision = self.function(live, 'decision_state')
        self.assign(decision, 'value', 'list(owner.estimate)')
        loops = [n for n in decision.body if isinstance(n, ast.For)]
        require(len(loops) == 1 and ast.unparse(loops[0].iter) == 'range(owner._packet_epoch + 1, owner.io.commits + 1)',
                'decision prediction does not cover the actual source delay')
        proxy = copy.deepcopy(decision)
        proxy.body = loops[0].body
        self.assign(proxy, 'value', 'list(owner._point_prediction(owner.io.input_at(epoch),estimate=value))')
        require(isinstance(decision.body[-1], ast.Return) and ast.unparse(decision.body[-1].value) == 'value',
                'decision state returns a different value')
        center = self.function(live, 'decision_center')
        for target, expression in (
            ('state', 'decision_state(owner)'), ('inverse', 'owner._inverse_coordinates'),
            ('exact', "mv(inverse,[Q(float(value))-offset for value,offset in zip(state,owner._coordinate_offset)])"),
            ('physical', 'list(map(float,exact))'), ('indices', "block['bounds']['shield_region']['indices']")):
            self.assign(center, target, expression)
        self.guard(center, 'any(abs(Q(value)-target)>owner._arith for value,target in zip(physical,exact))')
        self.immutable_locals(center, {'state': 1, 'inverse': 1, 'exact': 1, 'physical': 1, 'indices': 1})
        require(isinstance(center.body[-1], ast.Return) and ast.dump(center.body[-1].value, include_attributes=False)
                == canonical('tuple(physical[i] for i in indices)'), 'decision center projection changed')
        return dict(verified=True, source_sha256=self.paths, checked_relations=self.records,
                    contract='Successful protected observation satisfies the recorded prediction, residual, correction and CUSUM equations and guarded arithmetic bounds.',
                    trusted_numeric_operations=['Fraction conversion and operations', 'NumPy conversion to binary64',
                                                'validated RK4/Arb reference enclosure', 'exact source sensor selector'],
                    assumes_desired_error_envelope=False)
