"""Apply recorded error systems to actual filter histories from the converged start.

The inequalities use the preceding certified source hold, not the hold being
selected. Source/interval and binary64 primitive semantics remain trusted.
"""
import ast
import copy
import hashlib
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction

from .algebra import Poly, require, matrix, mm, mv, dot, positive_ldl
from .runtime_equations import EquationBinding, canonical


def eye(n):
    return [[Q(i == j) for j in range(n)] for i in range(n)]


def absolute_map(a, x):
    return [dot(list(map(abs, row)), x) for row in a]


def within(required, available, message):
    require(len(required) == len(available) and all(0 <= a <= b for a, b in zip(required, available)), message)


def bind_history(root):
    b = EquationBinding(root)
    runtime = 'clarity/verification/kf_checked_runtime.py'
    observe = b.method(runtime, 'ProtectedExecution', '_observe')
    b.assign(observe, 'k', 'self.k')
    b.assign(observe, 'inv', 'self.inv')
    entry = b.method(runtime, 'ProtectedExecution', 'initialize')
    require(len(entry.body) == 1 and isinstance(entry.body[0], ast.Return)
            and ast.unparse(entry.body[0].value) == 'self._initialize()', 'runtime start bypasses the converged start')
    # The converged start (Assumption A): the estimate whose prediction is the known start,
    # its time-0 error checked against the bundle's bound, the filter at the epoch -1.
    fn = b.method(runtime, 'ProtectedExecution', '_initialize')
    b.guard(fn, "self.initialized or self.io.commits or self.gate.state['phase']!='uninitialized'")
    for target, expression in (
        ('z0', "[v+Q(o) for v,o in zip(exact_mv(exact_matrix(kf['coordinates']),list(map(fq,self.io.initial_state))),spec['coordinate_offset'])]"),
        ('u0', 'fq(self.io.previous_input)'),
        ('prior', "[v-b*u0-Q(c) for v,b,c in zip(z0,self.b,kf['offset'])]"),
        ('before', 'exact_mv(inverse(self.a),prior)'),
        ('self.estimate', 'np.array(list(map(float,before)),float)'),
        ('predicted', "[sum(r*fq(x) for r,x in zip(row,self.estimate))+b*u0+Q(c) for row,b,c in zip(self.a,self.b,kf['offset'])]"),
        ('error', '[abs(p-t) for p,t in zip(predicted,z0)]'),
        ('self._packet_epoch', '-1'),
        ('held', 'float(u0)')):
        b.assign(fn, target, expression)
    start = b.guard(fn, "any(e>Q(b) for e,b in zip(error,self.profile['start_error_kf']))")
    loops = [n for n in fn.body if isinstance(n, ast.For)]
    require(len(loops) == 1 and ast.unparse(loops[0].iter) == "range(kf['delay_steps'])", 'startup holds differ from the sensor delay')
    proxy = copy.deepcopy(fn)
    proxy.body = loops[0].body
    b.assign(proxy, 'actual', 'self.io.preview(held)')
    b.guard(proxy, 'action_token(actual)!=action_token(held)')
    b.assign(proxy, 'delivered', 'self.io.commit(self._owner,held,actual)')
    b.guard(proxy, 'action_token(delivered)!=action_token(actual)')
    require(not any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'self._commit' for n in ast.walk(fn)),
            'the start dispatches a controller decision')
    initialized = b.assign(fn, 'self.initialized', 'True')
    gate = b.guard(fn, 'not self.gate.initialize(binding=self.binding,initialization_ok=True)')
    require(start < loops[0].lineno < gate < initialized, 'protected execution is exposed before its checked start')
    require(not any(isinstance(n, ast.Assign) and any(ast.unparse(t) == 'self.cusum' for t in n.targets)
                    for n in ast.walk(fn)), 'the start changes the retained CUSUM')
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records,
                retained_cusum=True, converged_start=True)


def linear_history(profile):
    block = profile['construction']
    kf = block['kf']
    a, k = matrix(profile['A']), matrix(profile['K'])
    n = len(a)
    m = len(kf['C'])
    require(matrix(kf['C']) == eye(n)[:m] and not any(map(Q, kf['offset']))
            and not any(map(Q, kf['observation_offset'])) and not any(v for row in matrix(kf['D']) for v in row),
            'actual observation does not match the support recurrence')
    require(a == matrix(kf['A']) and k == matrix(kf['K']), 'actual update coefficients do not match the witness')
    require(matrix(kf['inverse_coordinates']) == [[Q(profile['scale'][i]) * Q(i == j) for j in range(n)] for i in range(n)],
            'actual physical decision conversion differs from witness scaling')
    for name, field in (('w', 'flow_defect'), ('correction', 'correction_arithmetic'), ('measurement', 'measurement_error')):
        expected = list(map(Q, block['bounds'][field]))
        if name == 'w':
            expected = [x+y for x, y in zip(expected, map(Q, block['bounds']['prediction_arithmetic']))]
        require(list(map(Q, profile[name])) == expected, 'history error budget mismatch: '+name)
    x = [Poly.variable('x'+str(i)) for i in range(n)]
    estimate = [Poly.variable('estimate'+str(i)) for i in range(n)]
    source, rounding, correction_rounding = [[Poly.variable(prefix+str(i)) for i in range(n)] for prefix in ('source', 'round', 'corr')]
    u, eta = Poly.variable('input'), Poly.variable('encoding')
    true_next = [v+Q(b)*u+d for v, b, d in zip(mv(a, x), profile['B'], source)]
    prediction = [v+Q(b)*u+d for v, b, d in zip(mv(a, estimate), profile['B'], rounding)]
    count = 0
    for h in range(m):
        readings = [true_next[j]+eta if j == h else Poly.variable('attacked_reading'+str(j)) for j in range(m)]
        residual = [y-p for y, p in zip(readings, prediction)]
        posterior = [v+c+d for v, c, d in zip(prediction, mv(k, residual), correction_rounding)]
        error = [v-e for v, e in zip(x, estimate)]
        recurrence = [v-c+s-r-d for v, c, s, r, d in zip(mv(a, error), mv(k, residual), source, rounding, correction_rounding)]
        require(all((v-p).equals(e) for v, p, e in zip(true_next, posterior, recurrence)), 'actual posterior error identity failed')
        require(residual[h].equals(dot(a[h], error)+source[h]-rounding[h]+eta), 'actual truthful residual identity failed')
        count += n+1
    for case in block['runtime']['attack_cases']:
        h = profile['raw_sensor_cases'][case['source_field']]
        require(Q(case['influence'][h]) == 0, 'raw truthful case is changed by the attacked field')
    return dict(verified=True, polynomial_identities=count, truthful_cases=list(range(m)),
                decision_delay=kf['delay_steps'], physical_scaling=profile['scale'],
                target_bound_assumed=False,
                preceding_hold_premise='The previous certified source hold supplies flow and truthful-encoding bounds.')


def _inverse(a):
    n = len(a)
    rows = [list(row)+[Q(i == j) for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = next(r for r in range(c, n) if rows[r][c] != 0)
        rows[c], rows[p] = rows[p], rows[c]
        rows[c] = [v/rows[c][c] for v in rows[c]]
        for r in range(n):
            if r != c and rows[r][c] != 0:
                f = rows[r][c]
                rows[r] = [x-f*y for x, y in zip(rows[r], rows[c])]
    result = [row[n:] for row in rows]
    require(mm(a, result) == eye(n), 'KF transition inverse check failed')
    return result


def linear_start(profile, source):
    """The converged start the bundle is proven from (Assumption A), recomputed here: the design
    file's initial error bound in every state, in KF coordinates |T| eps, and the epoch -1 bound
    |A^-1| (eps + w) with the bundle's per-step defect w. e(0) = A e(-1) + d, so
    e(-1) = A^-1 (e(0) - d) and |e(-1)| <= |A^-1| (|e(0)| + |d|) entrywise."""
    from clarity.design import load
    block = profile['construction']
    spec, kf, bounds = (block[key] for key in ('model', 'kf', 'bounds'))
    path = source/'sysml-models'/'uniform'/profile['device']/'model.sysml'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == profile['model_sha256'], 'start source mismatch')
    bound = Q(str(load(profile['device'])['case_b']['initial_error_bound']))
    eps = [bound]*len(spec['state_fields'])
    require(list(map(Q, profile['start_error'])) == eps == list(map(Q, bounds['start_error'])), 'bundle start error differs from the design file')
    t = matrix(kf['coordinates'])
    eps_kf = absolute_map(t, eps)
    require(list(map(Q, profile['start_error_kf'])) == eps_kf == list(map(Q, bounds['start_error_kf'])), 'start error in KF coordinates differs')
    w = [x+y for x, y in zip(map(Q, bounds['flow_defect']), map(Q, bounds['prediction_arithmetic']))]
    require(list(map(Q, profile['w'])) == w, 'start defect differs from the bundle budget')
    a = matrix(kf['A'])
    ai = _inverse(a)
    initial = absolute_map(ai, [e+d for e, d in zip(eps_kf, w)])
    require(list(map(Q, profile['initial'])) == initial == list(map(Q, bounds['initial_error'])), 'bundle initial error is not the converged start bound')
    within(initial, list(map(Q, bounds['initialization_domain'])), 'arithmetic domain does not cover the converged start')
    # The identity behind the bound, for symbolic e(0) and d.
    e0, d = [[Poly.variable(prefix+str(i)) for i in range(len(a))] for prefix in ('time0_error', 'defect')]
    back = mv(ai, [x-y for x, y in zip(e0, d)])
    require(all(v.equals(x-y) for v, x, y in zip(mv(a, back), e0, d)), 'epoch -1 error identity failed')
    return dict(verified=True, start_error=list(map(str, eps)), start_error_kf=list(map(str, eps_kf)),
                epoch_minus_one_error=profile['initial'], initialization_domain=bounds['initialization_domain'],
                initial_cusum='0', premise='Assumption A: the converged KF knows the start to within the initial error bound '
                '(discharged for every SysML start by the Case B episode certificate).')
