"""Bind source hold-check predicates to the domain-preservation contracts."""
import ast
import copy
import hashlib
from .algebra import require
from .runtime_equations import EquationBinding, canonical


def return_value(function, expression, *, last=True):
    nodes = [n for n in function.body if isinstance(n, ast.Return)]
    require(nodes and (not last or function.body[-1] is nodes[-1]), 'source helper return flow changed')
    require(ast.dump(nodes[-1].value, include_attributes=False) == canonical(expression),
            'source helper return predicate changed: '+function.name)


def false_guard(binding, function, expression):
    nodes = [n for n in function.body if isinstance(n, ast.If)
             and ast.dump(n.test, include_attributes=False) == canonical(expression)]
    require(len(nodes) == 1 and len(nodes[0].body) == 1 and isinstance(nodes[0].body[0], ast.Return)
            and isinstance(nodes[0].body[0].value, ast.Constant) and nodes[0].body[0].value.value is False,
            'source enclosure failure is not rejected: '+expression)
    binding.records.append(dict(kind='reject_false', function=function.name, line=nodes[0].lineno, reject_when=expression))


def check_backend_bindings(root):
    binding = EquationBinding(root)
    runtime = 'clarity/verification/kf_checked_runtime.py'
    binding.paths[runtime] = hashlib.sha256((root/runtime).read_bytes()).hexdigest()
    # Table shield on the KF box: clarity/verification/taylor_box.py.
    tb = 'clarity/verification/taylor_box.py'
    init = binding.method(tb, 'TaylorBoxSelector', '__init__')
    binding.assign(init, 'self.table', "shield.prediction if self.binding.kind in ('recovery', 'table') else shield.taylor.prepared")
    binding.assign(init, 'self.V', 'float(self.binding.input_bound)')
    box = binding.method(tb, 'TaylorBoxSelector', '_box')
    binding.assign(box, 'r', 'self.radius if radius is None else tuple(map(float, radius))')
    loops = [n for n in box.body if isinstance(n, ast.For)]
    require(len(loops) == 1 and ast.unparse(loops[0].iter) == 'zip(center, r)' and len(loops[0].body) == 1
            and isinstance(loops[0].body[0], ast.AugAssign) and ast.dump(loops[0].body[0].value, include_attributes=False) ==
            canonical('[downward(Q.from_float(float(c))-Q.from_float(float(rr))), upward(Q.from_float(float(c))+Q.from_float(float(rr)))]'),
            'shield box is not the outward-rounded centre +- radius')
    return_value(box, 'box')
    interval = binding.method(tb, 'TaylorBoxSelector', 'interval')
    tries = [n for n in interval.body if isinstance(n, ast.Try)]
    require(len(tries) == 1, 'table box lookup flow changed')
    proxy = copy.deepcopy(interval); proxy.body = tries[0].body
    binding.assign(proxy, 'lo, hi', 'self.table.interval(tuple(float(v) for v in center), state_box=self._box(center, radius))')
    require(all(isinstance(h.body[-1], ast.Raise) for h in tries[0].handlers), 'a refused table lookup can be accepted')
    binding.assign(interval, 'lo, hi', '(max(lo, -self.V), min(hi, self.V))')
    binding.guard(interval, 'lo > hi')
    return_value(interval, '(lo, hi)')
    facts = binding.method(tb, 'TaylorBoxSelector', 'facts')
    binding.assign(facts, 'actuator', 'abs(Q.from_float(float(actual))) <= self.binding.input_bound')
    binding.assign(facts, 'ok', 'lo <= float(actual) <= hi')
    return_value(facts, '(bool(ok and actuator), bool(actuator), bool(ok))')
    endpoint = binding.method(tb, 'TaylorBoxSelector', 'numerical_endpoint_ok')
    return_value(endpoint, 'self.facts(center, actual, radius)[0]')
    factory = binding.function(tb, 'taylor_selector_factory')
    return_value(factory, 'CheckedSelector(bundle, model, linear_selector=TaylorBoxSelector)')
    return dict(verified=True, source_sha256=binding.paths, checked_relations=binding.records,
                numerical_boundary=['outward rational/binary64 interval arithmetic', 'Arb source-vector-field enclosure',
                                    'validated Picard/no-first-exit lemma', 'ordered affine endpoint rounding bounds'],
                scope='Source predicates and argument bindings for endpoint/domain preservation; whole Python/native-library verification is not claimed.')
