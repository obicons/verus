"""Bind numerical endpoint guards to the exact graph they enclose."""
import ast
import copy
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import require, matrix
from .runtime_equations import EquationBinding, canonical
from .backend_bindings import return_value


def bind_numerical(root):
    b = EquationBinding(root)
    path = 'clarity/verification/kf_endpoint.py'
    constructor = b.method(path, 'Binary64', '__init__')
    b.assign(constructor, 'self.lo', 'float(lo)')
    b.assign(constructor, 'self.hi', 'self.lo if hi is None else float(hi)')
    b.guard(constructor, 'not all(map(math.isfinite,(self.lo,self.hi))) or self.lo>self.hi')
    operations = {
        '__add__': 'Binary64(self.lo+other.lo,self.hi+other.hi)',
        '__neg__': 'Binary64(-self.hi,-self.lo)',
        '__sub__': 'self+-self.cast(other)',
        '__rsub__': 'self.cast(other)+-self',
        '__mul__': 'Binary64(min(values),max(values))',
        '__truediv__': 'Binary64(min(values),max(values))',
        '__rtruediv__': 'self.cast(other)/self',
        'box': 'cls(outward(lo,True),outward(hi,False))',
        'point': 'self.lo',
    }
    for name, expression in operations.items():
        fn = b.method(path, 'Binary64', name)
        return_value(fn, expression)
        b.records.append(dict(kind='endpoint_primitive', operation=name, expression=expression))
        if name in ('__mul__', '__truediv__'):
            b.assign(fn, 'values', '[a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]' if name == '__mul__' else
                     '[a/b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]')
        if name == '__truediv__':
            b.guard(fn, 'other.lo<=0<=other.hi')
        if name == 'point':
            b.guard(fn, 'self.lo!=self.hi')
    outward = b.function(path, 'outward')
    expected = ast.parse('''def outward(value, lower):
    exact = fq(value)
    point = float(exact)
    if not math.isfinite(point):
        raise ValueError('endpoint input overflow')
    if lower and fq(point) > exact:
        point = math.nextafter(point, -math.inf)
    if not lower and fq(point) < exact:
        point = math.nextafter(point, math.inf)
    return point
''').body[0]
    require(ast.dump(outward, include_attributes=False) == ast.dump(expected, include_attributes=False),
            'numerical endpoint box has changed its outward conversion')
    # Table shield: pendulum/motor admit a box only through table rows
    # evaluated on the outward-rounded box (bound in backend_bindings); the rows carry
    # their own rounding terms (table_shield.check_rounded_row). No conic budget.
    return dict(verified=True, source_sha256=b.paths, checked_relations=b.records,
                primitive_semantics=['monotone finite correctly rounded binary64 operations with gradual underflow',
                                     'exact Fraction comparisons'])


def conic_numerical(profile, guards):
    from clarity.pendulum.recoverability import W, ETA
    from clarity.pendulum.residual_detector import PendulumPhysics
    from clarity.taylor_lookup.adapters import FirstOrderPendulum
    from clarity.verification.linear_binding import ShieldBinding
    from clarity.verification.kf_endpoint import dot_rounding, UNIT, TINY
    from clarity.verification.linear_bounds import sqrt_upper
    model = PendulumPhysics.from_sysml()
    binding = ShieldBinding(model.source_path, FirstOrderPendulum(model.source_path))
    require(binding.source_hash == profile['model_sha256'], 'numerical conic source mismatch')
    kf = profile['construction']['kf']
    indices = profile['construction']['bounds']['shield_region']['indices']
    source = binding.shield.recovery
    bounds = list(map(Q, source.bounds))
    flow, control = matrix(source.M), list(map(Q, source.N))
    phi, gamma = matrix(kf['physical_phi']), matrix(kf['physical_gamma'])
    offsets = list(map(Q, kf['physical_offset']))
    errors = []
    for r, i in enumerate(indices):
        row = [Q(float(phi[i][j])) for j in indices]
        b, offset = Q(float(gamma[i][0])), Q(float(offsets[i]))
        mismatch = sum(abs(v-w)*bound for v, w, bound in zip(row, flow[r], bounds))
        mismatch += abs(b-control[r])*binding.input_bound+abs(offset)
        rounding = dot_rounding(row+[b, offset], bounds+[binding.input_bound, Q(1)])
        encoding = sum(abs(v)*(UNIT*bound+TINY) for v, bound in zip(row, bounds))
        errors.append(mismatch+rounding+encoding)
    budget = sum(sqrt_upper(W[i][i])*e for i, e in enumerate(errors))
    require(budget < ETA, 'conic numerical map exceeds the retained endpoint budget')
    for guard in guards:
        require(budget <= Q(guard['numeric_endpoint_budget']) < ETA, 'saved conic guard omits the actual numerical map error')
    return dict(verified=True, actual_error_coordinates=list(map(str, errors)), actual_norm_budget=str(budget),
                allocated_norm_budget=str(ETA), saved_guards=len(guards), margin_increased=False,
                initial_state_premise='The current conic bank places the actual physical state in the retained source region.',
                numerical_endpoint_identity='The source point_map rounds each ordered multiply/add, including the source-state encoding before evaluation.')
