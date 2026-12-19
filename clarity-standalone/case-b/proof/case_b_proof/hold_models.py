"""Primitive rules for whole-hold and startup backend applications."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .preservation_models import number


def bernstein_weights_model():
    return '''MODULE main
VAR t : real;
INVAR t >= 0.0 & t <= 1.0
-- Exact polynomial identities instantiate the square/positive-product rules.
INVARSPEC NAME all_time_bernstein_factors_nonnegative := t >= 0.0 & 1.0 - t >= 0.0;
'''


def positive_factor_model(*, broken=False):
    return f'''MODULE main
VAR factor : real;
VAR gap : real;
INVAR factor {'>=' if broken else '>'} 0.0 & factor * gap >= 0.0
INVARSPEC NAME positive_factor_preserves_gap_sign := gap >= 0.0;
'''


def displacement_model(recipe, certificate, *, broken=False):
    a, h = [[abs(Q(v)) for v in row] for row in recipe['A']], Q(recipe['h'])
    p = [[Q(v) for v in row] for row in certificate['displacement_resolvent']]
    lines = ['MODULE main']
    for i in (0,1):
        lines += [f'VAR displacement_{i} : real;', f'VAR field_{i} : real;',
                  f'INVAR displacement_{i} >= 0.0 & field_{i} >= 0.0']
    for i in (0,1):
        right = ' + '.join(f'{number(h*v)} * displacement_{j}' for j,v in enumerate(a[i]))
        lines.append(f'INVAR displacement_{i} <= {number(h)} * field_{i} + {right}')
        cap = '0.0' if broken else ' + '.join(f'{number(h*v)} * field_{j}' for j,v in enumerate(p[i]))
        lines.append(f'INVARSPEC NAME source_displacement_{i}_covered := displacement_{i} <= {cap};')
    return '\n'.join(lines)+'\n'


def interval_subset_model(*, broken=False):
    direction = '-' if broken else '+'
    return f'''MODULE main
VAR source_lower : real;
VAR source_upper : real;
VAR lower_allowance : real;
VAR upper_allowance : real;
VAR accepted : real;
INVAR lower_allowance >= 0.0 & upper_allowance >= 0.0
INVAR accepted >= source_lower {direction} lower_allowance & accepted <= source_upper - upper_allowance
INVARSPEC NAME bridge_restriction_preserves_native_interval := accepted >= source_lower & accepted <= source_upper;
'''


def vertex_convexity_model():
    return '''MODULE main
VAR weight : real;
VAR first : real;
VAR second : real;
VAR lower : real;
VAR upper : real;
INVAR weight >= 0.0 & weight <= 1.0
INVAR first >= lower & first <= upper & second >= lower & second <= upper
-- Exact signed-gap identities instantiate the positive-product/sum rules.
INVARSPEC NAME convex_hold_gap_factors_nonnegative := weight >= 0.0 & 1.0 - weight >= 0.0 & first - lower >= 0.0 & second - lower >= 0.0 & upper - first >= 0.0 & upper - second >= 0.0;
'''
