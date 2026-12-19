"""nuXmv obligations for the numerical certificate proof rules.

These models prove rule semantics, not the Python implementation or ODEs.
Exact certificate instantiation and validated-flow checks remain explicit.
"""


def source_cusum_model(*, broken=False):
    """Use the same actual detector recurrence as the existing proof suite.

    Positive weighting is handled by the nonnegative detector-slack rule;
    exact coefficient collection checks the temporal telescoping identity.
    """
    from clarity.verification.kf_models import detector_model
    return detector_model(broken=broken)


def nonnegative_certificate_model(*, broken=False):
    """Sound finite accumulation of the actual certificate term types.

    A separate exact identity checker connects the accumulated polynomial to
    the target gap, using source recurrence and truthful equalities as zeros.
    No target-error bound is an invariant premise here.
    """
    upper = 'coefficient * (x - bound)' if broken else 'coefficient * (bound - x)'
    return f'''MODULE main
VAR kind : {{square, box_upper, box_lower, bounded_square, bounded_product, statistic_upper, statistic_lower, detector, equality}};
VAR coefficient : real;
VAR x : real;
VAR y : real;
VAR bound : real;
VAR tau : real;
VAR g : real;
VAR score : real;
VAR drift : real;
VAR total : real;
VAR term_index : integer;
DEFINE after := case g + score - drift > 0.0 : g + score - drift; TRUE : 0.0; esac;
DEFINE term := case
  kind = square : coefficient * x * x;
  kind = box_upper : {upper};
  kind = box_lower : coefficient * (bound + x);
  kind = bounded_square : coefficient * (1.0 - x * x);
  kind = bounded_product : coefficient * (1.0 - x * y);
  kind = statistic_upper : coefficient * (tau - g);
  kind = statistic_lower : coefficient * g;
  kind = detector : coefficient * (drift + after - g - score);
  TRUE : coefficient * x;
esac;
INVAR kind != equality -> coefficient >= 0.0
INVAR (kind = box_upper | kind = box_lower) -> (bound >= 0.0 & x >= -bound & x <= bound)
INVAR kind = bounded_square -> (x >= -1.0 & x <= 1.0)
INVAR kind = bounded_product -> (x >= -1.0 & x <= 1.0 & y >= -1.0 & y <= 1.0)
INVAR (kind = statistic_upper | kind = statistic_lower | kind = detector) -> (tau > 0.0 & g >= 0.0 & g <= tau)
INVAR kind = detector -> (score >= 0.0 & drift > 0.0 & after <= tau)
INVAR kind = equality -> x = 0.0
ASSIGN
  init(total) := 0.0;
  init(term_index) := 0;
  next(total) := total + term;
  next(term_index) := term_index + 1;
INVARSPEC NAME every_certificate_term_nonnegative := term >= 0.0;
INVARSPEC NAME every_finite_certificate_sum_nonnegative := total >= 0.0;
INVARSPEC NAME finite_certificate_length := term_index >= 0;
'''


def target_from_certificate_model(*, broken=False):
    """An independently checked polynomial identity yields its target bound."""
    sign = '+' if broken else '-'
    return f'''MODULE main
VAR target : real;
VAR upper_bound : real;
VAR nonnegative_sum : real;
VAR equality_sum : real;
INVAR nonnegative_sum >= 0.0 & equality_sum = 0.0
INVAR target = upper_bound {sign} nonnegative_sum + equality_sum
INVARSPEC NAME checked_certificate_bounds_target := target <= upper_bound;
'''
