"""Numerical guard, timing, and induction rules used in step preservation."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


def number(value):
    value = Q(value)
    return f'({value.numerator}.0 / {value.denominator}.0)'


def guarded_update_model(*, broken=False):
    predicate = 'TRUE' if broken else 'prediction_error >= -prediction_bound & prediction_error <= prediction_bound'
    return f'''MODULE main
FROZENVAR exact_prediction : real;
FROZENVAR produced_prediction : real;
FROZENVAR exact_correction : real;
FROZENVAR produced_posterior : real;
FROZENVAR prediction_bound : real;
FROZENVAR correction_bound : real;
VAR phase : {{prediction_check, correction_check, accepted, halted}};
DEFINE prediction_error := produced_prediction - exact_prediction;
DEFINE correction_error := produced_posterior - produced_prediction - exact_correction;
INIT prediction_bound >= 0.0 & correction_bound >= 0.0
ASSIGN
  init(phase) := prediction_check;
  next(phase) := case
    phase = prediction_check & ({predicate}) : correction_check;
    phase = prediction_check : halted;
    phase = correction_check & correction_error >= -correction_bound & correction_error <= correction_bound : accepted;
    phase = correction_check : halted;
    TRUE : phase;
  esac;
INVARSPEC NAME accepted_prediction_error_guarded := phase = accepted -> (prediction_error >= -prediction_bound & prediction_error <= prediction_bound);
INVARSPEC NAME accepted_correction_error_guarded := phase = accepted -> (correction_error >= -correction_bound & correction_error <= correction_bound);
INVARSPEC NAME actual_update_has_checked_errors := phase = accepted -> produced_posterior = exact_prediction + prediction_error + exact_correction + correction_error;
'''


def interval_prediction_model(*, broken=False):
    upper = 'TRUE' if broken else 'point - upper >= -budget & point - upper <= budget'
    return f'''MODULE main
VAR lower : real;
VAR upper : real;
VAR reference : real;
VAR point : real;
VAR budget : real;
INVAR lower <= reference & reference <= upper & budget >= 0.0
DEFINE returned := point - lower >= -budget & point - lower <= budget & {upper};
INVARSPEC NAME validated_reference_covers_point_error := returned -> (point - reference >= -budget & point - reference <= budget);
'''


def conversion_model(center_bound, allocated, *, broken=False):
    unit, tiny = Q(1, 2**53), Q(1, 2**1075)
    allocated = Q(0) if broken else Q(allocated)
    return f'''MODULE main
VAR unrounded : real;
VAR center : real;
DEFINE magnitude := case unrounded >= 0.0 : unrounded; TRUE : -unrounded; esac;
DEFINE rounding_budget := {number(unit)} * magnitude + {number(tiny)};
INVAR center >= -{number(center_bound)} & center <= {number(center_bound)}
INVAR center - unrounded >= -rounding_budget & center - unrounded <= rounding_budget
INVARSPEC NAME admitted_conversion_within_allocated_margin := center - unrounded >= -{number(allocated)} & center - unrounded <= {number(allocated)};
'''


def comparison_model(rho, *, broken=False):
    rho = Q(rho)
    additive = 'forcing + forcing' if broken else 'forcing'
    return f'''MODULE main
FROZENVAR forcing : real;
FROZENVAR cap : real;
VAR accumulated : real;
VAR candidate : real;
INIT forcing >= 0.0 & cap >= 0.0 & {number(1-rho)} * cap = forcing
INVAR candidate >= 0.0 & candidate <= {additive} + {number(rho)} * accumulated
ASSIGN
  init(accumulated) := 0.0;
  next(accumulated) := candidate;
INVARSPEC NAME comparison_forcing_uniformly_bounded := accumulated >= 0.0 & accumulated <= cap;
'''


def protected_timing_model(horizon, delay, *, broken=False):
    input_shift = 1 if broken else 0
    return f'''MODULE main
FROZENVAR initial_epoch : integer;
VAR phase : {{ready, observed, centered, advancing, halted, expired}};
VAR source_epoch : integer;
VAR packet_epoch : integer;
VAR filter_epoch : integer;
VAR prediction_input_epoch : integer;
VAR decision_epoch : integer;
VAR protected_step : integer;
VAR alarm : boolean;
VAR refusal : boolean;
INIT initial_epoch >= {delay+1}
DEFINE observe := phase = ready & !alarm & protected_step < {horizon};
DEFINE advance := phase = advancing;
ASSIGN
  init(phase) := ready;
  init(source_epoch) := initial_epoch;
  init(packet_epoch) := initial_epoch - {delay};
  init(filter_epoch) := initial_epoch - {delay+1};
  init(prediction_input_epoch) := initial_epoch - {delay};
  init(decision_epoch) := -1;
  init(protected_step) := 0;
  next(source_epoch) := case advance : source_epoch + 1; TRUE : source_epoch; esac;
  next(packet_epoch) := case advance : source_epoch + 1 - {delay}; TRUE : packet_epoch; esac;
  next(filter_epoch) := case observe : packet_epoch; TRUE : filter_epoch; esac;
  next(prediction_input_epoch) := case advance : source_epoch + 1 - {delay} + {input_shift}; TRUE : prediction_input_epoch; esac;
  next(decision_epoch) := case phase = observed : filter_epoch + {delay}; TRUE : decision_epoch; esac;
  next(protected_step) := case advance : protected_step + 1; TRUE : protected_step; esac;
  next(phase) := case
    phase = ready & alarm : halted;
    observe : observed;
    phase = observed : centered;
    phase = centered & refusal : halted;
    phase = centered : advancing;
    advance & protected_step + 1 < {horizon} : ready;
    advance : expired;
    TRUE : phase;
  esac;
INVARSPEC NAME measured_epoch_uses_source_delay := packet_epoch = source_epoch - {delay};
INVARSPEC NAME protected_packets_are_contiguous := phase = ready -> packet_epoch = filter_epoch + 1;
INVARSPEC NAME prediction_uses_correct_applied_input_epoch := phase = ready -> prediction_input_epoch = packet_epoch;
INVARSPEC NAME shield_center_is_current_epoch := phase = centered | phase = advancing -> decision_epoch = source_epoch;
INVARSPEC NAME horizon_bounds_physical_holds := protected_step >= 0 & protected_step <= {horizon} & source_epoch = initial_epoch + protected_step;
INVARSPEC NAME terminated_execution_does_not_advance := phase = halted | phase = expired -> !advance;
'''


def squared_coordinate_model():
    return '''MODULE main
VAR value : real;
VAR radius : real;
INVAR radius >= 0.0 & value * value <= radius * radius
INVARSPEC NAME squared_coordinate_bound_implies_interval := value >= -radius & value <= radius;
'''


def bounded_product_model():
    return '''MODULE main
VAR x : real;
VAR y : real;
INVAR x >= -1.0 & x <= 1.0 & y >= -1.0 & y <= 1.0
INVARSPEC NAME upper_box_product_gap_nonnegative := 1.0 - x * y >= 0.0;
INVARSPEC NAME lower_box_product_gap_nonnegative := 1.0 + x * y >= 0.0;
'''


def motor_center_model(current_limit, c_float, z_float, bound, *, broken=False):
    u, tiny = Q(1, 2**53), Q(1, 2**1075)
    bound = Q(0) if broken else Q(bound)
    product_budget = u*abs(Q(c_float))*Q(current_limit)+tiny
    return f'''MODULE main
VAR speed : real;
VAR current : real;
VAR product : real;
VAR reported_momentum : real;
DEFINE speed_abs := case speed >= 0.0 : speed; TRUE : -speed; esac;
DEFINE product_abs := case product >= 0.0 : product; TRUE : -product; esac;
DEFINE addition_budget := {number(u)} * (speed_abs + product_abs) + {number(tiny)};
INVAR current >= -{number(current_limit)} & current <= {number(current_limit)}
INVAR reported_momentum >= -{number(z_float)} & reported_momentum <= {number(z_float)}
INVAR product - {number(c_float)} * current >= -{number(product_budget)} & product - {number(c_float)} * current <= {number(product_budget)}
INVAR reported_momentum - speed - product >= -addition_budget & reported_momentum - speed - product <= addition_budget
INVARSPEC NAME admitted_motor_center_is_bounded := speed >= -{number(bound)} & speed <= {number(bound)};
'''


def hull_center_model():
    return '''MODULE main
VAR lower : real;
VAR upper : real;
VAR center : real;
VAR magnitude_bound : real;
INVAR magnitude_bound >= 0.0
INVAR lower >= -magnitude_bound & upper <= magnitude_bound
INVAR lower <= center & center <= upper
INVARSPEC NAME accepted_vertex_hull_bounds_center := center >= -magnitude_bound & center <= magnitude_bound;
'''


def conic_loop_model(horizon, eta, peak, limit, *, broken=None):
    eta = Q(eta)
    observe_guard = '!alarm' if broken == 'arithmetic' else '!alarm & arithmetic_ok'
    flow = '' if broken == 'flow' else f'INVAR holding & source_energy <= 1.0 -> flow_error_energy <= {number(eta*eta)}\n'
    endpoint = 'endpoint_energy + 1.0' if broken == 'handoff' else 'endpoint_energy'
    return f'''MODULE main
VAR phase : {{ready, observed, hold, terminated, expired}};
VAR step_index : integer;
VAR history_feasible : boolean;
VAR source_energy : real;
VAR nominal_energy : real;
VAR flow_error_energy : real;
VAR endpoint_energy : real;
VAR metric_square : real;
VAR angle_at_any_hold_time : real;
VAR alarm : boolean;
VAR arithmetic_ok : boolean;
VAR refusal : boolean;
VAR actuator_ok : boolean;
DEFINE observing := phase = ready & ({observe_guard}) & step_index < {horizon};
DEFINE holding := phase = hold;
INIT source_energy >= 0.0 & source_energy <= 1.0
INVAR nominal_energy >= 0.0 & flow_error_energy >= 0.0 & endpoint_energy >= 0.0 & metric_square >= 0.0
-- Discharged support/robust-bank contract, applied only to a feasible history.
INVAR holding & history_feasible -> nominal_energy <= {number((1-eta)**2)}
-- Checked source-flow coefficient enclosure, whose domain is the PREVIOUS endpoint.
{flow}INVAR holding -> {number(eta*(1-eta))} * (1.0 - endpoint_energy) = {number(eta)} * ({number((1-eta)**2)} - nominal_energy) + {number(1-eta)} * ({number(eta*eta)} - flow_error_energy) + metric_square
-- Exact-source whole-hold Taylor enclosure, checked independently against the source.
INVAR holding & source_energy <= 1.0 -> angle_at_any_hold_time >= -{number(peak)} & angle_at_any_hold_time <= {number(peak)}
ASSIGN
  init(phase) := ready;
  init(step_index) := 0;
  init(history_feasible) := TRUE;
  next(history_feasible) := case observing : history_feasible & source_energy <= 1.0 & arithmetic_ok; TRUE : history_feasible; esac;
  next(source_energy) := case holding : {endpoint}; TRUE : source_energy; esac;
  next(step_index) := case holding : step_index + 1; TRUE : step_index; esac;
  next(phase) := case
    phase = ready & !observing : terminated;
    observing : observed;
    phase = observed & (refusal | !actuator_ok) : terminated;
    phase = observed : hold;
    holding & step_index + 1 < {horizon} : ready;
    holding : expired;
    TRUE : phase;
  esac;
INVARSPEC NAME source_domain_preserved := source_energy >= 0.0 & source_energy <= 1.0;
INVARSPEC NAME accepted_history_remains_feasible := phase != terminated -> history_feasible;
INVARSPEC NAME dispatched_hold_is_safe := holding -> (angle_at_any_hold_time >= -{number(limit)} & angle_at_any_hold_time <= {number(limit)});
INVARSPEC NAME actual_next_endpoint_in_source_domain := holding -> endpoint_energy <= 1.0;
INVARSPEC NAME complete_protected_horizon := step_index >= 0 & step_index <= {horizon};
INVARSPEC NAME stopped_has_no_hold := phase = terminated | phase = expired -> !holding;
'''


def interval_domain_loop_model(horizon, limits, *, broken=False):
    observe_guard = '!alarm' if broken else '!alarm & arithmetic_ok'
    names = range(len(limits))
    variables = '\n'.join(f'VAR {name}_{i} : real;' for i in names for name in ('state', 'nominal', 'defect', 'budget'))
    in_domain = ' & '.join(f'state_{i} >= -{number(cap)} & state_{i} <= {number(cap)}' for i, cap in enumerate(limits))
    premises = []
    for i, cap in enumerate(limits):
        premises += [f'INVAR budget_{i} >= 0.0',
            f'INVAR holding & history_feasible -> nominal_{i} + budget_{i} <= {number(cap)} & -nominal_{i} + budget_{i} <= {number(cap)}',
            f'INVAR holding & history_feasible -> defect_{i} >= -budget_{i} & defect_{i} <= budget_{i}']
    updates = '\n'.join(f'  next(state_{i}) := case holding : nominal_{i} + defect_{i}; TRUE : state_{i}; esac;' for i in names)
    return f'''MODULE main
VAR phase : {{ready, observed, hold, terminated, expired}};
VAR step_index : integer;
VAR history_feasible : boolean;
VAR alarm : boolean;
VAR arithmetic_ok : boolean;
VAR refusal : boolean;
{variables}
DEFINE source_domain := {in_domain};
DEFINE holding := phase = hold;
DEFINE observing := phase = ready & ({observe_guard}) & step_index < {horizon};
INIT source_domain
{chr(10).join(premises)}
ASSIGN
  init(phase) := ready;
  init(step_index) := 0;
  init(history_feasible) := TRUE;
  next(history_feasible) := case observing : history_feasible & source_domain & arithmetic_ok; TRUE : history_feasible; esac;
{updates}
  next(step_index) := case holding : step_index + 1; TRUE : step_index; esac;
  next(phase) := case
    phase = ready & !observing : terminated;
    observing : observed;
    phase = observed & refusal : terminated;
    phase = observed : hold;
    holding & step_index + 1 < {horizon} : ready;
    holding : expired;
    TRUE : phase;
  esac;
INVARSPEC NAME endpoint_domains_preserved := source_domain;
INVARSPEC NAME accepted_history_remains_feasible := phase != terminated -> history_feasible;
INVARSPEC NAME protected_hold_count_in_range := step_index >= 0 & step_index <= {horizon};
INVARSPEC NAME terminal_execution_has_no_hold := phase = terminated | phase = expired -> !holding;
'''


def free_coordinate_model(certificate):
    c = certificate
    increment = Q(c['period'])*Q(c['derivative_bound'])
    start = Q(c['initial'])
    return f'''MODULE main
VAR position : real;
VAR increment : real;
VAR elapsed_holds : integer;
DEFINE advancing := elapsed_holds < {c['total_holds']};
DEFINE prefix_bound := {number(abs(start))} + {number(increment)} * elapsed_holds;
INVAR increment >= -{number(increment)} & increment <= {number(increment)}
ASSIGN
  init(position) := {number(start)};
  init(elapsed_holds) := 0;
  next(position) := case advancing : position + increment; TRUE : position; esac;
  next(elapsed_holds) := case advancing : elapsed_holds + 1; TRUE : elapsed_holds; esac;
INVARSPEC NAME source_free_coordinate_inductive := elapsed_holds >= 0 & elapsed_holds <= {c['total_holds']} & position >= -prefix_bound & position <= prefix_bound & position >= -{number(c['allocated'])} & position <= {number(c['allocated'])};
'''


def table_loop_model(horizon, limit, *, broken=None):
    """Table shield domain induction: an admitted box whose true
    state is in the region keeps the safety quantity within the limit during
    the hold (Taylor rows) and ends inside the region (recovery rows). limit:
    a symmetric bound, or (buck) a list of (lower, upper) per safety quantity."""
    observe_guard = '!alarm' if broken == 'arithmetic' else '!alarm & arithmetic_ok'
    recovery = '' if broken == 'recovery' else 'INVAR holding & history_feasible & source_energy <= 1.0 -> endpoint_energy <= 1.0\n'
    pairs = limit if isinstance(limit, (list, tuple)) else [(-Q(limit), Q(limit))]
    names = ['quantity_at_any_hold_time'] if len(pairs) == 1 else [f'quantity_{i}_at_any_hold_time' for i in range(len(pairs))]
    bounds = ' & '.join(f'{v} >= {number(Q(lo))} & {v} <= {number(Q(hi))}' for v, (lo, hi) in zip(names, pairs))
    quantities = ''.join(f'VAR {v} : real;\n' for v in names)
    taylor = '' if broken == 'taylor' else f'INVAR holding & history_feasible & source_energy <= 1.0 -> {bounds}\n'
    return f'''MODULE main
VAR phase : {{ready, observed, hold, terminated, expired}};
VAR step_index : integer;
VAR history_feasible : boolean;
VAR source_energy : real;
VAR endpoint_energy : real;
{quantities}VAR alarm : boolean;
VAR arithmetic_ok : boolean;
VAR refusal : boolean;
VAR actuator_ok : boolean;
DEFINE observing := phase = ready & ({observe_guard}) & step_index < {horizon};
DEFINE holding := phase = hold;
INIT source_energy >= 0.0 & source_energy <= 1.0
INVAR endpoint_energy >= 0.0
-- Checked table rows (table_shield.check_table), applied to a feasible history.
{recovery}{taylor}ASSIGN
  init(phase) := ready;
  init(step_index) := 0;
  init(history_feasible) := TRUE;
  next(history_feasible) := case observing : history_feasible & source_energy <= 1.0 & arithmetic_ok; TRUE : history_feasible; esac;
  next(source_energy) := case holding : endpoint_energy; TRUE : source_energy; esac;
  next(step_index) := case holding : step_index + 1; TRUE : step_index; esac;
  next(phase) := case
    phase = ready & !observing : terminated;
    observing : observed;
    phase = observed & (refusal | !actuator_ok) : terminated;
    phase = observed : hold;
    holding & step_index + 1 < {horizon} : ready;
    holding : expired;
    TRUE : phase;
  esac;
INVARSPEC NAME source_domain_preserved := source_energy >= 0.0 & source_energy <= 1.0;
INVARSPEC NAME accepted_history_remains_feasible := phase != terminated -> history_feasible;
INVARSPEC NAME dispatched_hold_is_safe := holding -> ({bounds});
INVARSPEC NAME actual_next_endpoint_in_source_domain := holding -> endpoint_energy <= 1.0;
INVARSPEC NAME complete_protected_horizon := step_index >= 0 & step_index <= {horizon};
INVARSPEC NAME stopped_has_no_hold := phase = terminated | phase = expired -> !holding;
'''
