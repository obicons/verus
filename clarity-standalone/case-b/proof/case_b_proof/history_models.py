"""Rules for the linear history application: prefix support and window coverage."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .preservation_models import number
from .algebra import require


def signed_affine_support_model():
    return '''MODULE main
VAR coefficient : real;
VAR argument : real;
VAR radius : real;
VAR value : real;
VAR upper : real;
VAR term_count : integer;
DEFINE magnitude := case coefficient >= 0.0 : coefficient; TRUE : -coefficient; esac;
INVAR radius >= 0.0 & argument >= -radius & argument <= radius
ASSIGN
  init(value) := 0.0;
  init(upper) := 0.0;
  init(term_count) := 0;
  next(value) := value + coefficient * argument;
  next(upper) := upper + magnitude * radius;
  next(term_count) := term_count + 1;
INVARSPEC NAME every_affine_prefix_has_signed_support := value >= -upper & value <= upper;
INVARSPEC NAME affine_support_is_nonnegative := upper >= 0.0;
'''


def window_coverage_model(horizon, window, *, broken=False):
    width = min(horizon, window)
    start = 'step_index' if broken else 'step_index - window_length'
    return f'''MODULE main
FROZENVAR actual_truthful_case : {{0,1}};
VAR step_index : integer;
VAR halted : boolean;
VAR reject : boolean;
DEFINE window_length := case step_index <= {width} : step_index; TRUE : {width}; esac;
DEFINE window_start := {start};
DEFINE prefix_start := window_start = 0;
DEFINE support_start_available := prefix_start | window_start > 0;
ASSIGN
  init(step_index) := 1;
  init(halted) := FALSE;
  next(halted) := halted | reject | step_index = {horizon};
  next(step_index) := case !halted & !reject & step_index < {horizon} : step_index+1; TRUE : step_index; esac;
INVARSPEC NAME every_actual_step_has_a_complete_window := step_index >= 1 & step_index <= {horizon} & window_start >= 0 & window_start + window_length = step_index & window_length >= 1 & window_length <= {width};
INVARSPEC NAME window_start_uses_initial_or_uniform_enclosure := support_start_available;
INVARSPEC NAME one_truthful_case_for_entire_history := actual_truthful_case = 0 | actual_truthful_case = 1;
'''
