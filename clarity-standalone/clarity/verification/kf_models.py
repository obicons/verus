"""Real-arithmetic component contracts and shared dispatcher SMV generation."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .kf_protocol import INITIAL, INPUT_TYPES, STATE_TYPES, rules


def num(value):
    q=Q(value) if isinstance(value,(str,int,Q)) else Q(float(value))
    return f'({q.numerator}.0 / {q.denominator}.0)'


def affine(row,names):
    return '('+' + '.join(num(v)+' * '+name for v,name in zip(row,names))+')'


def detector_model(kind='forward',broken=False):
    if kind=='forward':
        update='g + score - 2.0 * drift' if broken else 'g + score - drift'
        return f'''MODULE main
VAR score : real;
VAR g : real;
FROZENVAR tau : real;
FROZENVAR drift : real;
DEFINE after := case {update} > 0.0 : {update}; TRUE : 0.0; esac;
INIT g >= 0.0
INIT tau > 0.0 & drift > 0.0
INVAR score >= 0.0
ASSIGN next(g) := after;
INVARSPEC NAME score_nonnegative := after >= 0.0;
INVARSPEC NAME accepted_step_budget := score <= drift + after - g;
INVARSPEC NAME accepted_energy_cap := (after <= tau) -> (score <= tau + drift);
'''
    return '''MODULE main
VAR score : real;
VAR g : real;
VAR z : real;
FROZENVAR tau : real;
FROZENVAR drift : real;
INIT tau > 0.0 & drift > 0.0
INIT g >= 0.0 & g <= z & z <= tau
INVAR score >= 0.0 & z >= 0.0 & z <= tau
ASSIGN next(g) := case g + score - drift > 0.0 : g + score - drift; TRUE : 0.0; esac;
TRANS score <= drift + next(z) - z
INVARSPEC NAME witness_dominates_actual := g <= z;
INVARSPEC NAME feasible_witness_implies_acceptance := g <= tau;
'''


def shield_model(broken=False):
    upper='TRUE' if broken else 'hi <= safe_hi'
    return f'''MODULE main
VAR initial_lo : real;
VAR initial_hi : real;
VAR actual_initial : real;
VAR lo : real;
VAR hi : real;
VAR trajectory_point : real;
VAR point_in_enclosure : boolean;
VAR numerical_endpoint_ok : boolean;
VAR actuator_ok : boolean;
FROZENVAR safe_lo : real;
FROZENVAR safe_hi : real;
DEFINE initial_covered := initial_lo <= actual_initial & actual_initial <= initial_hi;
DEFINE accepts := initial_lo <= initial_hi & lo <= hi & lo >= safe_lo & {upper} & numerical_endpoint_ok & actuator_ok;
INIT safe_lo < safe_hi
INVAR initial_covered & point_in_enclosure -> trajectory_point >= lo & trajectory_point <= hi
INVARSPEC NAME full_hold_point_safe := (accepts & initial_covered & point_in_enclosure) -> (trajectory_point >= safe_lo & trajectory_point <= safe_hi);
INVARSPEC NAME actuator_preserved := accepts -> actuator_ok;
INVARSPEC NAME numerical_endpoint_checked := accepts -> numerical_endpoint_ok;
'''


def protocol_model(variant='correct',composition=False):
    guards,updates=rules(variant)
    rows=['MODULE main','FROZENVAR horizon : integer;','INIT horizon > 0']
    rows += ['VAR event : {idle, initialize, observe, certify, execute};']
    for name,kind in STATE_TYPES.items():rows.append(f'VAR {name} : {kind};')
    for name,kind in INPUT_TYPES.items():
        if composition and name=='shield_ok':continue
        rows.append(f'VAR {name} : {kind};')
    ghosts=dict(detector_evidence=False,shield_evidence=False,initialization_evidence=False,
        endpoint_evidence=False,actuator_evidence=False,enclosure_evidence=False)
    for name in ghosts:rows.append(f'VAR {name} : boolean;')
    if composition:
        rows += ['FROZENVAR certified_bound : real;','FROZENVAR safe_lo : real;','FROZENVAR safe_hi : real;',
            'INIT certified_bound >= 0.0 & safe_lo < safe_hi',
            'VAR observed_error : real;','VAR actual_error : real;',
            'VAR radius : real;','VAR checked_radius : real;',
            'VAR tube_lo : real;','VAR tube_hi : real;',
            'VAR checked_tube_lo : real;','VAR checked_tube_hi : real;',
            'VAR hold_point : real;','VAR enclosure_verified : boolean;','VAR checked_enclosure : boolean;']
    rows.append('DEFINE')
    if composition:rows.append('  shield_ok := radius >= certified_bound & tube_lo <= tube_hi & tube_lo >= safe_lo & tube_hi <= safe_hi & enclosure_verified;')
    for event,guard in guards.items():rows.append(f'  do_{event} := event = {event} & {guard.smv()};')
    rows.append('  dispatch := do_execute;')
    rows.append('ASSIGN')
    for name,value in INITIAL.items():
        v=('TRUE' if value else 'FALSE') if isinstance(value,bool) else str(value)
        rows.append(f'  init({name}) := {v};')
        cases=[]
        for event,update in updates.items():
            if name in update:cases.append(f'do_{event} : {update[name].smv()};')
        if name=='phase':cases.append('event != idle & !(do_initialize | do_observe | do_certify | do_execute) : halted;')
        rows.append(f'  next({name}) := case '+ ' '.join(cases)+f' TRUE : {name}; esac;')
    for name,value in ghosts.items():rows.append(f'  init({name}) := FALSE;')
    rows += ['  next(initialization_evidence) := case do_initialize : bundle_ok & initialization_ok & binding_ok; TRUE : initialization_evidence; esac;',
             '  next(detector_evidence) := case do_observe : !alarm & binding_ok & packet_epoch = step + 1; do_initialize | do_execute : FALSE; TRUE : detector_evidence; esac;',
             '  next(shield_evidence) := case do_certify : shield_ok & action_finite & check_epoch = estimate_epoch & binding_ok; do_initialize | do_observe | do_execute : FALSE; TRUE : shield_evidence; esac;']
    for name,source in (('endpoint_evidence','endpoint_ok'),('actuator_evidence','actuator_ok'),('enclosure_evidence','enclosure_ok')):
        rows.append(f'  next({name}) := case do_certify : {source}; do_initialize | do_observe | do_execute : FALSE; TRUE : {name}; esac;')
    if composition:
        for name in ('actual_error','checked_radius','checked_tube_lo','checked_tube_hi'):
            rows.append(f'  init({name}) := 0.0;')
        rows.append('  init(checked_enclosure) := FALSE;')
        rows += ['  next(actual_error) := case do_observe : observed_error; TRUE : actual_error; esac;',
                 '  next(checked_radius) := case do_certify : radius; TRUE : checked_radius; esac;',
                 '  next(checked_tube_lo) := case do_certify : tube_lo; TRUE : checked_tube_lo; esac;',
                 '  next(checked_tube_hi) := case do_certify : tube_hi; TRUE : checked_tube_hi; esac;',
                 '  next(checked_enclosure) := case do_certify : enclosure_verified; TRUE : checked_enclosure; esac;']
        rows += ['-- Imported envelope theorem for the accepted current reading and checked bundle.',
            'TRANS (do_observe & !alarm & binding_ok & verified & step < horizon) -> (observed_error >= -certified_bound & observed_error <= certified_bound)',
            '-- Imported continuous enclosure theorem for a point at any time in the dispatched hold.',
            'INVAR (dispatch & checked_enclosure & delivered_action = checked_action & checked_epoch = estimate_epoch & actual_error >= -checked_radius & actual_error <= checked_radius) -> (hold_point >= checked_tube_lo & hold_point <= checked_tube_hi)']
    rows += ['INVARSPEC NAME initialized_before_dispatch := dispatch -> initialization_evidence;',
        'INVARSPEC NAME accepted_reading_before_dispatch := dispatch -> detector_evidence;',
        'INVARSPEC NAME checked_current_estimate := phase = checked -> checked_epoch = estimate_epoch;',
        'INVARSPEC NAME shield_evidence_before_dispatch := dispatch -> shield_evidence;',
        'INVARSPEC NAME same_action_dispatched := dispatch -> delivered_action = checked_action;',
        'INVARSPEC NAME validity_before_dispatch := dispatch -> (binding_ok & step < horizon);',
        'INVARSPEC NAME counter_in_range := step >= 0 & step <= horizon;',
        'INVARSPEC NAME stopped_prevents_dispatch := phase = halted | phase = expired -> !dispatch;']
    rows += ['INVARSPEC NAME endpoint_before_dispatch := dispatch -> endpoint_evidence;',
        'INVARSPEC NAME actuator_before_dispatch := dispatch -> actuator_evidence;',
        'INVARSPEC NAME enclosure_before_dispatch := dispatch -> enclosure_evidence;']
    if composition:
        rows += ['INVARSPEC NAME error_covered_on_dispatch := dispatch -> (actual_error >= -checked_radius & actual_error <= checked_radius);',
                 'INVARSPEC NAME dispatched_hold_safe := dispatch -> (hold_point >= safe_lo & hold_point <= safe_hi);']
    return '\n'.join(rows)+'\n'


def defect_error_model(a,b,k,delay_rows,broken=False):
    n=len(a);m=len(k[0]);rows=['MODULE main',f'FROZENVAR truthful : 0..{m-1};']
    names=[f'x_{i}' for i in range(n)];hats=[f'xh_{i}' for i in range(n)]
    for name in names+hats+['u']+[f'y_{j}' for j in range(m)]+[f'eta_{j}' for j in range(m)]+[f'{prefix}_{i}' for prefix in ('plant_defect','prediction_round','correction_round') for i in range(n)]:rows.append(f'VAR {name} : real;')
    rows+=['DEFINE']
    for i in range(n):
        rows += [f'  err_{i} := x_{i} - xh_{i};',
            f'  pred_{i} := {affine(a[i],hats)} + {num(b[i])} * u + prediction_round_{i};',
            f'  actual_{i} := {affine(a[i],names)} + {num(b[i])} * u + plant_defect_{i};',
            f'  shared_{i} := plant_defect_{i} - prediction_round_{i};']
    for h in range(m):rows.append(f'  r_{h} := y_{h} - pred_{h};')
    rs=[f'r_{j}' for j in range(m)]
    for i in range(n):
        rows += [f'  estimate_{i} := pred_{i} + {affine(k[i],rs)} + correction_round_{i};',
            f'  post_{i} := actual_{i} - estimate_{i};']
    for h in range(m):rows.append(f'INVAR truthful = {h} -> y_{h} = actual_{h} + eta_{h}')
    for i in range(n):
        rhs=affine(a[i],[f'err_{j}' for j in range(n)])+' - '+affine(k[i],rs)+('' if broken else f' + shared_{i}')+f' - correction_round_{i}'
        rows.append(f'INVARSPEC NAME corrected_error_{i} := post_{i} = {rhs};')
    for h in range(m):rows.append(f'INVARSPEC NAME corrected_truth_{h} := truthful = {h} -> r_{h} = {affine(a[h],[f"err_{j}" for j in range(n)])} + shared_{h} + eta_{h};')
    return '\n'.join(rows)+'\n'


def posterior_guard_model():
    return '''MODULE main
VAR residual : real;
VAR correction : real;
VAR measurement_error : real;
VAR rounding : real;
FROZENVAR bound : real;
FROZENVAR numerical_budget : real;
INIT bound > 0.0 & numerical_budget >= 0.0
INVAR residual - correction >= -bound & residual - correction <= bound
INVAR measurement_error >= -numerical_budget & measurement_error <= numerical_budget
INVAR rounding >= -numerical_budget & rounding <= numerical_budget
DEFINE actual_error := residual - correction - measurement_error - rounding;
INVARSPEC NAME posterior_guard_covers_error := actual_error >= -bound - 2.0*numerical_budget & actual_error <= bound + 2.0*numerical_budget;
'''


def endpoint_rounding_model(broken=False):
    product='' if broken else ' + product_bound'
    return f'''MODULE main
VAR exact_sum : real;
VAR computed_sum : real;
VAR magnitude : real;
VAR error_bound : real;
VAR term : real;
VAR term_magnitude : real;
VAR computed_product : real;
VAR computed_next : real;
DEFINE unit := {num(Q(1,2**53))};
DEFINE tiny := {num(Q(1,2**1075))};
DEFINE product_bound := unit * term_magnitude + tiny;
DEFINE sum_bound := unit * (magnitude + term_magnitude + error_bound + product_bound) + tiny;
INVAR term_magnitude >= 0.0 & term >= -term_magnitude & term <= term_magnitude
INVAR computed_product - term >= -product_bound & computed_product - term <= product_bound
INVAR computed_next - computed_sum - computed_product >= -sum_bound & computed_next - computed_sum - computed_product <= sum_bound
ASSIGN
  init(exact_sum) := 0.0;
  init(computed_sum) := 0.0;
  init(magnitude) := 0.0;
  init(error_bound) := 0.0;
  next(exact_sum) := exact_sum + term;
  next(computed_sum) := computed_next;
  next(magnitude) := magnitude + term_magnitude;
  next(error_bound) := error_bound{product} + sum_bound;
INVARSPEC NAME computed_error_covered := computed_sum - exact_sum >= -error_bound & computed_sum - exact_sum <= error_bound;
INVARSPEC NAME exact_magnitude_covered := exact_sum >= -magnitude & exact_sum <= magnitude;
INVARSPEC NAME numerical_error_nonnegative := error_bound >= 0.0;
'''


def envelope_model(records,radii,horizon,suffix=None,broken=False):
    """records: (truthful case, coordinate, prefix, exact physical bound)."""
    cases=sorted(set(h for h,_,_,_ in records));coords=sorted(set(i for _,i,_,_ in records))
    rows=['MODULE main',f'FROZENVAR truthful_case : {min(cases)}..{max(cases)};',
        f'FROZENVAR coordinate : {min(coords)}..{max(coords)};',
        f'FROZENVAR protected_step : 1..{horizon};','VAR estimate : real;','VAR actual_error : real;','DEFINE']
    if suffix:rows.append(f'  proof_step := case protected_step < {suffix} : protected_step; TRUE : {suffix}; esac;')
    else:rows.append('  proof_step := protected_step;')
    conditions=[];terms=[]
    for h,i,n,b in records:
        key=f'truthful_case = {h} & coordinate = {i} & proof_step = {n}'
        conditions.append('('+key+')');terms.append(key+' : '+num(b)+';')
    rows += ['  covered := '+' | '.join(conditions)+';', '  certified_local_bound := case '+' '.join(terms)+' TRUE : 0.0; esac;']
    terms=[]
    for h in cases:
        for i in coords:
            v=Q(0) if broken else Q(radii[h][i])
            terms.append(f'truthful_case = {h} & coordinate = {i} : {num(v)};')
    rows += ['  runtime_radius := case '+' '.join(terms)+' TRUE : 0.0; esac;',
             '  true_value := estimate + actual_error;',
             '-- Imported checked support certificate for this prefix and truthful case.',
             'INVAR actual_error >= -certified_local_bound & actual_error <= certified_local_bound',
             'INVARSPEC NAME every_case_coordinate_step_covered := covered;',
             'INVARSPEC NAME published_margin_covers_certificate := certified_local_bound <= runtime_radius;',
             'INVARSPEC NAME true_value_in_shield_box := true_value >= estimate - runtime_radius & true_value <= estimate + runtime_radius;']
    return '\n'.join(rows)+'\n'


def quantified_boxes_model(broken=False):
    fold='all_ok' if broken else 'all_ok & item_ok'
    return f'''MODULE main
FROZENVAR required : integer;
FROZENVAR actual_case : integer;
VAR cursor : integer;
VAR item_ok : boolean;
VAR all_ok : boolean;
VAR checked_actual : boolean;
VAR actual_ok : boolean;
DEFINE advancing := cursor < required;
DEFINE accepts := cursor = required & all_ok;
INIT required >= 1 & actual_case >= 0 & actual_case < required
ASSIGN
  init(cursor) := 0;
  init(all_ok) := TRUE;
  init(checked_actual) := FALSE;
  init(actual_ok) := FALSE;
  next(cursor) := case advancing : cursor + 1; TRUE : cursor; esac;
  next(all_ok) := case advancing : {fold}; TRUE : all_ok; esac;
  next(checked_actual) := checked_actual | (advancing & cursor = actual_case);
  next(actual_ok) := case advancing & cursor = actual_case : item_ok; TRUE : actual_ok; esac;
INVARSPEC NAME every_case_visited := cursor = required -> checked_actual;
INVARSPEC NAME unknown_truthful_case_checked := accepts -> actual_ok;
INVARSPEC NAME traversal_in_range := cursor >= 0 & cursor <= required;
'''


def quantified_intersection_model():
    return '''MODULE main
FROZENVAR required : integer;
FROZENVAR actual_case : integer;
FROZENVAR actual_lo : real;
FROZENVAR actual_hi : real;
VAR cursor : integer;
VAR item_lo : real;
VAR item_hi : real;
VAR lower : real;
VAR upper : real;
VAR proposal : real;
DEFINE advancing := cursor < required;
DEFINE accepts := cursor = required & lower <= upper;
DEFINE action := case proposal < lower : lower; proposal > upper : upper; TRUE : proposal; esac;
INIT required >= 1 & actual_case >= 0 & actual_case < required
INVAR cursor = actual_case -> (item_lo = actual_lo & item_hi = actual_hi)
ASSIGN
  init(cursor) := 0;
  init(lower) := 0.0;
  init(upper) := 0.0;
  next(cursor) := case advancing : cursor + 1; TRUE : cursor; esac;
  next(lower) := case advancing & cursor = 0 : item_lo; advancing & item_lo > lower : item_lo; TRUE : lower; esac;
  next(upper) := case advancing & cursor = 0 : item_hi; advancing & item_hi < upper : item_hi; TRUE : upper; esac;
INVARSPEC NAME processed_lower_bound := cursor > actual_case -> lower >= actual_lo;
INVARSPEC NAME processed_upper_bound := cursor > actual_case -> upper <= actual_hi;
INVARSPEC NAME action_in_every_interval := accepts -> (action >= actual_lo & action <= actual_hi);
'''


def sum_kernel_model():
    return '''MODULE main
VAR lhs : real;
VAR rhs : real;
VAR lhs_term : real;
VAR rhs_term : real;
INVAR lhs_term <= rhs_term
ASSIGN
  init(lhs) := 0.0;
  init(rhs) := 0.0;
  next(lhs) := lhs + lhs_term;
  next(rhs) := rhs + rhs_term;
INVARSPEC NAME finite_sum_preserves_inequalities := lhs <= rhs;
'''


def certificate_kernels():
    return {
        'square': '''MODULE main
VAR value : real;
INVARSPEC NAME square_nonnegative := value * value >= 0.0;
''',
        'positive-product': '''MODULE main
VAR weight : real;
VAR value : real;
INVAR weight >= 0.0 & value >= 0.0
INVARSPEC NAME positive_product_nonnegative := weight * value >= 0.0;
''',
        'box-support': '''MODULE main
VAR coefficient : real;
VAR error : real;
VAR radius : real;
DEFINE magnitude := case coefficient >= 0.0 : coefficient; TRUE : -coefficient; esac;
INVAR radius >= 0.0 & error >= -radius & error <= radius
INVARSPEC NAME box_support := coefficient * error <= magnitude * radius;
''',
        'positive-weight': '''MODULE main
VAR weight : real;
VAR lhs : real;
VAR rhs : real;
INVAR weight >= 0.0 & lhs <= rhs
INVARSPEC NAME positive_weight_preserves_inequality := weight * lhs <= weight * rhs;
''',
        'detector-support': '''MODULE main
VAR coefficient : real;
VAR statistic : real;
VAR tau : real;
DEFINE positive := case coefficient > 0.0 : coefficient; TRUE : 0.0; esac;
INVAR tau >= 0.0 & statistic >= 0.0 & statistic <= tau
INVARSPEC NAME detector_statistic_support := coefficient * statistic <= positive * tau;
'''}
