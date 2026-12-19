"""Discharge every initial premise of the episode model from SysML or the input.

The episode starts anywhere in the SysML start box. Each INIT line of the
generated nuXmv model is matched to a check here that holds for EVERY start in
the box. A line with no match is a hidden premise, and the composition is
rejected.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import itertools
from episode_source import require
from episode_hold import hold_box, endpoint_points, contains


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def core_value(profile, state):
    """The shield's recovery-region value at a physical state (W quadratic)."""
    from clarity.pendulum.recoverability import W
    indices = profile['construction']['bounds']['shield_region']['indices']
    z = [Q(state[i]) for i in indices]
    return sum(z[i]*W[i][j]*z[j] for i in range(len(z)) for j in range(len(z)))


def region_ok(fact, context, domains, profile, point):
    """Whether a physical state at the first decision is in the shield region
    that the model's INIT current_domain stands for."""
    if _method(fact['device']) == 'free-coordinate':
        (lo, hi), = context['region_limits']
        return Q(lo) <= core_value(profile, point) <= Q(hi)
    if _method(fact['device']) == 'offset':
        # Buck: the Taylor-checked recovery ellipsoid around its centre equilibrium (from the SysML).
        from clarity.prepared_devices.models import DeviceModel
        from clarity.prepared_devices.buck_taylor_recovery import BuckTaylorRecovery, value as bvalue
        rec = BuckTaylorRecovery(DeviceModel(fact['device']))
        (lo, hi), = context['region_limits']
        return Q(lo) <= bvalue(rec.z(tuple(Q(v) for v in point))) <= Q(hi)
    # Motor (table shield): the Taylor-checked recovery region.
    from clarity.dc_motor.taylor_recovery import value
    (lo, hi), = context['region_limits']
    return Q(lo) <= value(tuple(Q(v) for v in point)) <= Q(hi)



def entry(fact, context, case, profile, smv, owner_start, domains):
    """owner_start: facts from an actual EpisodeExecution right after initialize()."""
    from clarity.design import margins
    width = margins(fact['device'])['startup_minimum_width']   # the enclosure's least width: Rounding-margins.json
    # The SysML safety bounds of the bounded states (clarity.facts), each with its strictness.
    from clarity.facts import facts as _facts
    _f = _facts(fact['device'])
    bounded = [(_f['states'].index(k), Q(b['low']), b['low_strict'], Q(b['high']), b['high_strict']) for k, b in _f['bounds'].items()]
    def safe(during):
        return all((lo_ < during[i][0] if ls else lo_ <= during[i][0]) and (during[i][1] < hi_ if hs else during[i][1] <= hi_)
                   for i, lo_, ls, hi_, hs in bounded)
    spec, kf, bounds = (profile['construction'][k] for k in ('model', 'kf', 'bounds'))
    groups = [[(Q(lo), Q(hi)) for lo, hi in g] for g in fact['start_groups']]
    box = [(Q(lo), Q(hi)) for lo, hi in fact['start_box']]
    u0 = list(map(Q, fact['initial_input']))
    h = Q(fact['period'])
    lo, hi = map(Q, context['input_limits'])
    free = context.get('free_coordinate')
    require(fact['delay'] in (0, 1), 'only startup delays of 0 or 1 hold are handled')
    domain = [(-Q(d), Q(d)) for d in bounds['source_domain']]
    slo, shi = map(Q, context['safety_limits'])
    angle = bounds['shield_region']['indices'][0]
    checks = {}
    # 1. The startup hold at the held input, from every start in the box:
    #    safe throughout (capture angle) and inside the source domain.
    enclosures = []
    for g in groups if fact['delay'] == 1 else []:
        during = hold_box(spec, g, u0, h, width=width, accept=lambda b: contains(domain, b) and
                          (_method(fact['device']) == 'offset' or safe(b)))
        require(contains(domain, during), 'startup hold leaves the recorded source domain')
        if _method(fact['device']) == 'offset':
            # Buck: the startup hold is proved with the table shield itself. The
            # table (every cell checked exactly by table_shield.check_table:
            # first-order Taylor current and voltage rows over the whole hold,
            # and recovery rows) admits the held duty for the whole start group,
            # so the hold is safe throughout and ends inside the region. The
            # zeroth-order box 'during' is used only for the source domain.
            from clarity.taylor_lookup.lookup import LookupTable
            import math
            def outward(v, up):
                f = float(v)
                if (Q(f) < v) if up else (Q(f) > v):
                    f = math.nextafter(f, math.inf if up else -math.inf)
                return f
            box = [outward(v, k == 1) for lo_hi in g for k, v in enumerate(lo_hi)]   # contains the exact group
            centre = ((box[0]+box[1])/2, (box[2]+box[3])/2)
            low, high = LookupTable(fact['device']).interval(centre, state_box=box)
            require(all(low <= float(v) <= high for v in u0), 'table does not admit the startup duty on a start group')
        else:
            # Every SysML-bounded state within its bound throughout the hold (the motor: its current).
            require(safe(during), 'startup hold may leave the SysML safety bounds')
            if _method(fact['device']) == 'free-coordinate':
                require(slo <= during[angle][0] and during[angle][1] <= shi, 'startup hold may leave the capture angle')
        enclosures.append([[str(a), str(b)] for a, b in during])
    checks['startup_hold'] = dict(start_groups=fact['start_groups'], holds=fact['delay'], enclosures=enclosures, safety=[str(slo), str(shi)])
    # 2. current_domain: the recovery-region value at the first decision, for
    #    every start (W is convex, so its maximum over the hull is at a point).
    import itertools
    per_group, tail = [], Q(0)
    for g in groups:
        if fact['delay'] == 1:
            points, t = endpoint_points(kf, g, u0)
            tail = max(tail, t)
        else:
            points = [list(v) for v in itertools.product(*g)]
        # Every region here is convex, so its membership over a hull is decided at these points.
        require(all(region_ok(fact, context, domains, profile, p) for p in points), 'some SysML start is outside the shield region at the first decision')
        if _method(fact['device']) == 'free-coordinate':
            per_group.append(float(max(core_value(profile, p) for p in points)))
    checks['current_domain'] = dict(per_group_maximum_W=per_group, approx=max(per_group, default=None),
                                    limits=context['region_limits'], series_tail=str(tail), points='hull vertices')
    # 3. previous_input: the SysML held input is within the actuator limits.
    require(all(lo <= v <= hi for v in u0), 'SysML held input outside actuator limits')
    checks['previous_input'] = dict(value=list(map(str, u0)), limits=[str(lo), str(hi)])
    # 4. free_position (pendulum arm): the certificate starts from the largest SysML arm start.
    if free is not None:
        arm = free['coordinate']
        require(Q(free['initial']) == max(abs(box[arm][0]), abs(box[arm][1])), 'arm start bound is not the SysML range')
        checks['free_position'] = dict(start_bound=free['initial'], allocated=free['allocated'], total_holds=free['total_holds'],
                                       required=free['required'])
    else:
        require('free_position' not in smv, 'model has a free coordinate the episode does not certify')
    # 5. initial_error_valid:
    #    (a) the actual time-0 error, before the time-0 packet, is within eps
    #        (the KF knows the start: Assumption A);
    #    (b) the epoch -1 bound the model uses is |A^-1| (eps + w); the
    #        fictitious backward hold stays in the source domain, so the
    #        witnesses' per-step defect bound w applies to it.
    error = list(map(Q, owner_start['start_error']))
    require(all(e <= Q(b) for e, b in zip(error, owner_start['user_error_kf'])), 'time-0 error exceeds the user bound')
    from episode_error import derive
    derived = derive(profile, owner_start['user_error_kf'])
    require(derived['epoch_minus_one_error'] == case['initial_error'], 'model start error is not the derived bound')
    backward = []
    for g in groups:
        before = hold_box(spec, g, u0, h, width=width, accept=lambda b: contains(domain, b), direction=-1)
        require(contains(domain, before), 'algebraic epoch -1 state leaves the recorded source domain')
        backward.append([[str(a), str(b)] for a, b in before])
    checks['initial_error'] = dict(time0_actual=list(map(str, error)), time0_bound=owner_start['user_error'],
                                   epoch_minus_one_bound=case['initial_error'], backward_enclosures=backward,
                                   assumption='A: the KF knows the episode start to within the time-0 bound')
    # 6. cusum: the detector score starts at zero.
    require(Q(owner_start['cusum']) == 0 and not owner_start['alarm'], 'CUSUM does not start at zero')
    checks['cusum'] = dict(actual='0', allowed=['0', context['threshold']])
    # 7. start epoch: the converged start, then the SysML delay in held-input holds; first packet time 0.
    require(context['start_epoch'] == -1 and owner_start['startup_holds'] == fact['delay'] and owner_start['first_packet_epoch'] == 0,
            'startup is not the converged start and the SysML delay in held-input holds')
    checks['start_epoch'] = dict(model_index=-1, startup_holds=fact['delay'], first_packet_epoch=0)
    # 8. Gate start equals the model's ASSIGN init values.
    gate = owner_start['gate']
    expected = dict(phase='idle', step=0, verified=True, estimate_epoch=-1, checked_epoch=-1, checked_action=0)
    require(all(gate[k] == v for k, v in expected.items()), 'gate start differs from the model init')
    checks['gate'] = {k: gate[k] for k in expected}
    # 9. The controller command is unconstrained in the model, so every
    #    SysML target and every controller output is covered.
    lines = [l for l in smv.splitlines() if 'proposed_command' in l]
    require(all(l.startswith('VAR proposed_command') or l.lstrip().startswith('next(command)') for l in lines),
            'model constrains the controller command')
    checks['controller'] = 'proposed_command is a free input: any target and any controller output'
    # 10. init(history_valid) := TRUE: every start lies in the recorded source
    #     domain and its startup hold is safe (item 1).
    require(all(contains(domain, g) for g in groups), 'SysML start group outside the recorded source domain')
    require('init(history_valid) := TRUE;' in smv, 'model history start changed')
    checks['history_valid'] = dict(source_domain=[str(d) for d in bounds['source_domain']], startup_hold='item 1')
    known = ('INIT start_epoch', 'INIT cusum', 'INIT current_domain', 'INIT initial_error_valid', 'INIT previous_input', 'INIT free_position')
    for line in smv.splitlines():
        if line.startswith('INIT'):
            require(any(line.startswith(k) for k in known), 'undischarged INIT premise: '+line)
    return checks
