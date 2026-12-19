"""Exact domain/endpoint certificates that permit the next KF update."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import (Poly, require, matrix, dot, mv, mm, quadratic,
                      positive_ldl, positive_quadratic_terms)
from .support import inverse


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


UNIT, TINY = Q(1, 2**53), Q(1, 2**1075)


def motor_center_bound(current_limit, c_float, z_float):
    product = (1+UNIT)*abs(c_float)*current_limit+TINY
    return (z_float+(1+UNIT)*product+TINY)/(1-UNIT)


def conversion_budget(center_bound):
    return (UNIT*center_bound+TINY)/(1-UNIT)


def linear_decision_certificate(profile):
    construction = profile['construction']
    spec, kf, bounds = (construction[key] for key in ('model', 'kf', 'bounds'))
    a, b, k, s = [matrix(kf[key]) for key in ('A', 'B', 'K', 'S')]
    require(matrix(profile['A']) == a and list(map(Q, profile['B'])) == [r[0] for r in b]
            and matrix(profile['K']) == k and matrix(profile['S']) == s, 'runtime KF differs from the checked construction')
    require(list(map(Q, profile['w'])) == [Q(f)+Q(p) for f, p in zip(bounds['flow_defect'], bounds['prediction_arithmetic'])],
            'runtime shared-error budget differs from source defect plus guarded prediction error')
    require(list(map(Q, profile['correction'])) == list(map(Q, bounds['correction_arithmetic'])),
            'runtime correction budget mismatch')
    inv = matrix(kf['inverse_coordinates'])
    n = len(inv)
    require(not any(map(Q, spec['coordinate_offset']))
            and all(inv[i][j] == 0 for i in range(n) for j in range(n) if i != j),
            'decision conversion requires a new coordinate proof')
    # The reading delay is the SysML's (its execution order, clarity.facts); the KF's must equal it. This
    # proof's decision value is the guarded one-hold point prediction, so it covers a delay of one hold.
    from clarity.facts import facts
    delay = facts(profile['device'])['delay']
    require(kf['delay_steps'] == delay, profile['device']+': the KF delay differs from the SysML reading delay')
    require(delay == 1, profile['device']+': this decision proof covers a one-hold reading delay')
    indices = bounds['shield_region']['indices']
    out = dict(verified=True, delay=delay, decision_prediction_error=list(profile['w'][i] for i in indices),
               allocated_extra_rounding=profile['decision_rounding'])
    if inv == [[Q(i == j) for j in range(n)] for i in range(n)]:
        # Identity coordinates: the prediction is the decision value, no conversion.
        out.update(actual_coordinate_conversion_error=['0']*len(indices),
                   reason='The decision value is a guarded one-hold point prediction; identity coordinates introduce no additional conversion error.')
        return out
    # Scaled coordinates: the prediction is converted to physical units once. Table shield: an
    # admitted box lies inside the table grid (lookup.cpp box() refuses a box beyond the edges), so
    # the grid edges bound every admitted decision centre, and with it the conversion's rounding.
    from clarity.uniform_model import load, model_path
    from clarity.paths import ROOT
    from .table_shield import read_table
    require(load(model_path(profile['device'])).source_hash == profile['model_sha256'], profile['device']+' domain certificate has a different source')
    table = read_table(ROOT/f"clarity/taylor_lookup/payload/{profile['device']}.bin", len(indices))
    centers = [max(abs(Q(e[0])), abs(Q(e[-1]))) for e in table['edges']]
    required = [conversion_budget(x) for x in centers]
    allocated = list(map(Q, profile['decision_rounding']))
    require(all(x <= y for x, y in zip(required, allocated)), 'admitted-center conversion exceeds the existing margin')
    out.update(admitted_center_bounds=list(map(str, centers)), required_conversion_error=list(map(str, required)),
               table_sha256=table['sha256'],
               center_hull_rule='Every admitted box lies inside the table grid, so the grid edges bound the centre.',
               reason='The guarded one-hold prediction is converted once; the table grid bounds the admitted centre, so the conversion is bounded without presuming the estimation-error envelope.')
    return out


def free_source_coordinate_certificate(profile):
    construction = profile['construction']
    spec, kf, bounds = (construction[key] for key in ('model', 'kf', 'bounds'))
    free = [i for i, b in enumerate(bounds['shield_region']['bounds']) if b is None]
    f, g = matrix(spec['F']), matrix(spec['G'])
    physical = list(map(Q, bounds['source_domain']))
    total = profile['horizon']+kf['delay_steps']   # the startup holds, then the protected holds
    h, input_bound = Q(spec['period']), Q(bounds['input_bound'])
    result = []
    for i in free:
        require(all(f[i][j] == 0 for j in free), 'free source coordinates require a coupled comparison proof')
        rate = sum(abs(v)*b for v, b in zip(f[i], physical))+sum(abs(v)*input_bound for v in g[i])+abs(Q(spec['offset'][i]))
        required = abs(Q(spec['initial_state'][i]))+total*h*rate
        require(required <= physical[i], 'full source horizon exceeds the recorded free-coordinate domain')
        result.append(dict(coordinate=i, initial=spec['initial_state'][i], period=str(h), derivative_bound=str(rate),
                           total_holds=total, required=str(required), allocated=str(physical[i])))
    return result


def endpoint_coefficient_certificate(profile):
    """Existing numerical endpoint errors dominate exact source-flow errors."""
    kf = profile['construction']['kf']
    indices = profile['construction']['bounds']['shield_region']['indices']
    phi, gamma = matrix(kf['physical_phi']), matrix(kf['physical_gamma'])
    f = matrix(profile['construction']['model']['F'])
    omitted = set(range(len(phi)))-set(indices)
    require(all(not f[i][j] and not phi[i][j] for i in indices for j in omitted),
            'source endpoint safety subsystem is not closed')
    checked = []
    for i in indices:
        exact = phi[i]+[gamma[i][0], Q(kf['physical_offset'][i])]
        require(exact[-1] == 0, 'affine endpoint needs an offset proof')
        rounded = [Q(float(v)) for v in exact]
        error, accumulated = [Q(0)]*len(exact), [Q(0)]*len(exact)
        for j, coefficient in enumerate(rounded):
            accumulated[j] += abs(coefficient)
            error[j] += UNIT*abs(coefficient)
            error = [(1+UNIT)*e+UNIT*t for e, t in zip(error, accumulated)]
        for j in range(len(phi)):
            error[j] += UNIT*abs(rounded[j])
        for j in indices+[len(phi)]:
            tail = Q(kf['phi_tail']) if j < len(phi) else Q(kf['gamma_tails'][0])
            needed = abs(exact[j]-rounded[j])+tail
            require(error[j] >= needed, 'numerical endpoint box omits a source-flow coefficient error')
            checked.append(dict(row=i, column=j, required=str(needed), available=str(error[j])))
    return dict(verified=True, coefficient_inequalities=checked, enlarges_envelope=False)


def box_quadratic_certificate(weight, radii, cap):
    xi = [Poly.variable('xi'+str(i)) for i in range(len(radii))]
    error = [b*x for b, x in zip(radii, xi)]
    upper = sum(abs(v)*radii[i]*radii[j] for i, row in enumerate(weight) for j, v in enumerate(row))
    terms = sum((abs(v)*radii[i]*radii[j]*(1-(1 if v >= 0 else -1)*xi[i]*xi[j])
                 for i, row in enumerate(weight) for j, v in enumerate(row)), Poly())
    require((upper-quadratic(weight, error)).equals(terms), 'box quadratic polynomial identity failed')
    require(upper <= cap, 'source endpoint error exceeds the allocated quadratic norm budget')
    return upper


def conic_source_certificate(profile):
    from clarity.continuous_hold import held_input_map
    from clarity.pendulum.recoverability import W, ETA
    from clarity.pendulum.residual_detector import PendulumPhysics
    from clarity.taylor_lookup.adapters import FirstOrderPendulum
    from clarity.verification.linear_binding import ShieldBinding
    model = PendulumPhysics.from_sysml()
    binding = ShieldBinding(model.source_path, FirstOrderPendulum(model.source_path))
    source = binding.shield
    require(binding.source_hash == profile['model_sha256'], 'conic source domain has a different source')
    weight = matrix(W)
    f, g, h = matrix(source.A), list(map(Q, source.B)), Q(source.h)
    bounds = list(map(Q, source.recovery.bounds))
    flow, control = matrix(source.recovery.M), list(map(Q, source.recovery.N))
    require(bounds == [Q(v) for v in profile['construction']['bounds']['shield_region']['bounds'] if v is not None],
            'physical domain differs between source shield and envelope')
    phi, gamma, ep, eg = held_input_map(f, g, h, terms=80, digits=60)
    voltage = Q(source.voltage)
    errors = [sum((abs(phi[i][j]-flow[i][j])+ep)*bounds[j] for j in range(3))
              +(abs(gamma[i]-control[i])+eg)*voltage for i in range(3)]
    error_energy = box_quadratic_certificate(weight, errors, ETA*ETA)
    z, e = [Poly.variable('z'+str(i)) for i in range(3)], [Poly.variable('e'+str(i)) for i in range(3)]
    left = ETA*(1-ETA)*(1-quadratic(weight, [a+b for a, b in zip(z, e)]))
    right = ETA*((1-ETA)**2-quadratic(weight, z))+(1-ETA)*(ETA**2-quadratic(weight, e))
    right += positive_quadratic_terms(weight, [ETA*a-(1-ETA)*b for a, b in zip(z, e)])
    require(left.equals(right), 'endpoint recovery-region preservation identity failed')
    coordinate_proofs = []
    for i, radius in enumerate(bounds):
        slack = [[radius*radius*v-Q(i == j == k) for k, v in enumerate(row)] for j, row in enumerate(weight)]
        positive_ldl(slack)
        coordinate_proofs.append(dict(coordinate=i, radius=str(radius), positive_slack_verified=True))
    abs_f = [[abs(v) for v in row] for row in f]
    resolvent = inverse([[Q(i == j)-h*abs_f[i][j] for j in range(3)] for i in range(3)])
    require(all(v >= 0 for row in resolvent for v in row), 'source whole-hold resolvent is not nonnegative')
    require(mm([[Q(i == j)-h*abs_f[i][j] for j in range(3)] for i in range(3)], resolvent)
            == [[Q(i == j) for j in range(3)] for i in range(3)], 'source tube inverse identity failed')
    field = [dot(row, bounds)+abs(b)*voltage for row, b in zip(abs_f, g)]
    tube = mv(resolvent, [h*v for v in field])
    ga = [sum(f[2][i]*f[i][j] for i in range(3)) for j in range(3)]
    jerk = dot(list(map(abs, ga)), bounds)+abs(dot(f[2], g))*voltage+dot(list(map(abs, ga)), tube)
    peak = bounds[0]+h*bounds[2]+h*h*field[2]/2+jerk*h**3/6+Q(source.epsilon)
    require(peak <= Q(source.limit), 'source whole-hold angle bound does not imply safety')
    return dict(verified=True, source_sha256=binding.source_hash, coordinate_proofs=coordinate_proofs,
                physical_flow_error=list(map(str, errors)), error_energy_upper=str(error_energy), eta=str(ETA),
                nominal_endpoint_threshold=str((1-ETA)**2), endpoint_domain_polynomial_identity=True,
                whole_hold_angle_bound=str(peak), angle_limit=str(Q(source.limit)),
                proof_rules=['nonnegative-certificate', 'bounded-product', 'squared-coordinate'],
                implication='A covered actual initial state admitted by the source conic guard remains safe throughout the hold and ends in the same source recovery region.')


def table_source_certificate(profile, device):
    """Table shield: the recovery region's exact certificate, its
    coordinate bounds inside the domain the KF envelope's defect bounds use, and
    the table's safety limit inside the SysML limit. With the table checks
    (table_shield.check_table) an admitted voltage keeps the safety quantity
    within the limit over the whole hold and ends the hold inside the region,
    for every state of the box."""
    import json as _json
    from clarity.paths import ROOT
    indices = profile['construction']['bounds']['shield_region']['indices']
    domain = [Q(profile['construction']['bounds']['source_domain'][i]) for i in indices]
    recipe = _json.loads((ROOT/'clarity/taylor_lookup/inputs'/(device+'.json')).read_text())
    lo, hi = map(Q, recipe['limits'][0])
    if _method(device) == 'offset':
        # The buck region is an ellipsoid around its centre equilibrium X0 (from the SysML): coordinate
        # extents e_i (|x_i - X0_i| <= e_i), magnitude bounds |X0_i| + e_i inside
        # the envelope domain, and both table limits inside the SysML limits.
        from clarity.prepared_devices.models import DeviceModel
        from clarity.prepared_devices.buck_taylor_recovery import BuckTaylorRecovery, W as BW, sqrt_upper, inverse2, source_system
        model = DeviceModel(device); rec = BuckTaylorRecovery(model)
        report, weight = rec.report, matrix(BW)
        inv = inverse2(BW); extents = [sqrt_upper(inv[i][i]) for i in range(2)]
        bounds = [abs(c)+e for c, e in zip(rec.X0, extents)]
        _, _, _, _, _, limit, volts, _ = source_system(model)
        (clo, chi), (vlo, vhi) = [tuple(map(Q, v)) for v in recipe['limits']]
        require(report['checked'], 'recovery region certificate failed')
        require(profile['model_sha256'] == profile['construction']['model']['source_sha256'], 'source binding mismatch')
        require(all(b <= d for b, d in zip(bounds, domain)), 'recovery region leaves the domain of the KF envelope defect bounds')
        require(-limit < clo < 0 < chi < limit and volts[0] <= vlo < vhi <= volts[1], 'table safety limits are not inside the SysML limits')
        coordinate_proofs = []
        for i, radius in enumerate(extents):
            slack = [[radius*radius*v-Q(i == j == k) for k, v in enumerate(row)] for j, row in enumerate(weight)]
            positive_ldl(slack)
            coordinate_proofs.append(dict(coordinate=i, centre=str(rec.X0[i]), extent=str(radius), positive_slack_verified=True))
        return dict(verified=True, device=device, source_sha256=profile['model_sha256'], coordinate_proofs=coordinate_proofs,
                    region_bounds=list(map(str, bounds)), region_box=[[str(c-e), str(c+e)] for c, e in zip(rec.X0, extents)],
                    envelope_domain=list(map(str, domain)), table_limits=recipe['limits'],
                    safety_limit=dict(current=str(limit), voltage=list(map(str, volts))), region_report={k: v for k, v in report.items() if k != 'certificate'},
                    implication='An admitted box keeps every state safe over the hold (current and voltage) and ends inside the recovery region (table rows, checked by table_shield).')
    if _method(device) == 'free-coordinate':
        from clarity.pendulum.residual_detector import PendulumPhysics
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        import clarity.pendulum.recoverability as R
        shield = PendulumLipschitzShield(PendulumPhysics.from_sysml().source_path)
        report, weight = shield.recovery.report, matrix(R.W)
        bounds = list(map(Q, shield.recovery.bounds)); limit = Q(shield.limit)
    else:
        from clarity.dc_motor.model import MotorModel
        from clarity.dc_motor.taylor_recovery import MotorTaylorRecovery, W as MW, sqrt_upper, inverse2
        model = MotorModel(); rec = MotorTaylorRecovery(model)
        report, weight = rec.report, matrix(MW)
        inv = inverse2(MW); bounds = [sqrt_upper(inv[i][i]) for i in range(2)]
        limit = model.exact_parameters.limit
    require(report['checked'], 'recovery region certificate failed')
    require(profile['model_sha256'] == profile['construction']['model']['source_sha256'], 'source binding mismatch')
    require(all(b <= d for b, d in zip(bounds, domain)), 'recovery region leaves the domain of the KF envelope defect bounds')
    require(-limit <= lo < 0 < hi <= limit, 'table safety limit is not inside the SysML limit')
    coordinate_proofs = []
    for i, radius in enumerate(bounds):
        slack = [[radius*radius*v-Q(i == j == k) for k, v in enumerate(row)] for j, row in enumerate(weight)]
        positive_ldl(slack)
        coordinate_proofs.append(dict(coordinate=i, radius=str(radius), positive_slack_verified=True))
    return dict(verified=True, device=device, source_sha256=profile['model_sha256'], coordinate_proofs=coordinate_proofs,
                region_bounds=list(map(str, bounds)), envelope_domain=list(map(str, domain)),
                table_limit=str(hi), angle_limit=str(limit), safety_limit=str(limit), region_report={k: v for k, v in report.items() if k != 'certificate'},
                implication='An admitted box keeps every state safe over the hold and ends inside the recovery region (table rows, checked by table_shield).')
