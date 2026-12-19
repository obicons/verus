"""Deterministic KF/CUSUM error synthesis with independently checked bounds.

The conic solver proposes multipliers. Exact-rational weak duality checks the
result, without trusting its objective or a floating-point dual residual.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math
import numpy as np


def rational(a):
    return [[Q(float(v)) for v in row] for row in np.asarray(a)]


def eye(n):
    return [[Q(i == j) for j in range(n)] for i in range(n)]


def mm(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def norm(a):
    return max(sum(map(abs, row)) for row in a)


def ceilq(v, digits=24):
    scale = 10**digits
    return Q(-((-v.numerator*scale)//v.denominator), scale)


def upperfloat(v):
    f = float(v)
    return math.nextafter(f, math.inf) if Q(f) < v else f


def sqrtq(v):
    f = Q(math.sqrt(float(v)))
    while f*f < v:
        f = Q(math.nextafter(float(f), math.inf))
    return f


def check_normalization(s):
    # Any number of measured channels: exact symmetry and LDL positivity.
    from clarity.verification.kf_certificate_replay import positive_inverse
    sq = rational(s)
    try:
        positive_inverse(sq)
    except ValueError as error:
        raise ValueError('normalization must be exactly symmetric positive definite') from error
    return sq


def gain_schedule(physics, config, steps):
    from clarity.verification.linear_kf import gain_schedule as generated_schedule
    return generated_schedule(physics.generated_kf, steps)


def comparison_indices(n, honest):
    # The arm angle drives nothing but itself, so with any truthful channel but
    # the arm angle the comparison runs on (pendulum angle, arm rate, pendulum rate).
    return list(range(n)) if n == 2 or honest == 0 else list(range(1, n))


def comparison_gain(a, honest):
    """Proposal only: a pole-placement observer gain from the truthful row
    (the same rule as kf_repair); coarse_certificate checks the contraction."""
    from scipy.signal import place_poles
    a = np.asarray(a, float); n = len(a); indices = comparison_indices(n, honest)
    sub = a[np.ix_(indices, indices)]
    observation = a[honest, indices][:, None]
    proposed = place_poles(sub.T, observation, np.linspace(.4, .7, len(indices))).gain_matrix.T[:, 0]
    lift = [0.0]*n
    for i, value in zip(indices, proposed):
        lift[i] = float(value)
    return lift


def coarse_certificate(a, k, s, config, initial, honest, terms=180):
    """Uniform-in-time comparison bound used only to initialize short suffixes."""
    aq, kq, sq = rational(a), rational(k), check_normalization(s)
    cap = Q(config.cusum_threshold)+Q(config.cusum_drift)
    m = len(sq)
    residual = sqrtq(cap*max(sq[i][i] for i in range(m)))
    l = list(map(lambda x: Q(float(x)), comparison_gain(a, honest)))
    f = [[aq[i][j]-l[i]*aq[honest][j] for j in range(4)] for i in range(4)]
    g = [[l[i]*Q(j == honest)-kq[i][j] for j in range(m)] for i in range(4)]
    indices = comparison_indices(4, honest)
    if honest != 0 and any(f[i][0] for i in indices):
        raise ValueError('safety subsystem does not close without arm angle')
    f = [[f[i][j] for j in indices] for i in indices]
    g = [g[i] for i in indices]
    n = len(indices)
    power, powers = eye(n), []
    for block in range(1, 401):
        powers.append(power)
        power = mm(power, f)
        if norm(power) < Q(1, 2):
            break
    else:
        raise ValueError('comparison contraction was not verified')
    contraction = norm(power)
    total_g = sum(norm(mm(p, g)) for p in powers)/(1-contraction)
    transient = max(norm(p) for p in powers)*max(initial)
    power, bounds = eye(n), [Q(0)]*n
    for _ in range(terms):
        impulse = mm(power, g)
        bounds = [b+residual*sum(map(abs, row)) for b, row in zip(bounds, impulse)]
        power = mm(power, f)
    bounds = [ceilq(b+residual*sum(map(abs, row))*total_g+transient, 20)
              for b, row in zip(bounds, power)]
    return dict(honest=honest, indices=indices, bounds=list(map(str, bounds)),
                residual_coordinate_bound=str(residual), block=block,
                contraction=str(ceilq(contraction, 16)), impulse_terms=terms,
                scope='uniform all accepted histories from the certified initial enclosure')


def _proposal_only():
    import os
    return os.environ.get('CLARITY_SYNTHESIS_FLOAT') == '1'


def _dual_upper_float(a, k, s, initial, target, honest, multipliers, nu, tau, drift):
    """Floating-point value of dual_upper, for proposals only (CLARITY_SYNTHESIS_FLOAT=1).
    Not a proof: the repair step and the proof pipeline check every
    certificate exactly afterwards."""
    a, k, s = (np.asarray(x, float) for x in (a, k, s))
    p = np.asarray(target, float); b = np.array([float(Q(v)) for v in initial])
    lam = [max(float(v), 1e-18) for v in multipliers]; energy = 0.0
    unit = np.eye(k.shape[1])[honest]
    for weight, nuisance in zip(reversed(lam), reversed([float(v) for v in nu])):
        v = -(k.T @ p) - nuisance*unit
        energy += float(v @ s @ v)/(4*weight)
        p = a.T @ p + nuisance*a[honest]
    budget = float(drift)*sum(lam)+float(tau)*(lam[-1]+sum(max(0.0, x-y) for x, y in zip(lam[:-1], lam[1:])))
    value = float(np.abs(p) @ b)+energy+budget
    return ceilq(Q(value*(1+1e-9)), 16)


def dual_upper(a, k, s, initial, target, honest, multipliers, nu, tau, drift,
               initial_score_lower=0):
    if _proposal_only() and not initial_score_lower:
        return _dual_upper_float(a, k, s, initial, target, honest, multipliers, nu, tau, drift)
    return _dual_upper_exact(a, k, s, initial, target, honest, multipliers, nu, tau, drift, initial_score_lower)


def _dual_upper_exact(a, k, s, initial, target, honest, multipliers, nu, tau, drift,
                      initial_score_lower=0):
    """Exact weak-duality upper bound, valid for ANY nu and positive lambda.

    Backward adjoints eliminate dynamics and the truthful-channel equality.
    Complete the square in each residual, then maximize the remaining linear
    expression over 0 <= CUSUM <= tau. No stationarity tolerance is trusted.
    """
    aq, kq, sq = rational(a), rational(k), check_normalization(s)
    p = list(map(lambda v: Q(float(v)), target))
    b = [Q(v) for v in initial]
    lam = [Q(max(float(v), 1e-18)) for v in multipliers]
    nus = [Q(float(v)) for v in nu]
    energy = Q(0); m = len(sq)
    for weight, nuisance in zip(reversed(lam), reversed(nus)):
        v = [-sum(kq[i][j]*p[i] for i in range(len(p)))-nuisance*Q(j == honest)
             for j in range(m)]
        energy += sum(v[i]*sq[i][j]*v[j] for i in range(m) for j in range(m))/(4*weight)
        p = [sum(aq[i][j]*p[i] for i in range(len(p)))+nuisance*aq[honest][j]
             for j in range(len(p))]
    budget = Q(drift)*sum(lam)+Q(tau)*(lam[-1]+sum(max(Q(0), x-y)
                        for x, y in zip(lam[:-1], lam[1:])))
    budget -= lam[0]*Q(initial_score_lower)
    return ceilq(sum(abs(x)*v for x, v in zip(p, b))+energy+budget, 16)


def solve_support(a, k, s, initial, target, honest, steps, config):
    return _solver_support(a, k, s, initial, target, honest, steps, config)


def _solver_support(a, k, s, initial, target, honest, steps, config):
    import cvxpy as cp
    n = len(initial)
    scales = np.array([.01, .01, .1, .1])[:n]
    residual_scale = .001
    m = np.asarray(k).shape[1]
    raw_e, raw_r = cp.Variable((n, steps+1)), cp.Variable((m, steps))
    e = cp.multiply(scales[:, None], raw_e)
    r = residual_scale*raw_r
    z = cp.Variable(steps+1)
    b = np.array([float(Q(x)) for x in initial])
    constraints = [raw_e[:, 0] <= b/scales, raw_e[:, 0] >= -b/scales,
                   z >= 0, z <= config.cusum_threshold]
    energies, truthful = [], []
    inverse_s = np.linalg.inv(s)
    # Proposal only: the truthful reading carries the encoder quantization
    # (half a count, resolution = std*sqrt(12)), so the multipliers are chosen
    # for the problem the repair certifies (dual_upper/linear_bound add
    # |nu|*measurement exactly; nothing here is trusted).
    quantum = float(getattr(config, 'encoder_std_radians', 0.0))*np.sqrt(3.0)
    if getattr(config, 'truthful_quantum', None):
        quantum = float(config.truthful_quantum[honest])
    noise = cp.Variable(steps) if quantum > 0 else None
    if noise is not None:
        constraints += [noise <= quantum/residual_scale, noise >= -quantum/residual_scale]
    for j in range(steps):
        constraints.append(raw_e[:, j+1] == cp.multiply(1/scales, a @ e[:, j]-k @ r[:, j]))
        h = (a[honest] @ e[:, j])/residual_scale-raw_r[honest, j]+(noise[j] if noise is not None else 0) == 0
        q = cp.quad_form(raw_r[:, j], cp.psd_wrap(inverse_s*residual_scale**2)) <= config.cusum_drift+z[j+1]-z[j]
        constraints.extend([h, q]); truthful.append(h); energies.append(q)
    output_scale = max(abs(target*scales))
    problem = cp.Problem(cp.Maximize((target @ e[:, -1])/output_scale), constraints)
    try:
        problem.solve(solver='CLARABEL', tol_gap_abs=1e-9, tol_feas=1e-9,
                      tol_gap_rel=1e-9, max_iter=200)
    except cp.error.SolverError:
        pass
    if problem.status not in ('optimal', 'optimal_inaccurate'):
        # Proposals only (dual_upper below and the repair check every bound exactly): a
        # looser solve with more iterations when the first one stops early.
        problem.solve(solver='CLARABEL', tol_gap_abs=1e-7, tol_feas=1e-7,
                      tol_gap_rel=1e-7, max_iter=3000)
    if problem.status not in ('optimal', 'optimal_inaccurate'):
        raise ValueError('support problem: '+str(problem.status))
    lam = [max(1e-18, output_scale*float(np.asarray(c.dual_value).item())) for c in energies]
    nu = [output_scale*float(np.asarray(c.dual_value).item())/residual_scale for c in truthful]

    def closed_form(signed):
        # Proposal only: for given nu the backward adjoints do not depend on lambda, so each
        # lambda is set to its closed-form minimizer of v'Sv/(4 lambda) + (drift +
        # threshold/steps)*lambda: the threshold's budget spread evenly over the steps, which is
        # exact for equal v'Sv (the near-zero threshold leaves the solver's lambda
        # ill-conditioned). The lambdas follow the sign of nu they are used with; dual_upper
        # below is the exact check.
        pf = np.array(target, float); vs = []
        for nuisance in reversed(signed):
            v = -(k.T @ pf) - nuisance*np.eye(m)[honest]
            vs.append(float(v @ s @ v))
            pf = a.T @ pf + nuisance*a[honest]
        vs.reverse()
        rate = config.cusum_drift+config.cusum_threshold/steps
        return [max(1e-18, float(np.sqrt(max(x, 0.0)/(4*rate)))) for x in vs]
    candidates = []
    for sign in (1, -1):
        signed = [sign*v for v in nu]
        weights = closed_form(signed) if quantum > 0 else lam
        candidates.append((dual_upper(a, k, s, initial, target, honest, weights, signed, config.cusum_threshold,
                                      config.cusum_drift), sign, weights))
    bound, sign, lam = min(candidates, key=lambda c: c[0])
    bounds = [(bound, sign)]
    bound, sign = min(bounds)
    return dict(bound=str(bound), primal=float(problem.value)*output_scale, steps=steps,
                initial=list(map(str, initial)), target=list(map(float, target)),
                lambda_=lam, nu=[sign*v for v in nu],
                symmetry='negative support equals positive: centered initial box and quadratic detector',
                verified=True, solver_status=problem.status)


def check_support(record, a, k, s, honest, config):
    if _proposal_only():
        return Q(record['bound'])  # proposals only; checked exactly later
    checked = dual_upper(a, k, s, record['initial'], record['target'], honest,
                         record['lambda_'], record['nu'], config.cusum_threshold,
                         config.cusum_drift)
    if checked > Q(record['bound']):
        raise ValueError('invalid dual certificate')
    return checked



