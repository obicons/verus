"""The linear models' estimator synthesis, computed by the pipeline in place of the old
synthesis records.

From the SysML model and the design file (sections kf and cusum): the steady KF of the
generated linear construction (clarity/verification/linear_block.py), the attack length N
(the SysML deadline in holds, plus the reset hold), and the CUSUM drift by the rule every model
uses: drift = drift_margin x a proven upper bound on every honest score r' S^-1 r of the KF
(clarity/verification/honest_score.py: the certificate's error model with every reading
truthful: reading errors, flow defect and rounding, from the converged start of Assumption A,
case_b.initial_error_bound, the start the radius is proven from). Then the support linear programs (clarity/pendulum/kf_envelope.py), one
per truthful channel, state coordinate and window length up to the design file's
support_suffix, whose dual solutions are proposals: the bundle step
(clarity/verification/kf_repair.py) recomputes every bound from them in exact arithmetic.

Output, in the layout the bundle step reads: setup.json, envelope.json and the dual
solutions (certificates.jsonl; dual-certificates.jsonl for the pendulum)."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

SCHEMA = 'clarity.kf-synthesis.v1'


def design(device):
    from clarity.design import load
    return load(device)


def attack_horizon(device):
    """The attack length N: the SysML episode deadline in holds, plus the reset hold."""
    from clarity.uniform_model import load, model_path
    u = load(model_path(device))
    holds = u.value('controller::episodeDeadlineSeconds', exact_value=True)/u.value('plant::stepDurationSeconds', exact_value=True)
    if holds.denominator != 1:
        raise ValueError(f'{device}: the deadline is not a whole number of holds')
    return int(holds)+1


def profile(device, drift, suffix):
    from .kf_repair import linear_profile
    c = design(device)['cusum']
    env = dict(config=dict(cusum_threshold=c['threshold'], cusum_drift=drift), horizon_steps=attack_horizon(device))
    return linear_profile(device, dict(suffix=suffix), env)


def _up(value):
    """The binary64 value at or above an exact rational."""
    b = float(value)
    return b if Fraction(b) >= value else math.nextafter(b, math.inf)


def drift(device, suffix=None):
    """The CUSUM drift of a linear model by the rule: drift_margin x a proven upper bound on every
    honest score r' S^-1 r of the KF (honest_score.kf_honest_bound) in the certificate's error model,
    from the profile's converged start (ASSUMPTIONS.md 4.9). Design file: cusum.drift_margin,
    cusum.direction_grid, kf.support_suffix, case_b.initial_error_bound.
    The profile's rounding bounds grow with the drift (the correction's support grows with
    threshold + drift), so the drift is a checked fixed point: margin x the bound computed with the
    drift itself in the profile is at most the drift."""
    from .honest_score import kf_honest_bound
    d = design(device); c = d['cusum']; suffix = suffix or d['kf']['support_suffix']
    margin = Fraction(str(c['drift_margin'])); grid = int(c['direction_grid'])

    def required(b):
        prof = profile(device, b, suffix)
        bound, how = kf_honest_bound(prof, grid)
        return margin*bound, bound, how, prof

    slack = 1+Fraction(1, 2**20)                    # room for the rounding bounds' growth with the drift
    b = _up(required(c['threshold'])[0]*slack)      # first value: the profile with the threshold as drift
    for _ in range(4):
        value, bound, how, prof = required(b)
        if value <= Fraction(b):
            return b, dict(honest_score_bound=str(bound), honest_score_bound_float=float(bound), drift_margin=c['drift_margin'],
                           start_error=prof['start_error'], initial_error=list(prof['initial']),
                           fixed_point='drift_margin x the honest-score bound of the profile with this drift <= the drift', **how)
        b = _up(value*slack)
    raise ValueError(f'{device}: the drift fixed point did not close')


class Config:
    def __init__(self, threshold, drift, quantum):
        self.cusum_threshold = threshold; self.cusum_drift = drift; self.truthful_quantum = quantum


PROFILE = None   # the profile the exact bounds are computed with (set before the pool forks)


def exact_bound(row, initial):
    from .kf_repair import linear_bound
    from fastq import Q
    return linear_bound(PROFILE, row, list(map(Q, initial)))


def _solve(task):
    """One program solved directly: the prefix rows from the small initial box, the suffix row
    from the coarse bound."""
    from clarity.pendulum.kf_envelope import solve_support
    a, k, s, initial, target, honest, steps, threshold, drift, quantum, coordinate, suffix, comparison = task
    a, k, s = np.array(a), np.array(k), np.array(s); target = np.array(target)
    row = solve_support(a, k, s, initial, target, honest, steps, Config(threshold, drift, quantum))
    row.update(honest=honest, coordinate=coordinate, kind='suffix' if steps == suffix else 'support')
    return row


def recent_lengths(steps):
    return sorted({steps//2, steps-25, steps-50, steps-100, steps-200} & set(range(1, steps)))


def extend(a, k, s, direct, base, threshold, drift, comparison, label='solved'):
    """The row `direct` with the multipliers of the shorter row `base` for its most recent steps,
    before them the comparison gain of the coarse bound (nu = -l'p, p <- (A - l a_h')'p, a
    contraction) driving the adjoint to zero; (its exact bound, the row)."""
    honest, steps, initial, T = direct['honest'], direct['steps'], direct['initial'], base['steps']
    target = np.array(direct['target'], float); l = np.array(comparison[honest])
    nu_recent = list(base['nu']); p = target.copy()
    for x in reversed(nu_recent):
        p = a.T@p+x*a[honest]
    earlier = []
    for _ in range(steps-T):
        x = -float(l@p); earlier.append(x); p = a.T@p+x*a[honest]
    row = dict(direct, **closed_form(a, k, s, initial, target, honest, list(reversed(earlier))+nu_recent, threshold, drift),
               construction=f'{label} {T} + comparison gain', final_adjoint=float(np.abs(p).max()))
    return exact_bound(row, initial), row


def _choose(task):
    """A row's multipliers chosen by exact bound (kf_repair.linear_bound, the bundle step's). The
    solver's multipliers of a long program are inaccurate (it reports optimal_inaccurate, and their
    dual bound grows with the length), so the candidates are the program solved directly and, for
    several shorter lengths, the directly solved shorter program extended (extend)."""
    a, k, s, direct, shorter, threshold, drift, comparison = task
    a, k, s = np.array(a), np.array(k), np.array(s)
    candidates = [(exact_bound(direct, direct['initial']), dict(direct, construction='direct'))]
    candidates += [extend(a, k, s, direct, base, threshold, drift, comparison) for base in shorter]
    bound, row = min(candidates, key=lambda c: c[0])
    row.update(bound=str(bound), candidates={c[1]['construction']: float(c[0]) for c in candidates})
    return row


def _settle(task):
    """One series of chosen rows (one truthful reading and coordinate), in order of length: each
    row also tries the best earlier row whose adjoint is already driven to zero, extended.
    Extending such a row costs little (a directly solved row's adjoint need not be small: the small
    initial box does not penalize it), so the bounds do not grow with the length."""
    from fastq import Q
    a, k, s, series, threshold, drift, comparison = task
    a, k, s = np.array(a), np.array(k), np.array(s)
    settled = None; out = []
    for row in sorted(series, key=lambda r: r['steps']):
        bound = Q(row['bound'])
        if settled is not None:
            b, candidate = extend(a, k, s, row, settled[1], threshold, drift, comparison, label='settled')
            row['candidates'] = dict(row['candidates'], settled=float(b))
            if b < bound:
                bound, row = b, dict(candidate, bound=str(b), candidates=row['candidates'])
        out.append(row)
        if row['kind'] == 'support' and row.get('final_adjoint', 1.0) < 1e-12 and (settled is None or bound <= settled[0]):
            settled = (bound, row)
    return out


def closed_form(a, k, s, initial, target, honest, nu, threshold, drift):
    """The lambdas for given nu in closed form (each the minimizer of v'Sv/(4 lambda) + (drift +
    threshold/steps) lambda) and the binary64 value of the dual bound (proposals only)."""
    from clarity.pendulum.kf_envelope import _dual_upper_float
    m = k.shape[1]; steps = len(nu); pf = target.copy(); vs = []
    for x in reversed(nu):
        v = -(k.T@pf)-x*np.eye(m)[honest]; vs.append(float(v@s@v)); pf = a.T@pf+x*a[honest]
    vs.reverse(); rate = drift+threshold/steps
    lam = [max(1e-18, float(np.sqrt(max(c, 0.0)/(4*rate)))) for c in vs]
    bound = _dual_upper_float(a, k, s, initial, target, honest, lam, nu, threshold, drift)
    return dict(nu=list(map(float, nu)), lambda_=lam, bound=str(bound), initial=list(map(str, initial)))


def synthesize(device, output, workers=1):
    """Write the synthesis (setup.json, envelope.json, the dual solutions) to output."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from .kf_repair import coarse
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    d = design(device); suffix = int(d['kf']['support_suffix'])
    b, rule = drift(device, suffix)
    prof = profile(device, b, suffix)
    f = lambda rows: [[float(Fraction(v)) for v in r] for r in rows]
    a, k, s = f(prof['A']), f(prof['K']), f(prof['S'])
    n, m = len(a), len(k[0])
    quantum = tuple(float(Fraction(v)) for v in prof['measurement'])
    initial = list(map(Fraction, prof['initial']))
    from fastq import Q
    coarse_bounds = [coarse(prof, h, list(map(Q, prof['initial']))) for h in range(m)]
    comparison = [[float(Fraction(v)) for v in row] for row in prof['comparison']]   # the coarse bound's gains
    # The bounded quantities, as kf_repair.check expects them: for the pendulum the decision
    # state A e in coordinates 1-3 (its arm angle is bounded by the arm-domain certificate),
    # for the motor and the buck each state coordinate.
    if _method(device) == 'free-coordinate':
        targets = [(i, [float(Fraction(v)) for v in prof['A'][i]]) for i in range(1, n)]
    else:
        targets = [(i, list(np.eye(n)[i])) for i in range(n)]
    tasks = []
    for h in range(m):
        for i, target in targets:
            for steps in range(1, suffix+1):
                start = coarse_bounds[h]['bounds'] if steps == suffix else list(map(str, prof['initial']))
                tasks.append((a, k, s, start, target, h, steps, float(d['cusum']['threshold']), b, quantum, i, suffix, comparison))
    global PROFILE
    PROFILE = prof
    env_ = dict(os.environ)
    os.environ['CLARITY_SYNTHESIS_FLOAT'] = '1'     # proposals only: the bundle step checks every bound exactly
    try:
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as pool:
            rows = list(pool.map(_solve, tasks, chunksize=4))
            # each row's multipliers chosen by exact bound: in parallel from its own program and the
            # shorter directly solved ones, then per series the settled rows extended (_settle)
            threshold = float(d['cusum']['threshold'])
            solved = {(r['honest'], r['coordinate'], r['steps']): r for r in rows if r['kind'] == 'support'}
            rows = list(pool.map(_choose, [(a, k, s, r, [solved[(r['honest'], r['coordinate'], T)] for T in recent_lengths(r['steps'])],
                                            threshold, b, comparison) for r in rows], chunksize=4))
            series = {}
            for r in rows:
                series.setdefault((r['honest'], r['coordinate']), []).append(r)
            order = {(r['honest'], r['coordinate'], r['steps']): i for i, r in enumerate(rows)}
            settled = [r for group in pool.map(_settle, [(a, k, s, g, threshold, b, comparison) for g in series.values()]) for r in group]
            rows = sorted(settled, key=lambda r: order[(r['honest'], r['coordinate'], r['steps'])])
    finally:
        os.environ.clear(); os.environ.update(env_)
    name = 'dual-certificates.jsonl' if _method(device) == 'free-coordinate' else 'certificates.jsonl'
    with open(output/name, 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')
    config = dict(cusum_threshold=d['cusum']['threshold'], cusum_drift=b)
    setup = dict(schema=SCHEMA, device=device, suffix=suffix, config=config, drift_rule=rule, coarse=coarse_bounds,
                 model_sha256=prof['model_sha256'])
    (output/'setup.json').write_text(json.dumps(setup, indent=2)+'\n')
    envelope = dict(schema=SCHEMA, status='proposals', config=config, horizon_steps=attack_horizon(device),
                    model_sha256=prof['model_sha256'], optimization_problems=len(rows))
    (output/'envelope.json').write_text(json.dumps(envelope, indent=2)+'\n')
    return dict(device=device, drift=b, rule=rule, problems=len(rows), suffix=suffix, horizon=attack_horizon(device))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=__import__('clarity.methods', fromlist=['linear_models']).linear_models(), required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--drift-only', action='store_true', help='print the drift by the rule and stop')
    a = p.parse_args()
    if a.drift_only:
        print(json.dumps(dict(zip(('drift', 'rule'), drift(a.device)))))
    else:
        print(json.dumps(synthesize(a.device, a.output, a.workers)))
