"""Pendulum: the tightest shield radius for each CUSUM threshold tau (drift fixed): per shield
coordinate, the exact optimum of the stealthy attack on the decision-time KF error, maximized over
the truthful reading (one truthful, three forged), both signs and attack lengths N; the truthful
reading's rounding is free within its bound, as in the certificate. Not a certificate."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import json, sys, time, os
from pathlib import Path
import argparse as _argparse
_ap = _argparse.ArgumentParser(description=__doc__)
_ap.add_argument('--certificate', type=Path, required=True, help='the run\'s pendulum certificate (episode-pendulum-<tag>)')
_ap.add_argument('--sweep', type=Path, default=casebpaths.RUNS/'tau-sweep', help='the threshold-sweep run folder')
_ap.add_argument('--spec', type=Path, help='the attack specification (default: case-b/attacks/attack-spec.json)')
_a = _ap.parse_args()
import numpy as np
from fractions import Fraction as F
from attack_program import CusumAttackProgram
import attack_spec
_spec = attack_spec.load(_a.spec or attack_spec.PATH); _sw = _spec['sweeps']['pendulum_tau']
TAUS = _sw['taus']                 # the swept thresholds
LENGTHS = _sw['attack_lengths']    # the attack lengths N the optimum is taken over
FLOOR = _sw['program_tau_floor']   # the CUSUM program's threshold at least this
prof = json.load(open(_a.certificate/'envelope/setup.json'))['profile']
env = json.load(open(_a.certificate/'envelope/envelope.json'))
f = lambda m: np.array([[float(F(v)) for v in r] for r in m])
A, K, S = f(prof['A']), f(prof['K']), f(prof['S']); n, m = A.shape[0], K.shape[1]; C = np.eye(n)[:m]
b = float(F(prof['config']['cusum_drift'])); meas = [float(F(v)) for v in prof['measurement']]
idx = prof['construction']['bounds']['shield_region']['indices']
out = dict(drift=b, certified_radius=env['radius'], indices=idx, taus={})
t0 = time.time()
for tau in TAUS:
    radius = []
    for c in idx:
        best = 0.
        for h in range(m):
            forged = [i for i in range(m) if i != h]
            for N in LENGTHS:
                p = CusumAttackProgram(A, K, C, S, forged, N, max(tau, FLOOR), b, rounding=meas)
                v, _ = p.solve(np.zeros(n), np.zeros(m), np.full(N, b), 0., c, 1)
                if v is None: print('fail', tau, c, h, N, p.status); continue
                best = max(best, v)
        radius.append(best)
    out['taus'][str(tau)] = radius
    print(tau, [round(r, 5) for r in radius], '%.0fs' % (time.time()-t0), flush=True)
_a.sweep.mkdir(parents=True, exist_ok=True); json.dump(out, open(_a.sweep/'radius-by-tau.json', 'w'), indent=1)
print('certified radius (tau 0):', env['radius'])
