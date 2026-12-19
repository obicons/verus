"""The initial error bound in the form the support witnesses use, derived exactly.

Designated input (design file, case_b.initial_error_bound): e0 = |x(0) - xhat(0)| <= eps, coordinatewise. xhat(0) is the KF's
estimate of the time-0 state BEFORE it consumes the time-0 packet. With the
SysML 1-step sensor delay, that packet reaches the first decision and may
already be attacked.

The support witnesses start from a posterior at the epoch before the first attacked
packet, then predict and correct. We take that epoch to be -1:
- Truth: x(-1) is the true state one hold before the start, under the
  SysML held input u0 (the backward flow; enclosed in episode_hold.py).
- Estimate: xhat(-1) = A^-1 (xhat(0) - B u0 - c), with A, B, c the KF's
  prediction. Then the KF's own prediction from xhat(-1) is exactly xhat(0).
- e(0) = A e(-1) + d, where d is the model defect of that hold, |d| <= w (the
  witnesses' own per-step bound). So |e(-1)| <= |A^-1| (eps + w), entrywise.
This bound comes from the designated input and the SysML-extracted KF matrices
only. It is the witnesses' start error. The episode
itself has no epoch -1: it is an algebraic start for the recurrence.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import json
from pathlib import Path
from episode_source import require


def inverse(a):
    n = len(a)
    m = [list(row)+[Q(i == j) for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        pivot = m[c][c]
        m[c] = [v/pivot for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x-f*y for x, y in zip(m[r], m[c])]
    return [row[n:] for row in m]


def derive(profile, eps_kf):
    """eps_kf: the time-0 initial error bound in KF coordinates."""
    # The runtime and the witnesses both use profile['A'] for prediction.
    a = [[Q(v) for v in row] for row in profile['A']]
    ai = inverse(a)
    require(all(sum(ai[i][k]*a[k][j] for k in range(len(a))) == Q(i == j) for i in range(len(a)) for j in range(len(a))),
            'KF transition inverse check failed')
    eps = list(map(Q, eps_kf))
    # The fictitious hold from -1 to 0 has the witnesses' own per-step model
    # defect, at most w (the backward state stays in the source domain).
    w = list(map(Q, profile['w']))
    bound = [sum(abs(v)*(e+d) for v, e, d in zip(row, eps, w)) for row in ai]
    return dict(user_time0_error=list(map(str, eps)), A_inverse=[list(map(str, r)) for r in ai],
                epoch_minus_one_error=list(map(str, bound)))


