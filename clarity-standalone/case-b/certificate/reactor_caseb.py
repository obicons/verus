"""Reactor Case B runtime: the protected loop the certificate covers,
as tanks_caseb.py for the tanks.

Per hold: the SysML readings (concentration, temperature, second temperature, each
quantize(x, 2p); one may be forged) -> fixed-gain EKF (prediction: 64 first-order
Taylor pieces of the SysML balances under the executed coolant; one gain, the
stationary filter gain at the steady state of the SysML target range's midpoint;
design file section case_b) and joint CUSUM over the three residuals
(g = max(0, g + r'S^-1 r - b), alarm when g > tau; every residual is scored, the
reset hold's included) -> the shield's box is the EKF estimate +- R (R from
the radius stage's file, checked by clarity/verification/ekf_radius.py; rounded outward) -> the
table shield evaluates the box (Taylor safety rows and recovery pieces of every
cell the box touches, within the SysML coolant range and slew limit) -> the
policy's proposal is moved to the nearest admitted coolant -> the SysML plant
executes it. A CUSUM alarm or a shield refusal ends execution.
Usage: python reactor_caseb.py POLICY.npz TARGET [ATTACK]   (ATTACK: C:rate | T1:rate | T2:rate)"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)
import sys, math, time, json
import numpy as np, scipy.linalg as sl

from clarity.cstr.model import ReactorModel
from clarity.cstr.verification import affine_balance
from clarity.cstr.shield import _float_inward
from clarity.taylor_lookup.adapters import FirstOrderReactor

from clarity.design import load as _design
from ekf_caseb import EKFLoop
DESIGN = _design(_MODEL)['case_b']
TAU = DESIGN['cusum']['threshold']
# The sensor map (readings C, T, second T) is the runtime filter's: Loop.H = EKFModel('reactor').H, from the SysML.


class Plant:
    """The SysML balances in binary64 (the runtime predictor's constants), for the attackers'
    searches (the runtime predicts with Loop.filter, clarity/verification/ekf_model.py; this
    predictor agrees with it to the last bits, not always in them)."""
    def __init__(self, m):
        base, cols = affine_balance(m)
        self.base = [float(v) for v in base]; self.cols = [[float(v) for v in c] for c in cols]
        from clarity.cstr.verification import reaction
        self.k0, self.ea = (float(v) for v in reaction(m))
        self.h = float(m.h); self.pieces = int(DESIGN['ekf']['prediction_pieces']); self.hp = self.h/self.pieces
        src = m.source
        from clarity.verification.ekf_model import EKFModel
        E = EKFModel(_MODEL); self.p = np.array(E.p, float); self.steps = np.array(E.steps, float)   # largest error, quantization step

    def f(self, x, u):
        r = self.k0*math.exp(-self.ea/x[1])*x[0]; b, c = self.base, self.cols
        return tuple(b[i]+c[0][i]*x[0]+c[1][i]*x[1]+c[2][i]*u+c[3][i]*r for i in range(2))

    def J(self, x):
        k = self.k0*math.exp(-self.ea/x[1]); mm = k*self.ea/x[1]**2*x[0]; c = self.cols
        return np.array([[c[0][i]+c[3][i]*k, c[1][i]+c[3][i]*mm] for i in range(2)])

    def predict(self, x, u):
        x = (float(x[0]), float(x[1])); hp = self.hp
        for _ in range(self.pieces): f = self.f(x, u); x = (x[0]+hp*f[0], x[1]+hp*f[1])
        return np.array(x)

    def steady(self, C0):
        """The steady state with concentration C0 (concentration balance zero)."""
        k = -(self.base[0]+self.cols[0][0]*C0)/(self.cols[3][0]*C0); return np.array([C0, -self.ea/math.log(k/self.k0)])


def design(P=None, m=None):
    """The EKF gain and inverse residual covariance (clarity/verification/ekf_model.py) and the
    CUSUM drift of the radius file (the radius stage: drift_margin x the proven honest-score bound)."""
    import json
    from clarity.verification.ekf_model import EKFModel
    K, Sinv = EKFModel(_MODEL).design()
    b = float(json.loads(open(casebpaths.radius_file(_MODEL)).read())['drift'])
    return K, Sinv, b


class Loop(EKFLoop):
    """The certified reactor loop (ekf_caseb.EKFLoop): the policy's observation (the training
    coordinates: the concentration reading against the target, the temperature reading and the
    previous coolant within their SysML ranges, the target within its range), the coolant proposal
    within the SysML range and slew, and the SysML completion (the concentration reading in the
    band at both ends of consecutive holds, for the required hold)."""
    model = _MODEL

    def __init__(self, policy_path, radius_file=None):
        super().__init__(policy_path, radius_file or str(casebpaths.radius_file(_MODEL)))
        self.m = ReactorModel(); self.sh = FirstOrderReactor(self.m); self.P = Plant(self.m); self.l = self.m.limits
        if self.meta.get('model_sha256', self.meta.get('model_source_sha256')) not in (None, self.m.source_hash):
            raise ValueError('policy trained on another SysML source')

    def safe(self, x):
        return not self.m.unsafe(x)

    def obs(self, y, prev, target):
        l = self.l; lo, hi = self.m.target_range
        return np.asarray([(y[0]-target)/self.m.task.concentrationScale,
                           (y[1]-(l.state[1][0]+l.state[1][1])/2)/((l.state[1][1]-l.state[1][0])/2),
                           (prev-(l.input[0]+l.input[1])/2)/((l.input[1]-l.input[0])/2),
                           (target-(lo+hi)/2)/((hi-lo)/2)], dtype=np.float32)

    def episode(self, target, attack=None):
        return self.run(target, attack=attack)

    def start(self, target):
        self.target = float(target); self.held = 0

    def propose(self, values, step, owner):
        l = self.l; prev = float(owner._held_input)
        action, _, _ = self.engine.forward(self.obs(values, prev, self.target)[None])
        self._last_proposal = min(l.input[1], max(l.input[0], prev+l.slew*math.tanh(float(action[0, 0]))))
        return self._last_proposal

    def completed(self, before, after, holds):
        tol = float(self.m.task.tolerance)
        self.held = self.held+1 if abs(before[0]-self.target) <= tol and abs(after[0]-self.target) <= tol else 0
        return self.held*self.m.h >= float(self.m.task.requiredHoldSeconds)-1e-9


def attack_from(spec):
    if not spec: return None
    kind, rate = spec.split(':'); j = {'C': 0, 'T1': 1, 'T2': 2}[kind]; rate = float(rate)
    return lambda k, x, y: [v+(rate*(k+1) if n == j else 0) for n, v in enumerate(y)]


if __name__ == '__main__':
    loop = Loop(sys.argv[1]); target = float(sys.argv[2]); attack = attack_from(sys.argv[3] if len(sys.argv) > 3 else None)
    t0 = time.time(); print('design: K', np.round(loop.K, 5).tolist(), 'b', round(loop.b, 3), 'R', loop.R.tolist(), flush=True)
    r = loop.episode(target, attack); inside = all(b[0] <= x[0] <= b[1] and b[2] <= x[1] <= b[3] for x, b in loop.trace)
    print(r, 'box contains the true state:', inside, f'({time.time()-t0:.0f}s)', flush=True)
