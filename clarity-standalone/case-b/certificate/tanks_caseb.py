"""Tanks Case B runtime: the protected loop the certificate covers,
as reactor_caseb.py for the reactor.

Per hold: SysML readings (quantize(L, 2p); one level may be forged) -> fixed-gain
EKF (clarity/verification/ekf_model.py: prediction by the SysML rates' pieces; gain:
the stationary filter gain at the SysML target level; design file, section case_b)
and joint CUSUM (g = max(0, g + r'S^-1 r - b), alarm when g > tau; b by the drift rule;
every residual is scored, the reset hold's included) -> the shield's box is the EKF
estimate +- R (R from the radius stage's file, checked by
clarity/verification/ekf_radius.py; rounded outward) -> the table shield evaluates the box
(Taylor safety rows and recovery pieces of every cell the box touches, within
the SysML input range) -> the policy's proposal is moved to the nearest admitted voltage ->
the SysML plant executes it.
A CUSUM alarm or a shield refusal ends execution.
The episode runs on the runtime of clarity/verification/ekf_runtime.py (ekf_caseb.EKFLoop).
Usage: python tanks_caseb.py POLICY.npz [ATTACK]"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)
import sys, math, time, json
import numpy as np, scipy.linalg as sl

from clarity.prepared_devices.models import DeviceModel
from clarity.prepared_devices.tanks_plant import TanksPlant
from clarity.taylor_lookup.adapters import FirstOrderDevice

from clarity.design import load as _design
from ekf_caseb import EKFLoop
DESIGN = _design(_MODEL)['case_b']   # the EKF and CUSUM design (sysml-models/uniform/tanks/design.json, section case_b)
TAU = DESIGN['cusum']['threshold']


def design(P=None, target=None):
    """The EKF gain and inverse residual covariance (clarity/verification/ekf_model.py) and the
    CUSUM drift of the radius file (the radius stage: drift_margin x the proven honest-score bound)."""
    import json
    from clarity.verification.ekf_model import EKFModel
    K, Sinv = EKFModel(_MODEL).design()
    b = float(json.loads(open(casebpaths.radius_file(_MODEL)).read())['drift'])
    return K, Sinv, b


class Loop(EKFLoop):
    """The certified tanks loop (ekf_caseb.EKFLoop): the policy's observation (the training
    coordinates: the tank-1 and tank-2 readings scaled to the safety bounds and the target, the
    completion dwell and the episode time) and the SysML completion (the tank-2 reading in the
    band for the required hold)."""
    model = _MODEL

    def __init__(self, policy_path, radius_file=None):
        super().__init__(policy_path, radius_file or str(casebpaths.radius_file(_MODEL)))
        self.sh = FirstOrderDevice(_MODEL); self.m = self.sh.model; self.P = TanksPlant(self.m); self.p = float(self.P.p[0])

    def safe(self, x):
        return self.m.safe(x)

    def obs(self, y, held, steps):
        m = self.m; a, b, c, d = m.bounds
        return np.asarray([(y[0]-(a+b)/2)/((b-a)/2), (y[1]-m.target)/(d-c), min(1., held*m.dt/m.hold), min(1., steps*m.dt/m.horizon)], dtype=np.float32)

    def start(self):
        self.held_view = 0

    def episode(self, attack=None):
        return self.run(attack=attack)

    def propose(self, values, step, owner):
        lo, hi = self.m.action_bounds
        action, _, _ = self.engine.forward(self.obs(values, self.held_view, step)[None])
        self._last_proposal = (lo+hi)/2+(hi-lo)/2*math.tanh(float(action[0, 0])); return self._last_proposal

    def completed(self, before, after, holds):
        self.held_view = self.held_view+1 if abs(after[1]-self.m.target) <= self.m.tolerance else 0
        return self.held_view*self.m.dt >= self.m.hold-1e-12


if __name__ == '__main__':
    loop = Loop(sys.argv[1]); attack = None
    if len(sys.argv) > 2:
        kind, rate = sys.argv[2].split(':'); j = {'L1': 0, 'L2': 1}[kind]; rate = float(rate)
        attack = lambda k, x, y: [v+(rate*k if n == j else 0) for n, v in enumerate(y)]
    t0 = time.time(); print('design: K', np.round(loop.K, 5).tolist(), 'b', round(loop.b, 3), flush=True)
    print(loop.episode(attack=attack), f'({time.time()-t0:.0f}s)', flush=True)
