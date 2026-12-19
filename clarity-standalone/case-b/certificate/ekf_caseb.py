"""The protected loop of an EKF model (the coupled tanks, the exothermic reactor) for its
certificate's evidence runs and its honest runs: one SysML episode through
the runtime of clarity/verification/ekf_runtime.py (the reset hold, then one protected step per
decision until an alarm, a refusal, the SysML completion or the deadline). A model's subclass
gives the policy's observation coordinates and the SysML completion rule."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import math
import numpy as np

from clarity.verification.ekf_runtime import EKFBundle, SourceModelIO, ProtectedExecution, CheckedSelector, Rejected


def warm_system(bundle, initial_state=None):
    """Start-up: a throwaway certified system with its own plant (proposing the held input),
    initialized. Nothing of it is kept; the real episode's runtime, plant and controller are separate."""
    io = SourceModelIO(bundle, initial_state)
    pe = ProtectedExecution(bundle, io, controller=lambda values, owner: float(owner._held_input))
    pe._warm = True; pe.initialize()
    return pe


def warm_steps(pe, decisions=3):
    """The throwaway system's decisions, so the first real decision runs specialized Python bytecode
    and warm native code and tables."""
    for _ in range(decisions):
        try:
            pe.step()
        except Rejected:
            break


def warm_up(bundle, initial_state=None, decisions=3):
    warm_steps(warm_system(bundle, initial_state), decisions)


class EKFLoop:
    model = None

    def __init__(self, policy_path, radius_file=None):
        from clarity.numpy_backend.faithful import FaithfulPPO
        self.bundle = EKFBundle(self.model, radius_file or str(casebpaths.radius_file(self.model)))
        self.filter = self.bundle.filter
        self.K, self.Sinv, self.b, self.R = self.bundle.K, self.bundle.Sinv, self.bundle.drift, self.bundle.radius
        self.H = self.filter.H
        self.engine, self.meta = FaithfulPPO.load(policy_path)
        self.selector = CheckedSelector(self.bundle, None)
        self.max_steps = self.bundle.horizon-1

    # the runtime's arithmetic, for the attackers' searches. The runtime's order (ekf_runtime.py): the
    # reading at decision k measures the state at k - 1; the estimate is of that state; the shield's box
    # is centred at the estimate predicted over the hold executed since (centre), with half-widths R_box.
    def predict(self, x, u):
        return self.filter.predict(x, u)

    def centre(self, xh, u):
        """The box centre: the estimate of the measured state predicted over the executed hold (input u)."""
        return self.filter.predict(xh, u)

    def box(self, centre):
        """The shield's box around centre (half-widths R_box, rounded outward as the runtime)."""
        return self.selector.box(tuple(map(float, centre)))

    def reading(self, x, k, attack):
        y = self.filter.reading(x)
        return np.array(attack(k, x, y) if attack else y)

    def update(self, xh, u, y, g, first=False):
        """The EKF and CUSUM update for reading y. Its prior is the estimate predicted over u, the input of
        the hold the reading closes; for the first reading (of the start state) the start estimate itself."""
        xp = np.asarray(xh, float) if first else self.predict(xh, u); r = np.asarray(y, float)-self.H@xp
        g = max(0.0, g+float(r@self.Sinv@r)-self.b); self.gmax = max(getattr(self, 'gmax', 0.0), g)
        return xp+self.K@r, g

    # the model's policy and completion (subclasses)
    def start(self, *args):
        pass

    def propose(self, values, step, owner):
        raise NotImplementedError

    def completed(self, before, after, step):
        raise NotImplementedError

    def run(self, *args, attack=None, initial_state=None):
        """One SysML episode from the SysML start (or an allowed start): the reset hold, then per
        decision the packet the SysML delivers (the readings of the state one hold before, which an
        attack may forge), the SysML completion on it, and one protected step. The trace pairs the
        true state at each decision with the box the shield used (centre +- R_box)."""
        self.start(*args); self.trace = []; self.gmax = 0.0; self.decisions = []
        warm = warm_system(self.bundle, initial_state); warm_steps(warm)   # start-up: a throwaway system's decisions before the episode is built
        io = SourceModelIO(self.bundle, initial_state); step = [0]
        pe = ProtectedExecution(self.bundle, io, controller=lambda values, owner: self.propose(values, step[0], owner))
        pe.initialize()
        from episode_runtime import warm_network
        warm_network(self)   # start-up: the network's first pass, not between the first decision's two native calls
        warm_steps(warm, 1)  # and one more last before the first decision, after the episode's construction and reset hold
                             # (measured: this order gives the smallest first-decision excess of the orders tried)
        out = dict(outcome='deadline', holds=self.max_steps, unsafe=0, overrides=0)
        y_before = None
        for k in range(1, self.max_steps+2):
            x = np.array(io.audit_state())
            y = tuple(map(float, attack(k-1, x, np.array(io.packet.values)) if attack else io.packet.values))
            if k > 1 and self.completed(y_before, y, k-1):
                return dict(out, outcome='completed', holds=k-1, maximum_cusum=pe.statistics['maximum_cusum'])
            if k > self.max_steps:
                break
            step[0] = k-1
            previous = float(pe._held_input)
            try:
                r = pe.step(attack=lambda values, epoch, owner: y)
            except Rejected as e:
                alarm = 'alarm' in str(e)
                return dict(out, outcome='alarm' if alarm else 'refusal', holds=k-1, maximum_cusum=pe.statistics['maximum_cusum'], reason=str(e))
            self.trace.append((tuple(x), self.box(r['center'])))
            self.decisions.append(dict(state=tuple(map(float, x)), center=tuple(r['center']), previous=previous, action=float(r['action']),
                                       band=getattr(pe.selector, 'band', None)))   # for the reactor band check
            out['unsafe'] += int(not self.safe(io.audit_state())); out['overrides'] += int(r['action'] != self._last_proposal)
            y_before = y
        return dict(out, maximum_cusum=pe.statistics['maximum_cusum'])
