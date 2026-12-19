"""The whole-hold shield decision and safe projection shared by the table shields."""
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class Decision:
    accepted: bool
    action: float | None = None
    action_interval: tuple | None = None
    next_state: tuple | None = None
    projected: bool = False
    reason: str = ""


class PreparedShield:
    """The shield decision over a whole hold: the dimension, input and deadline checks and the
    safe projection. A subclass (clarity.taylor_lookup.adapters.FirstOrderDevice) supplies the
    model, the table lookup (self.lib.device_decide) and the buffers."""

    def decide(self, state, proposal, *, state_box=None, integrate=False,
               deadline_ns=None, epoch=None, expected_epoch=None):
        """Certify every activation state in state_box, then project proposal.

        box=(x0_low,x0_high,x1_low,x1_high). Supply an activation-time enclosure,
        rather than a stale measurement, for a delayed decision. Epoch and
        monotonic deadline gates refuse mismatches and late results. Computation
        never advances the real/simulated state; the caller commits accepted work.
        """
        if epoch != expected_epoch:
            return Decision(False, reason="stale_epoch")
        if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
            return Decision(False, reason="deadline")
        try:
            if len(state) != 2: return Decision(False,reason="invalid_input")
            point = tuple(map(float,state))
            box = tuple(map(float,state_box)) if state_box is not None else (point[0],point[0],point[1],point[1])
            if len(box) != 4: return Decision(False,reason="invalid_input")
            out = self._output()
            proposal = float(proposal)
            rc = self.lib.device_decide(self._array(*box),self._state(*point),proposal,int(integrate),out)
        except (ValueError,TypeError,OverflowError):
            return Decision(False,reason="invalid_input")
        if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
            return Decision(False,reason="deadline")
        if rc:
            return Decision(False,reason="invalid_input" if rc==2 else "numerical_preflight" if rc==3 else "no_certified_action")
        return Decision(True,out[0],(out[1],out[2]),tuple(out[3:5]) if integrate else None,
                        out[0]!=proposal,"projected" if out[0]!=proposal else "pass")


class GuardedDevice:
    """Minimal executable task adapter; refusal terminates without applying input."""
    def __init__(self, shield):
        self.shield = shield
        self.model = shield.model
        self.reset()

    def reset(self, start=None):
        """Start at a SysML start (default: the declared initial state)."""
        if start is not None and not self.model.in_start_groups(start):
            raise ValueError("start outside the SysML start groups")
        self.state = self.model.initial if start is None else tuple(map(float, start))
        self.steps = self.held = 0
        self.completed = self.done = False
        return self.state

    def step(self, proposal, **gates):
        if self.done: raise RuntimeError("Reset the terminated device before stepping")
        decision = self.shield.decide(self.state,proposal,integrate=True,**gates)
        if not decision.accepted:
            self.done = True
            return self.state,float(self.model.weights.safetyRefusalReward),True,{"decision":decision,"completed":self.completed,"refused":True}
        before = self.model.in_band(self.state)
        # The hold is the plant's own SysML step; the shield's preflight
        # endpoint is only its check.
        self.state = self.model.step(self.state, decision.action)
        self.steps += 1
        self.held = self.held+1 if before and self.model.in_band(self.state) else 0
        completed_now = not self.completed and self.held >= math.ceil(self.model.hold/self.model.dt-1e-12)
        self.completed |= completed_now
        self.done = self.completed or self.steps >= round(self.model.horizon/self.model.dt)
        reward = -abs(self.state[self.model.tracked]-self.model.target)/self.model.tracking_scale*self.model.dt/self.model.horizon + self.model.weights.completionReward*int(completed_now)
        return self.state,reward,self.done,{"decision":decision,"completed":self.completed,"refused":False}


def make_device_shield(name,artifact_dir=None,*,backend='taylor-lookup',**kwargs):
    if backend!='taylor-lookup':raise ValueError('the device shield is the Taylor table (taylor-lookup)')
    from clarity.taylor_lookup.adapters import FirstOrderDevice
    return FirstOrderDevice(name,artifact_dir,**kwargs)
