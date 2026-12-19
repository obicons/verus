"""The sensor-attack runtime of the EKF models (the coupled tanks, the exothermic reactor), built
like the linear models' runtime (kf_checked_runtime.py) so that the same nuXmv control-flow proof
covers it (case-b/proof/case_b_proof/runtime_order.py, on this file's source):

Reading timing (clarity.verification.linear_spec.measurement_delay, from the SysML execution order):
the readings at decision k measure the state at decision k - 1 (one hold), as the linear runtime's
SourceModelIO delivers them (kf_checked_runtime.py). The filter estimates the state the reading
measured and predicts it over the hold already executed (Larsen, Andersen, Ravn and Poulsen,
IEEE CDC 1998): x_{k-1} = Phi(x_{k-2}, u_{k-2}) + K (y_k - H Phi(x_{k-2}, u_{k-2})), the first
reading (of the SysML start, before the reset hold) corrected against the start itself; the box of
decision k is centred at Phi(x_{k-1}, u_{k-1}) with the half-widths R_box = |A| R + |mu| of the
radius file (ekf_radius.box_radius: the one-hold enclosures of the window programs).

ProtectedExecution.step observes the reading packet (the EKF prediction from the input held since
the estimate's epoch, the residual's CUSUM score and alarm, the correction), the dispatch gate
accepts the observation, the selector chooses an input for the box "Phi(estimate, held input) +- R_box",
and _commit checks the selector's facts,
the gate's certification and the execute authorization before SourceModelIO.commit advances the
plant once, after checking the owner and the actuator's identity. Any failure halts execution.

The filter (ekf_model.py) and the plant are generated from the SysML; the gain, the residual
covariance, the drift and the threshold come from the EKF design; the radius R is the radius
stage's file. Every CUSUM score is exact (rational arithmetic on the binary64 residual); the
prediction and the correction are checked against an interval evaluation of the same map and
rejected when their rounding exceeds the arithmetic budget the radius certificate assumes."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from dataclasses import dataclass
import json
import math
from fractions import Fraction

import numpy as np
from fastq import Q  # GMP exact rationals
from flint import arb, ctx

from .kf_protocol import DispatchGate, action_token, transition, INPUT_TYPES




def arithmetic_budget(model):
    """The absolute bound on the binary64 rounding of one prediction or correction
    (sysml-models/uniform/Rounding-margins.json, arithmetic_budget), exact."""
    from clarity.design import margins
    return Fraction(margins(model)['arithmetic_budget'])

class Rejected(RuntimeError):
    pass


@dataclass(frozen=True)
class SensorPacket:
    epoch: int
    values: tuple


def fq(v):
    return Q(float(v))


class EKFBundle:
    """The certified estimator: the EKF design and the radius file of the radius stage."""
    def __init__(self, model, radius_file):
        from .ekf_model import EKFModel
        self.device = model; self.filter = EKFModel(model)
        self.K, self.Sinv = self.filter.design()
        self.threshold = self.filter.threshold
        self.envelope = json.loads(open(radius_file).read()); self.radius = np.array(self.envelope['radius'], float)
        if not self.envelope.get('closed'):
            raise ValueError('the radius file is not a closed certificate')
        self.drift = float(self.envelope['drift'])   # drift_margin x the proven honest-score bound (ekf_radius.py)
        if 'box_radius' not in self.envelope:
            raise ValueError('the radius file has no box half-widths (R_box) for the delayed readings')
        self.box_radius = np.array(self.envelope['box_radius'], float)   # |A| R + |mu|, rounded outward (ekf_radius.box_radius)
        self.delay = reading_delay(self.filter)
        self.horizon = int(round(float(self.filter.u.value('controller::episodeDeadlineSeconds'))/self.filter.h))+1
        self.binding = (self.filter.u.source_hash, json.dumps(self.envelope['radius']))


def reading_delay(filt):
    """Holds between the state a reading measures and the decision that reads it, from the SysML
    execution order (linear_spec.measurement_delay); the runtime implements one hold."""
    from .linear_spec import measurement_delay
    d = measurement_delay(filt.u)
    if d != 1:
        raise ValueError(f'{filt.model}: reading delay of {d} holds (the EKF runtime implements one)')
    return d


class Plant:
    """The SysML plant: one #ContinuousHold step of the SysML simulator per hold."""
    def __init__(self, filt, state):
        self.filter = filt; self.state = tuple(map(float, state)); self.commits = 0

    def read(self):
        return self.state

    def advance(self, held_input):
        self.state = tuple(self.filter.u.step(self.state, held_input)); self.commits += 1
        return self.state


class SourceModelIO:
    """The SysML plant, sensor and actuator for the protected execution."""
    def __init__(self, bundle, initial_state=None, *, previous_input=None):
        f = bundle.filter; self.device = bundle.device; self.filter = f; self.model = f.u
        from clarity.initialization.sysml_teacher import facts
        self.bounds = facts(f.model)['input_bounds']
        declared = tuple(float(f.u.initial(k)) for k in f.keys)
        self.initial_state = declared if initial_state is None else tuple(map(float, initial_state))
        # the declared executed input before the first decision (the SysML actuator's initial value)
        self.previous_input = float(f.u.initial(f.u.executed_input_key)) if previous_input is None else float(previous_input)
        self._plant = Plant(f, self.initial_state); self.commits = 0; self._owner = None
        # The plant's states and executed inputs per epoch (epoch n: after n holds, the reset hold the
        # first), as the linear SourceModelIO._samples: the packet after commit n reads the state at
        # epoch n - delay; before the reset hold, and after it, the reading of the start state.
        self.delay = bundle.delay; self._states = {0: self.initial_state}; self._inputs = {}
        self._packet = self._reading(0)

    def _reading(self, epoch):
        """The SysML sensor's readings of the state at epoch (ekf_model.reading: quantize, with the
        reactor's calibration offsets)."""
        return SensorPacket(epoch, tuple(map(float, self.filter.reading(self._states[epoch]))))

    def input_at(self, epoch):
        """The input held from epoch to epoch + 1."""
        if epoch not in self._inputs:
            raise Rejected('source input history does not contain the epoch')
        return self._inputs[epoch]

    @property
    def packet(self):
        return self._packet

    def bind(self, owner):
        if self._owner is not None:
            raise Rejected('source I/O is already owned')
        self._owner = owner

    def preview(self, action):
        """The input the SysML actuator executes for the command: the command itself, within the
        SysML input range and slew limit; anything else is not executed."""
        action = float(action); b = self.bounds
        if not math.isfinite(action):
            raise Rejected('finite action required')
        if (b['low'] is not None and action < b['low']) or (b['high'] is not None and action > b['high']) or \
                (b['slew'] is not None and abs(action-self.previous_input) > b['slew']):
            raise Rejected('command outside the SysML input range or slew limit')
        return action

    def commit(self, owner, action, expected):
        if owner is not self._owner:
            raise Rejected('source commit owner mismatch')
        executed = self.preview(action)
        if action_token(executed) != action_token(expected):
            raise Rejected('source actuator changed the checked command')
        after = self._plant.advance(expected)
        self._inputs[self.commits] = expected; self.commits += 1; self._states[self.commits] = after; self.previous_input = expected
        self._packet = self._reading(max(0, self.commits-self.delay))
        self._forget(self._packet.epoch)
        return expected

    def _forget(self, epoch):
        """Drop the states before the packet's epoch and the inputs before the one the next
        observation reads (the observation and the box read the inputs at epoch - 1 and epoch)."""
        for e in [e for e in self._states if e < epoch]:
            del self._states[e]
        for e in [e for e in self._inputs if e < epoch-1]:
            del self._inputs[e]

    def audit_state(self):
        return self._plant.read()


class CheckedSelector:
    """The table shield on the box "centre +- R_box" (centre: the estimate of the measured state
    predicted over the executed hold): the inputs the table admits for every state in the box
    (Taylor safety rows and recovery pieces of every cell the box touches)."""
    def __init__(self, bundle, model):
        self.bundle = bundle; self.device = bundle.device; self.R = bundle.box_radius
        self.band = None   # the reactor: the reaction-invariant band of the decision (clarity/cstr/invariant_band.py)
        from clarity.taylor_lookup.adapters import FirstOrderDevice, FirstOrderReactor
        if _method(self.device) == 'exp-inverse':
            from clarity.cstr.model import ReactorModel
            self.shield = FirstOrderReactor(ReactorModel())
        else:
            self.shield = FirstOrderDevice(self.device)

    def box(self, center):
        d = lambda v: math.nextafter(v, -math.inf); u = lambda v: math.nextafter(v, math.inf)
        out = []
        for c, r in zip(center, self.R):
            out += [d(c-r), u(c+r)]
        return tuple(out)

    def admitted(self, center, previous):
        """The admitted input intervals for the box around center."""
        from clarity.cstr.shield import _float_inward
        box = self.box(center); mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(len(center)))
        if _method(self.device) == 'exp-inverse':
            out = []
            for lo, hi in self.shield.pieces(mid, previous, state_box=(max(box[0], 0.0), *box[1:]), band=self.band):
                flo, fhi = _float_inward(lo, lower=True), _float_inward(hi, lower=False)
                if flo <= fhi:
                    out.append((flo, fhi))
            return out
        return None

    def action(self, proposal, center, previous, epoch, *, radius=None):
        proposal = float(proposal)
        if _method(self.device) == 'exp-inverse':
            best = None
            for lo, hi in self.admitted(center, previous):
                u = min(max(proposal, lo), hi)
                if best is None or abs(u-proposal) < abs(best-proposal):
                    best = u
            if best is None:
                raise Rejected('the table admits no input for the box')
            return best
        box = self.box(center); mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(len(center))); out = [0.0]*5
        if self.shield._decide_native(box, mid, proposal, False, out):
            raise Rejected('the table admits no input for the box')
        return out[0]

    def facts(self, center, executed, previous, epoch, *, radius=None):
        """(endpoint, actuator, whole-hold): the executed input is admitted by the table for every
        state in the box (the recovery pieces and the whole-hold safety rows), within the input range."""
        executed = float(executed)
        if _method(self.device) == 'exp-inverse':
            admitted = any(lo <= executed <= hi for lo, hi in self.admitted(center, previous))
        else:
            box = self.box(center); mid = tuple((box[2*i]+box[2*i+1])/2 for i in range(len(center))); out = [0.0]*5
            admitted = not self.shield._decide_native(box, mid, executed, False, out) and out[0] == executed
        return bool(admitted), True, bool(admitted)


class ProtectedExecution:
    """Own the filter, the detector, the decision evidence and the source commit."""
    def __new__(cls, bundle, io, controller=None, *, native=None):
        # The native decision (clarity/native_step/ekf_native.py), generated from the same records,
        # unless CLARITY_NATIVE_STEP=0 or native=False; this class stays the reference path.
        if cls is ProtectedExecution:
            from clarity.native_step.ekf_native import native_class
            cls = native_class(bundle, io, native) or cls
        return object.__new__(cls)

    def __init__(self, bundle, io, controller=None, *, native=None):
        if type(io) is not SourceModelIO or io.device != bundle.device:
            raise ValueError('bound source I/O required')
        self.bundle = bundle; self.io = io; self.device = bundle.device; self.filter = bundle.filter
        # the absolute bound on the binary64 rounding of one prediction or correction (design file)
        self.arithmetic_budget = float(arithmetic_budget(bundle.device))
        self._owner = object(); io.bind(self._owner)
        self.binding = bundle.binding; self.gate = DispatchGate(bundle.horizon, self.binding, bundle_verified=True)
        self.selector = CheckedSelector(bundle, io.model); self.controller = controller
        self.band = None
        if _method(self.device) == 'exp-inverse':   # the reaction-invariant band, one observer per temperature reading
            from clarity.design import load as _design
            self._band_start = (io.initial_state, _design(self.device)['case_b']['initial_error_bound'])
        self.cusum = Q(0); self.alarm = False; self.initialized = False
        self.k = bundle.K; self.sinv = [[fq(v) for v in row] for row in bundle.Sinv]
        self.drift = fq(bundle.drift); self.threshold = fq(bundle.threshold)
        # The estimator starts at the declared SysML start (within the initial error bound): the prior
        # of the first reading, which measures the start (epoch 0).
        self.estimate = np.array(io.initial_state, float)
        self._packet_epoch = -1; self._held_input = io.previous_input; self._observer_input = io.previous_input
        self.statistics = dict(dispatches=0, interventions=0, refusals=0, maximum_cusum=0.0, numerical_checks=0)

    def _proposal(self, packet):
        if self.controller is None:
            return float(self._held_input)
        return float(self.controller(packet.values, self))

    def _checked_prediction(self, estimate, executed):
        """The binary64 prediction and its interval enclosure from the same binary64 inputs."""
        point = self.filter.predict(estimate, executed)
        ctx.prec = 128
        x = [arb(float(v)) for v in estimate]; u = arb(float(executed)); hp = arb(self.filter.hp)
        for _ in range(self.filter.pieces):
            vals = dict(zip(self.filter.keys, x)); vals[self.filter.input] = u
            rates = [interval_eval(f, vals) for f in self.filter.forms]
            x = [a+hp*r for a, r in zip(x, rates)]
        error = max(abs(float(p)-float(v.mid()))+float(v.rad()) for p, v in zip(point, x))
        if not error <= self.arithmetic_budget:
            raise Rejected('prediction arithmetic enclosure exceeded')
        return point

    def _observe(self, packet, *, protected=True):
        if packet.epoch != self._packet_epoch+1:
            raise Rejected('stale or skipped source packet')
        if len(packet.values) != self.filter.m or not all(math.isfinite(float(v)) for v in packet.values):
            raise Rejected('invalid source packet')
        # The prior of the measured state: the start for the first reading, else the estimate one epoch
        # older predicted over the input held since then.
        prediction = np.array(self.estimate, float) if packet.epoch == 0 else \
            self._checked_prediction(self.estimate, self.io.input_at(packet.epoch-1))
        residual = [fq(y)-fq(v) for y, v in zip(packet.values, self.filter.H@prediction)]
        energy = sum(a*b for a, b in zip(residual, [sum(s*r for s, r in zip(row, residual)) for row in self.sinv]))
        self.innovation_energy = energy
        updated = max(Q(0), self.cusum+energy-self.drift); self.cusum = updated
        self.statistics['maximum_cusum'] = max(self.statistics['maximum_cusum'], float(updated))
        if updated > self.threshold:
            self.alarm = True
            raise Rejected('CUSUM alarm')
        r = np.array([float(v) for v in residual]); point = prediction+self.k@r
        exact = [fq(p)+sum(fq(k)*v for k, v in zip(row, residual)) for p, row in zip(prediction, self.k)]
        if any(abs(fq(v)-e) > fq(self.arithmetic_budget) for v, e in zip(point, exact)):
            raise Rejected('correction arithmetic enclosure exceeded')
        self.estimate = point; self._packet_epoch = packet.epoch; self.statistics['numerical_checks'] += 1
        return self.k

    def _center(self):
        """The box centre: the estimate of the measured state predicted over the hold executed since."""
        return tuple(map(float, self._checked_prediction(self.estimate, self.io.input_at(self._packet_epoch))))

    def _commit(self, action, center, epoch, *, radius=None, protected=True, packet=None):
        actual = self.io.preview(action); facts = self.selector.facts(center, actual, self._held_input, epoch)
        if not all(facts):
            raise Rejected('source endpoint, actuator or whole-interval check failed')
        if protected:
            if not self.gate.certify(binding=self.binding, estimate_epoch=epoch, action=action, shield_ok=True, endpoint_ok=facts[0], actuator_ok=facts[1], enclosure_ok=facts[2]):
                raise Rejected('source evidence rejected')
            evidence = {name: (False if kind == 'boolean' else 0) for name, kind in INPUT_TYPES.items()}
            evidence.update(binding_ok=True, action_finite=True, dispatch_epoch=epoch, delivered_action=action_token(action))
            after, authorized = transition(self.gate.state, 'execute', evidence, self.gate.horizon)
            if not authorized:
                raise Rejected('commit authorization failed')
        delivered = self.io.commit(self._owner, action, actual)
        if action_token(delivered) != action_token(actual):
            raise Rejected('executed input identity failed')
        self._observer_input = self.io.input_at(self.io.packet.epoch-1); self._held_input = delivered   # the input of the hold the next reading closes (its prior's input), as the native decision
        if protected:
            self.gate.state = after
        return delivered

    def initialize(self):
        """The SysML reset hold: the declared initial input, before any decision. The first decision's
        reading is of the start state (before the reset hold), the first one the protected steps
        observe and score; the band observers start at the start and carry each reading over its hold."""
        if self.initialized or self.io.commits or self.gate.state['phase'] != 'uninitialized':
            raise Rejected('fresh trusted source reset required')
        held = self.io.previous_input
        self.io.commit(self._owner, held, self.io.preview(held))
        if _method(self.device) == 'exp-inverse':
            from clarity.cstr.invariant_band import Band
            start, eps = self._band_start; self.band = Band(self.filter, start, held, eps, reset_hold=False)
        if not self.gate.initialize(binding=self.binding, initialization_ok=True):
            raise Rejected('verified initialization rejected')
        self.initialized = True
        return self

    def step(self, proposal=None, *, attack=None):
        try:
            if not self.initialized:
                raise Rejected('initialization is required')
            if self.gate.state['phase'] != 'idle':
                raise Rejected('protected execution is stopped')
            packet = self.io.packet
            if attack is not None:
                values = tuple(map(float, attack(packet.values, self.gate.state['step']+1, self)))
                packet = SensorPacket(packet.epoch, values)
            self._observe(packet, protected=True)
            if self.band is not None:   # each temperature reading measures z at the reading's epoch: carried over the executed hold
                self.band.observe(packet.values); self.band.advance(self._held_input); self.selector.band = self.band.current()
            epoch = self.gate.state['step']+1
            if not self.gate.observe(binding=self.binding, packet_epoch=epoch, alarm=self.alarm):
                raise Rejected('accepted observation rejected')
            center = self._center(); proposal = self._proposal(packet) if proposal is None else float(proposal)
            action = self.selector.action(proposal, center, self._held_input, epoch)
            delivered = self._commit(action, center, epoch, packet=packet)
            self.statistics['dispatches'] += 1; self.statistics['interventions'] += int(abs(action-proposal) > 1e-7)
            return dict(epoch=epoch, action=action, executed=delivered, estimate=tuple(map(float, self.estimate)), center=center, cusum=float(self.cusum))
        except Exception:
            self.gate.state['phase'] = 'halted'; self.statistics['refusals'] += 1
            raise


def interval_eval(form, values):
    """A float form (ekf_model.float_form) over arb values: an enclosure of the same expression
    with the same binary64 coefficients."""
    total = arb(0)
    for monomial, c in form:
        term = arb(c)
        for atom, k in monomial:
            if atom[0] == 'var':
                v = values[atom[1]]
            elif atom[0] == 'const':
                v = arb.pi()
            else:
                from .ekf_model import float_form
                a = interval_eval(float_form(atom[2]), values)
                if atom[1] == 'exp':
                    v = a.exp()
                else:   # the predictor clamps a square-root argument at 0
                    v = arb(0) if float(a.upper()) <= 0 else (a.sqrt() if float(a.lower()) >= 0 else arb(0).union(arb(a.upper()).sqrt()))
            term = term*(v**k)
        total = total+term
    return total
