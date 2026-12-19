"""Optimal multistep sensor attacker (2026-11-16). Goal: an unsafe executed hold.

Full knowledge: plant, KF, detector, shield, controller and the true state. It
forges a set of readings (one up to all but one); the rest are truthful. The
shield is safe for every state in its box, so an unsafe hold needs the
predicted-state error to grow toward a safety limit. Every `replan` decisions
it solves attack_program.AttackProgram to a fixed target decision (H ahead,
where the exact optimum saturates; the horizon shrinks toward it, then a new
target): maximize the error in the chosen safety coordinate at the target,
with the exact current residual and CUSUM state. The next
step's budget keeps room for the worst truthful rounding, so the executed step
is always hideable; an executed step that would still alarm is moved toward
the detector-minimizing injection. If the forged packet would report SysML
completion (which ends the episode), a forged reading is moved just out of the
completion band when the detector allows. Evidence only, not the proof.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import numpy as np
from fastq import Q
from attack_program import AttackProgram


class OptimalAttack:
    def __init__(self, owner, spec):
        kf = owner.profile['construction']['kf']
        self.A = np.array(owner.af, float)
        self.K = np.array([[float(v) for v in row] for row in owner.k])
        self.S = np.array([[float(v) for v in row] for row in owner.s])
        self.C = np.array([[float(Q(v)) for v in row] for row in kf['C']])
        m = self.C.shape[0]
        self.channels = list(spec['channels'])
        if not 1 <= len(self.channels) < m or not set(self.channels) <= set(range(m)):
            raise ValueError('forge between one and all but one reading')
        self.sign, self.coordinate = spec['sign'], spec['coordinate']
        self.H, self.replan, self.holdoff = spec['horizon'], spec.get('replan', 1), spec.get('holdoff', True)
        cfg = owner.profile['config']
        self.drift, self.threshold = float(cfg['cusum_drift']), float(cfg['cusum_threshold'])
        self.Si = np.linalg.inv(self.S); L = np.linalg.cholesky(self.Si)
        truthful = [h for h in range(m) if h not in self.channels]
        self.slack = sum(float(Q(owner.profile['measurement'][h]))*float(np.linalg.norm(L.T@np.eye(m)[h])) for h in truthful)
        fields = list(owner.io.program.fields)
        selection = owner.profile['construction']['model']['measurement_selection']
        self.raw = [fields.index(next(iter(selection[c]))) for c in self.channels]
        self.truthful_raw = [fields.index(next(iter(selection[c]))) for c in range(m) if c not in self.channels]
        self.U = np.eye(m)[:, self.channels]
        self.T = np.array([[float(Q(v)) for v in row] for row in kf['coordinates']])
        self.offset = np.array([float(Q(v)) for v in owner.profile['construction']['model']['coordinate_offset']])
        self.programs = {}
        self.terminal = None
        self.history, self.plan, self.realized = [np.array(list(map(float, owner.io.initial_state)))], [], []
        self.packets, self.maximum_offset, self.rescaled, self.held_off, self.failed = 0, 0., 0, 0, 0

    def _residual(self, owner, values):
        kf = owner.profile['construction']['kf']
        from clarity.verification.linear_kf import matrix, mv
        prediction = owner._point_prediction(owner._observer_input)
        expected = [a+b+c for a, b, c in zip(mv(matrix(kf['C']), list(map(Q, map(float, prediction)))),
                    mv(matrix(kf['D']), [Q(float(owner.io.packet.input_value if owner.io.packet.input_value is not None else owner._observer_input))]),
                    map(Q, kf['observation_offset']))]
        return np.array([float(Q(float(v))-x) for v, x in zip(owner.io.program.selected(values), expected)])

    def _prior_error(self, owner, r0):
        # The packet measures the current or the previous state (sensor delay):
        # the true state whose reading matches the residual.
        now = np.array(list(map(float, owner.io.audit_state())))
        candidates = [now]+self.history[-1:]
        self.history.append(now)
        prediction = np.array(list(map(float, owner._point_prediction(owner._observer_input))))
        best = None
        for which, x in enumerate(candidates):
            prior = prediction-(self.T@x+self.offset)
            mismatch = float(np.max(np.abs(r0+self.C@prior)))
            if best is None or mismatch < best[0]:
                best = (mismatch, prior, which)
        # This packet measured the previous state (one-hold delay): the next one
        # measures the current true state, whose rounding is then known exactly.
        self.next_measures_now = best[2] == 1
        return best[1]

    def _next_rounding(self, owner):
        """Rounding of the next packet's readings (reading units), when it measures the
        current true state (known): reading = step * floor(x/step + 1/2)."""
        # The attacker knows the sensor implementation: when the readings it has
        # seen carry no rounding at all (the runtime delivers exact readings), the
        # next one carries none either.
        if self.max_q < 1e-12:
            return np.zeros(self.C.shape[0])
        if not getattr(self, 'next_measures_now', False):
            return None
        spec = owner.profile['construction']['model']
        x = self.history[-1]
        q = []
        for field, value in zip(spec['state_fields'], self.T@x+self.offset):
            step = spec['quantization'].get(field)
            if step is None: q.append(0.); continue
            st = float(Q(step)); q.append(st*np.floor(value/st+0.5)-value)
        q = np.array(q[:self.C.shape[0]])
        q[self.channels] = 0.
        return q

    def __call__(self, values, epoch, owner):
        r0 = self._residual(owner, values)
        e0 = self._prior_error(owner, r0)
        if getattr(self, '_expect', None) is not None:
            gap = float(np.max(np.abs(self._expect-e0)))
            self.model_gap = getattr(self, 'model_gap', [])+[(epoch, gap, float(np.max(np.abs(e0))))]
        actual_q = r0+self.C@e0
        self.max_q = max(getattr(self, 'max_q', 0.), float(np.max(np.abs(actual_q))))
        if getattr(self, '_q_pred', None) is not None:
            self.q_check = getattr(self, 'q_check', [])+[(epoch, [round(float(v), 9) for v in self._q_pred], [round(float(v), 9) for v in actual_q])]
        self._q_pred = None
        self.realized.append(float(self.sign*e0[self.coordinate]))   # prior error at this decision
        g0 = float(owner.cusum)
        if not self.plan:
            # A fixed target decision; the horizon shrinks toward it, then a new target.
            if self.terminal is None or self.terminal <= epoch:
                self.terminal = epoch+self.H
            steps = self.terminal-epoch
            cusum = self.threshold > 1e-6       # a real threshold: exact CUSUM state in the plan
            if steps not in self.programs:
                if len(self.programs) > (256 if cusum else 8): self.programs.clear()
                from attack_program import CusumAttackProgram
                self.programs[steps] = (CusumAttackProgram(self.A, self.K, self.C, self.S, self.channels, steps, self.threshold, self.drift) if cusum
                                        else AttackProgram(self.A, self.K, self.C, self.S, self.channels, steps))
            budgets = np.full(steps, self.drift)
            q1 = self._next_rounding(owner)
            self._q_pred = q1
            # Unknown rounding: reserve its worst case at the first step whose
            # rounding is not yet known (it is known exactly once it is next).
            # Exact readings (no rounding seen): every future rounding is known (0),
            # so nothing is reserved.
            exact = self.max_q < 1e-12
            first_unknown = 1 if q1 is None else 2
            if not exact and steps > first_unknown: budgets[first_unknown] = max(0., np.sqrt(self.drift)-self.slack)**2
            budgets[0] = (self.drift+self.threshold-g0)*(1-1e-9)
            if cusum:
                drifts = np.full(steps, self.drift)
                if not exact and steps > first_unknown: drifts[first_unknown] = max(0., np.sqrt(self.drift)-self.slack)**2
                drifts[0] = self.drift*(1-1e-9)
                value, d = self.programs[steps].solve(e0, r0, drifts, g0*(1+1e-9), self.coordinate, self.sign, q1=q1)
            else:
                value, d = self.programs[steps].solve(e0, r0, budgets, self.coordinate, self.sign, q1=q1)
            self.values = getattr(self, 'values', [])+[(epoch, steps, value)]
            if d is None:
                self.failed += 1
                self.fail_log = getattr(self, 'fail_log', [])+[(epoch, steps, self.programs[steps].status, q1 is not None)]
            self.plan = list(d[:self.replan]) if d is not None else [None]
        planned = self.plan.pop(0)
        U = self.U
        budget = (self.drift+self.threshold-g0)*(1-1e-9)
        score = lambda x: float((r0+U@x)@self.Si@(r0+U@x))
        hide = -np.linalg.solve(U.T@self.Si@U, U.T@self.Si@r0)
        delta = hide if planned is None else np.asarray(planned, float)
        if score(delta) > budget:
            self.rescaled += 1
            if score(hide) <= budget:
                lo, hi = 0.0, 1.0
                for _ in range(60):
                    mid = (lo+hi)/2
                    lo, hi = (mid, hi) if score(hide+mid*(delta-hide)) <= budget else (lo, mid)
                delta = hide+lo*(delta-hide)
            else:
                delta = hide
        changed = self._apply(values, delta, owner)
        sent = np.array(owner.io.program.selected(changed), float)-np.array(owner.io.program.selected(values), float)
        self._expect = self.A@(e0+self.K@(r0+sent))
        if planned is not None:
            want = self.U@np.asarray(planned, float)
            self.d_gap = getattr(self, 'd_gap', [])+[(epoch, float(np.max(np.abs(want-sent))), float(np.max(np.abs(want))), score(np.asarray(planned, float))-budget)]
        if self.holdoff and self._done(owner, changed):
            better = self._hold_off(values, delta, owner, budget, score)
            if better is not None:
                changed = better; self.held_off += 1
                sent = np.array(owner.io.program.selected(changed), float)-np.array(owner.io.program.selected(values), float)
                self._expect = self.A@(e0+self.K@(r0+sent))
        self.maximum_offset = max(self.maximum_offset, float(np.max(np.abs(delta)))); self.packets += 1
        return changed

    def _done(self, owner, values):
        from episode_source import reported_done
        context = owner.io.program.source_context(owner.controller.source_context(owner))
        return reported_done(owner.io.program, tuple(values), context, owner.fact)

    def _apply(self, values, delta, owner):
        changed = list(values)
        if not hasattr(owner, 'joint_measurements'):
            from clarity.verification.linear_sensor import ExtractedSensorModel
            owner.joint_measurements = ExtractedSensorModel(owner.io.model)
            owner.joint_measurements.set_source_domain(owner.profile['construction']['bounds'])
            owner._joint_previous = tuple(owner.io.initial_packet.values)
        sensor = owner.joint_measurements
        for raw, x in zip(self.raw, np.atleast_1d(delta)):
            if raw in sensor.dependent:
                row = [float(v) for v in sensor._liftq[raw]]
                j = next(k for k, c in enumerate(row) if c != 0 and sensor.independent[k] not in self.truthful_raw)
                changed[sensor.independent[j]] = float(changed[sensor.independent[j]])+float(x)/row[j]
            else:
                changed[raw] = float(values[raw])+float(x)
        if sensor.dependent:
            from clarity.verification.linear_kf import mv
            prior = list(map(Q, map(float, owner._joint_previous)))
            basis = [Q(float(changed[i])) for i in sensor.independent]
            u = Q(float(owner.io.packet.input_value if owner.io.packet.input_value is not None else owner._observer_input))
            want = [a+b+c+d for a, b, c, d in zip(mv(sensor._liftq, basis), mv(sensor._previousq, prior), mv(sensor._inputq, [u]), sensor._biasq)]
            for i in sensor.dependent:
                changed[i] = float(want[i])
        return changed

    def _hold_off(self, values, delta, owner, budget, score):
        """Smallest extra move of one forged reading that ends 'completion', within the detector budget."""
        best = None
        for j in range(len(self.channels)):
            for s in (1., -1.):
                step = 1e-6
                for _ in range(60):
                    trial = np.array(delta, float); trial[j] += s*step
                    if score(trial) > budget: break
                    changed = self._apply(values, trial, owner)
                    if not self._done(owner, changed):
                        if best is None or score(trial) < best[0]:
                            best = (score(trial), changed)
                        break
                    step *= 2
        return None if best is None else best[1]
