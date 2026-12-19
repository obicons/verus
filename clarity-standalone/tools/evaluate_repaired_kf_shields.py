"""Evaluate saved controllers and optimized sensor attacks through the checked runtime.

Each condition branches the same completed initialization. Only episode metrics
are written (case-b/EXPERIMENTS.md describes the programs that call this one).
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from functools import lru_cache
import hashlib
import json
import math
from fractions import Fraction
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "rl", ROOT / "sysml-models"):
    sys.path.insert(0, str(directory))


os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction

from clarity.dc_motor.shield import NoSafeAction as MotorRefusal
from clarity.pendulum.lipschitz_shield import NoCertifiedAction as PendulumRefusal
from clarity.verification.kf_checked_runtime import (
    ProtectedExecution,
    SourceModelIO,
    Rejected,
)
from clarity.verification.kf_dispatch import verify_envelope

from clarity.paths import shown   # a controller path for the record: repository- or run-relative


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



DEVICES = tuple(__import__("clarity.methods", fromlist=["only"]).only(k) for k in ("free-coordinate", "centred"))   # detected (clarity.methods)
EXPECTED_REFUSALS = (Rejected, MotorRefusal, PendulumRefusal)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def bundle(device, path):
    """Load a device's verified uncertainty margins and runtime settings."""
    return verify_envelope(device, Path(path) / device / "synthesis")


@contextmanager
def admission_guard(execution):
    """Permit simulator-state reads only inside a source commit during decisions.

    Restore instance attributes exactly so cached initializations remain safe to
    branch. An inherited method restored as an instance-bound method would make
    a later branch read the original source object.
    """
    source_io = execution.io
    plant = source_io._plant
    original_read = plant.read
    original_commit = source_io.commit
    missing = object()
    originals = [
        (obj, name, vars(obj).get(name, missing))
        for obj, name in (
            (plant, "read"),
            (source_io, "commit"),
            (source_io, "audit_state"),
        )
    ]
    inside_commit = False
    execution.statistics.setdefault("admission_hidden_state_reads", 0)

    def guarded_read():
        if not inside_commit:
            execution.statistics["admission_hidden_state_reads"] += 1
            raise AssertionError("admission queried hidden plant state")
        return original_read()

    def guarded_audit():
        execution.statistics["admission_hidden_state_reads"] += 1
        raise AssertionError("admission queried the experimental audit state")

    def guarded_commit(*args):
        nonlocal inside_commit
        if execution.initialized and execution.gate.state["phase"] != "checked":
            raise AssertionError("plant commit preceded authorization")
        inside_commit = True
        try:
            return original_commit(*args)
        finally:
            inside_commit = False

    plant.read = guarded_read
    source_io.commit = guarded_commit
    source_io.audit_state = guarded_audit
    try:
        yield
    finally:
        for obj, name, value in originals:
            if value is missing:
                delattr(obj, name)
            else:
                setattr(obj, name, value)


class PolicyController:
    """Adapt reported measurements to the saved controller's observation format."""

    def fork(self):
        other = copy.copy(self)
        for name, value in self.__dict__.items():
            if isinstance(value, np.ndarray):
                setattr(other, name, value.copy())
        return other

    def source_context(self,owner):
        policy=owner.io.program.record['policy'];context={}
        for field,node in policy['bindings'].items():
            if node[0]!='ref' or not node[1].startswith('context:'):continue
            key=node[1][len('context:'):]
            from clarity.facts import facts
            f=facts(self.device)
            if field!=f['target'].split('::')[-1]:continue
            # the target in its SysML units: the tracked reading's scale (1 where the reading is the state)
            scale=next(float(Fraction(r['scale'])) for r in f['readings'] if r['state']==f['tracked'] and r['direct'])
            unset={'free-coordinate':0.,'centred':getattr(self,'start',0.)}.get(_method(self.device),self.target)
            context[key]=(self.target if owner.initialized else unset)/scale
        return context

    def __call__(self, values, owner):
        if _method(self.device) == 'free-coordinate':
            policy=owner.io.program.record['policy']
            reading=np.array([values[field] for field in policy['fields'] if policy['types'][field]=='Real'],float)
            owner._actor_reading=reading.copy()
            observation=(reading/self.scales).astype(np.float32)[None]
            return float(np.clip(self.backend.forward(observation)[0][0,0],
                                 float(owner.selector.binding.low),float(owner.selector.binding.high)))

        if _method(self.device) == 'offset':
            # The training observation (DeviceAdapter), from the reported
            # readings: current over its limits, voltage error over the voltage
            # range, held time in the completion band, elapsed time.
            m = self.model
            a, b, c, d = m.bounds
            from clarity.facts import facts
            f = facts(self.device); field = {r['state']: r['field'] for r in f['readings']}
            current, voltage = float(values[field[f['states'][0]]]), float(values[field[f['tracked']]])
            band = abs(voltage-m.target) <= m.tolerance
            self.held = self.held+1 if (band and self.in_band) else 0
            self.in_band = band
            row = ((current-(a+b)/2)/((b-a)/2), (voltage-m.target)/(d-c),
                   min(1., self.held*m.dt/m.hold), min(1., self.steps*m.dt/m.horizon))
            self.steps += 1
            if hasattr(self.policy, 'mean'):
                action = self.policy.mean(row)
            else:
                action = float(self.policy.forward(np.array([row], np.float32))[0][0, 0])
            lo, hi = m.action_bounds
            return (lo+hi)/2+(hi-lo)/2*math.tanh(action)

        if _method(self.device) == 'centred':
            # The controller's voltage input is its own held command, as in
            # training; the uniform motor sensor reports speed and current only.
            if hasattr(self.policy, 'mean'):
                # The same observation in the same binary64 operations, without NumPy arrays.
                m = self.model; s0 = float(m.scale[0]); current = float(m.I)
                r0, r1 = float(values[m.speed_reading])*s0, float(values[m.current_reading])*current
                target = float(values[m.target_field])*s0
                self.integral += m.h*(target-r0)
                self.derivative = (self.previous-r0)/m.h
                self.previous = r0
                mean = self.policy.mean(((target-r0)/s0, self.integral/s0, self.derivative/(abs(m.A[0, 1])*current),
                                         r1/current, float(owner._held_input)/m.V, target/s0))
                return min(max(mean, -1.), 1.)
            from clarity.dc_motor.experiment_policy import controller as propose
            reported=np.array([float(values[self.model.speed_reading])*self.model.scale[0],float(values[self.model.current_reading])*self.model.I])
            target=float(values[self.model.target_field])*self.model.scale[0]
            self.integral+=self.model.h*(target-reported[0])
            self.derivative=(self.previous-reported[0])/self.model.h
            self.previous=reported[0]
            return float(propose(self.policy,self.model,reported[None],target,np.array([self.integral]),
                                np.array([self.derivative]),np.array([float(owner._held_input)]))[0])

        raise ValueError('no controller for device '+str(self.device))


def native_network(policy):
    """The controller network's deterministic forward in native code (clarity/native_step/policy.h)
    unless CLARITY_NATIVE_STEP=0 or CLARITY_NATIVE_NETWORK=0; the NumPy forward otherwise."""
    import os
    from clarity.native_step import enabled, native_policy
    if not enabled() or os.environ.get('CLARITY_NATIVE_NETWORK', '1') == '0':
        return policy
    return native_policy(policy) or policy


def controller(device, case, bundles):
    """Construct a selected post-PPO controller and one of the two task cases."""
    actor = PolicyController()
    actor.device = device
    if _method(device) == 'free-coordinate':
        from clarity.pendulum.experiment_policy import controller as saved, provenance, controller_seed, policies
        from clarity.pendulum.residual_detector import PendulumPhysics

        physics = PendulumPhysics.from_sysml()
        actor.backend, actor.scales = saved()
        actor.backend = native_network(actor.backend)
        actor.previous = np.zeros(2)
        actor.rates = np.zeros(2)
        actor.ready = False
        actor.target = (0.04, -0.04)[case]
        policy_origin = provenance(controller_seed())
        policy_origin["path"] = shown(policies() / f"pendulum-{controller_seed()}.npz")
        origin = dict(controller=policy_origin, source=physics.source_sha256)
        return physics, physics.initial_state, actor, actor.target, origin

    if _method(device) == 'offset':
        from clarity.prepared_devices.buck_kf_model import BuckKFModel
        from clarity.numpy_backend.faithful import FaithfulPPO
        from clarity.pendulum.experiment_policy import controller_seed, policies
        path = policies(device) / f"{device}-{controller_seed()}.npz"
        model = BuckKFModel()
        policy, metadata = FaithfulPPO.load(path)
        if metadata.get("model_sha256") != model.source_hash:
            raise ValueError("selected source-matched buck controller required")
        actor.model, actor.policy, actor.target = model, native_network(policy), float(model.target)
        actor.held = actor.steps = 0
        actor.in_band = False
        origin = dict(controller=shown(path), controller_sha256=file_digest(path), source=model.source_hash)
        return model, model.initial_state, actor, actor.target, origin

    if _method(device) != 'centred':
        raise ValueError('no controller for device '+str(device))
    from clarity.dc_motor.experiment_policy import controller_resources

    model, policy, metadata = controller_resources()
    state = model.initial_state
    # the two ends of the SysML target range (in the tracked state's units), highest first
    low, high = (float(Fraction(v))*float(model.exact_parameters.speed_scale) for v in model.exact_reference_range)
    actor.start, actor.target = float(state[0]), (high, low)[case]
    actor.integral = actor.derivative = 0.0
    actor.previous = actor.start
    actor.model = model
    actor.policy = native_network(policy)

    origin = dict(
        controller_updates=policy.updates,
        training_episodes=metadata["training_episodes"],
        source=model.source_hash,
        controller_sha256=file_digest(motor_policy_path()),
    )
    return model, state, actor, actor.target, origin


def motor_policy_path():
    from clarity.dc_motor.experiment_policy import motor_policy_path as path
    return path()


@lru_cache(None)
def initialized_case(device, case, bundles):
    """Cache an unused truthful initialization for independent paired trials."""
    model, state, policy, target, origin = controller(device, case, bundles)
    verified = bundle(device, str(bundles))
    execution = ProtectedExecution(
        verified, SourceModelIO(device, model, state), policy
    )
    with admission_guard(execution):
        execution.initialize()
    return execution, target, origin


def episode(device, case, mode, field, period, steps, bundles, *, attack_plan=None):
    """Run one independent condition and return compact audit metrics."""
    started = time.monotonic()
    row = dict(
        device=device,
        case=case,
        mode=mode,
        field=field,
        period=period,
        requested_steps=steps,
    )
    try:
        prepared, target, origin = initialized_case(device, case, str(bundles))
        execution = prepared.fork_initialized_test_run()
    except EXPECTED_REFUSALS as error:
        return dict(
            row,
            outcome="INITIALIZATION_REFUSAL",
            reason=str(error),
            dispatches=0,
            seconds=time.monotonic() - started,
        )
    except Exception as error:
        return dict(
            row,
            outcome="ERROR",
            reason=str(error),
            error_type=type(error).__name__,
            dispatches=0,
            seconds=time.monotonic() - started,
        )

    verified = execution.bundle
    model = execution.io.model
    row["provenance"] = origin
    classical = None
    if attack_plan is not None:
        from clarity.verification.linear_attacks import ClassicalAttackReplay
        classical = ClassicalAttackReplay(execution, attack_plan)
        row.update(attack_plan_sha256=attack_plan.sha256,
                   raw_sensor=attack_plan.raw_fields[attack_plan.raw_index],
                   offset_coordinates='raw source reading',
                   objective_target=attack_plan.target, objective_sign=attack_plan.sign,
                   numerical_optimum_upper=attack_plan.numerical_upper,
                   achieved_nominal_objective=attack_plan.achieved,
                   relative_optimality_gap=attack_plan.relative_gap)
    elif mode != "honest":
        raise ValueError(f"unknown evaluation mode {mode}: honest, or a classical attack plan")

    initial_commits = execution.io.commits
    from clarity.facts import facts
    from clarity.verification.kf_repair import shield_positions
    f = facts(device); keys = f['states']; positions = shield_positions(device)
    maximum_error = np.zeros(len(positions))
    bounds = [(keys.index(k), float(Fraction(b['low'])), b['low_strict'], float(Fraction(b['high'])), b['high_strict'])
              for k, b in f['bounds'].items()]
    reading = {r['field']: r for r in f['readings']}
    tscale = next(float(Fraction(r['scale'])) for r in f['readings'] if r['state'] == f['tracked'] and r['direct'])
    bands = [(keys.index(reading[c['field']]['state']), float(Fraction(reading[c['field']]['scale'])), c['centre'] == 'target',
              float(Fraction(c['tolerance']))) for c in f['completion']]
    hold_steps = int(round(float(Fraction(f['required_hold']))/float(Fraction(f['hold']))))
    covered = safe = True
    outcome = "HORIZON"
    reason = None
    error_type = None
    dwell = 0
    completed = False

    def attack(values, epoch, owner):
        return classical(values, epoch, owner)

    for _ in range(steps):
        # True states are read outside admission and used only for the audit.
        before = execution.io.audit_state()
        try:
            with admission_guard(execution):
                result = execution.step(attack=None if mode == "honest" else attack)
        except EXPECTED_REFUSALS as error:
            reason = str(error)
            outcome = "ALARM_STOP" if execution.alarm else "NO_CERTIFIED_ACTION"
            break
        except Exception as error:
            reason = str(error)
            error_type = type(error).__name__
            outcome = "ERROR"
            break

        center = np.array(result["center"])
        actual = np.array([before[i] for i in positions])
        maximum_error = np.maximum(maximum_error, abs(actual - center))
        radius = np.array(verified.envelope["radius"])
        covered &= bool(np.all(abs(actual - center) <= radius))
        after = execution.io.audit_state()
        # safety and completion from the SysML (clarity.facts): every bounded state within its bounds;
        # every completion band (reading = state / scale within centre +- tolerance, the centre the
        # target or 0) met before and after the hold, for the SysML required hold
        safe &= all((lo < after[i] if slo else lo <= after[i]) and (after[i] < hi if shi else after[i] <= hi)
                    for i, lo, slo, hi, shi in bounds)
        in_band = lambda x: all(abs(x[i]/scale-(target/tscale if centre else 0.)) <= tol for i, scale, centre, tol in bands)
        dwell = dwell+1 if in_band(before) and in_band(after) else 0
        completed |= in_band(after) if hold_steps == 0 else dwell >= hold_steps

    metrics = dict(
        row,
        outcome=outcome,
        reason=reason,
        dispatches=execution.io.commits - initial_commits,
        interventions=execution.statistics["interventions"],
        maximum_cusum=execution.statistics["maximum_cusum"],
        maximum_offset=classical.maximum_offset if classical is not None else 0.0,
        maximum_error=maximum_error.tolist(),
        envelope_covered=covered,
        state_safe=safe,
        continuous_checks_performed=True,
        admission_hidden_state_reads=execution.statistics[
            "admission_hidden_state_reads"
        ],
        startup_holds=execution.statistics["startup_holds"],
        task_completed=bool(completed),
        final_tracking_error=abs(execution.io.audit_state()[0] - target),
        seconds=time.monotonic() - started,
    )
    if error_type is not None:
        metrics["error_type"] = error_type
    if classical is not None:
        metrics['attack_packets']=classical.packets
        if outcome=='HORIZON':
            actual=classical.terminal(execution)
            difference=float(np.max(abs(actual-np.array(attack_plan.nominal_terminal))))
            metrics['optimizer_to_runtime_bias_difference']=difference
            metrics['final_attack_induced_displacement']=actual.tolist()
            if difference>1e-5:
                metrics.update(outcome='ERROR',reason='optimized attack/runtime displacement mismatch',
                               error_type='AssertionError')
    return metrics


def summarize(rows):
    """Count safety, execution, and software outcomes independently."""
    return dict(
        episodes=len(rows),
        dispatches=sum(row["dispatches"] for row in rows),
        unsafe=sum(not row.get("state_safe", True) for row in rows),
        uncovered=sum(not row.get("envelope_covered", True) for row in rows),
        initialization_refusals=sum(
            row["outcome"] == "INITIALIZATION_REFUSAL" for row in rows
        ),
        evaluation_errors=sum(row["outcome"] == "ERROR" for row in rows),
        admission_hidden_state_reads=sum(
            row.get("admission_hidden_state_reads", 0) for row in rows
        ),
        outcomes=dict(sorted(Counter(row["outcome"] for row in rows).items())),
        rows=rows,
    )


def positive_integer(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a positive integer is required")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("all", *DEVICES), default="all")
    parser.add_argument("--steps", type=positive_integer, default=128)
    parser.add_argument("--cases", type=int, choices=(1, 2), default=2)
    parser.add_argument("--full-honest", action="store_true")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    bundles = arguments.bundles.resolve()
    rows = []
    devices = DEVICES if arguments.device == "all" else (arguments.device,)
    for device in devices:
        horizon = bundle(device, str(bundles)).horizon
        if arguments.steps>horizon:
            parser.error(f'requested attack horizon exceeds the active verified horizon for {device}')
        steps = min(arguments.steps, horizon)
        from clarity.verification.linear_attacks import LinearSensorAttackOptimizer
        prepared,_,_=initialized_case(device,0,str(bundles))
        plans,coverage=LinearSensorAttackOptimizer.from_execution(prepared,steps).plans()
        (arguments.output/(device+'-attack-plans.json')).write_text(json.dumps(dict(
            objective='signed terminal KF displacement normalized by the existing shield radius',
            horizon=steps,sensor_coverage=coverage,plans=[plan.as_dict() for plan in plans]),indent=2)+'\n')
        for case in range(arguments.cases):
            conditions=[("honest",-1,1,None)]+[("classical",p.raw_index,1,p) for p in plans]
            if arguments.full_honest and case == 0:
                conditions.append(("full-honest", -1, 1,None))
            for mode, field, period, plan in conditions:
                full_honest = mode == "full-honest"
                row = episode(
                    device,
                    case,
                    "honest" if full_honest else mode,
                    field,
                    period,
                    horizon if full_honest else steps,
                    bundles,
                    attack_plan=plan,
                )
                row["full_honest_horizon"] = full_honest
                rows.append(row)
                print(json.dumps(row), flush=True)
                with (arguments.output / "episodes.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")

    summary = summarize(rows)
    (arguments.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps({key: value for key, value in summary.items() if key != "rows"}),
        flush=True,
    )
    failures = (
        "unsafe",
        "uncovered",
        "initialization_refusals",
        "evaluation_errors",
        "admission_hidden_state_reads",
    )
    if any(summary[name] for name in failures):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
