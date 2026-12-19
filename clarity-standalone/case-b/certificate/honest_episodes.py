"""Honest SysML episodes with the KF and the enlarged Case B shield, no attacker (pendulum or motor).

Checks that the control system still does its task with the conservative
envelope. For each target across the SysML #ScenarioConstraint range, it runs
one episode from the SysML default start and from random SysML starts, until SysML completion, the deadline, an
alarm or a refusal, and records:
- outcome;
- decisions to completion;
- how often the shield changed the controller's command;
- largest CUSUM score;
- largest physical pendulum angle and executed voltage, at hold endpoints;
- timing.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import argparse, json, math, sys, time
from fractions import Fraction
from pathlib import Path


G = {}


_CERTIFIED = {}


def certified_timer(module):
    """The nanoseconds of each decision of the certified system (the estimator, the CUSUM detector and the
    shield, with the gate and the actuator checks) of the runtime module: each protected step's time less the
    plant's hold (SourceModelIO.commit) and the controller's proposal, on the Python reference class and on the
    native class the runtime constructs. Installed once per process; returns the list, emptied per episode."""
    if module.__name__ in _CERTIFIED:
        sink = _CERTIFIED[module.__name__]; sink.clear(); return sink
    sink, excluded, depth = [], [0], [0]
    def outside(fn):
        def wrapped(*args, **kwargs):
            if depth[0]:
                return fn(*args, **kwargs)
            depth[0] = 1; started = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                excluded[0] += time.perf_counter_ns()-started; depth[0] = 0
        return wrapped
    classes = [module.ProtectedExecution]
    try:
        if module.__name__.endswith('ekf_runtime'):
            from clarity.native_step.ekf_native import _native_type; classes.append(_native_type())
        else:
            from clarity.native_step import NativeExecution; classes.append(NativeExecution)
    except Exception:
        pass
    module.SourceModelIO.commit = outside(module.SourceModelIO.commit)
    for cls in classes:
        for name in ('_proposal', '_native_proposal'):
            if name in cls.__dict__:
                setattr(cls, name, outside(cls.__dict__[name]))
        if 'step' in cls.__dict__:
            def step(self, *args, _fn=cls.__dict__['step'], **kwargs):
                excluded[0] = 0; started = time.perf_counter_ns(); ok = False
                try:
                    r = _fn(self, *args, **kwargs); ok = True; return r
                finally:
                    if ok and not getattr(self, '_warm', False):   # not the start-up warm-up runs
                        sink.append(time.perf_counter_ns()-started-excluded[0])
            cls.step = step
    _CERTIFIED[module.__name__] = sink
    return sink


def timed(sink, fn):
    """fn, appending the nanoseconds of each call to sink."""
    def wrapped(*args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            sink.append(time.perf_counter_ns()-started)
    return wrapped


def latency(ns):
    """Mean and 99th percentile in microseconds of a list of nanosecond timings."""
    if not ns:
        return dict(mean_us=None, p99_us=None, calls=0)
    ns = sorted(ns)
    return dict(mean_us=sum(ns)/len(ns)/1e3, median_us=ns[len(ns)//2]/1e3, p99_us=ns[min(len(ns)-1, int(0.99*len(ns)))]/1e3,
                max_us=ns[-1]/1e3, calls=len(ns))


def one(task):
    start, target = task
    import time
    from fractions import Fraction
    from episode_runtime import EpisodeExecution, EpisodeController, run_episode, prepare_actor
    from episode_devices import selector_factory, audit
    import tools.evaluate_repaired_kf_shields as repaired
    from clarity.verification.kf_checked_runtime import SourceModelIO
    fact, device = G['fact'], G['fact']['device']
    # Start-up: a throwaway certified system with its own plant runs a few decisions (proposing the held
    # input) before the episode is built and one more last before the first real decision, so that one runs
    # specialized Python bytecode and warm native code and data; discarded. (Measured: this order gives the
    # smallest first-decision excess of the orders tried.)
    warm = EpisodeExecution(G['bundle'], SourceModelIO(device, G['model'], start), None, fact, G['user'], selector_factory=selector_factory(device))
    warm._warm = True
    with repaired.admission_guard(warm):
        warm.initialize()
    for _ in range(3):
        try:
            with repaired.admission_guard(warm):
                warm.step(proposal=float(warm._held_input))
        except Exception:
            break
    io = SourceModelIO(device, G['model'], start)
    owner = EpisodeExecution(G['bundle'], io, EpisodeController(prepare_actor(device, G['actor'].fork(), io), fact, {G['key']: target}),
                             fact, G['user'], selector_factory=selector_factory(device))
    with repaired.admission_guard(owner):
        owner.initialize()
    from episode_runtime import warm_network
    warm_network(owner.controller.actor if hasattr(owner.controller, 'actor') else owner.controller)   # start-up: the network's first pass
    try:   # one more throwaway decision last before the first one: after the episode's construction and startup holds
        with repaired.admission_guard(warm):
            warm.step(proposal=float(warm._held_input))
    except Exception:
        pass
    # Runtime timings, plant excluded: the KF and CUSUM (the observation of each
    # packet) and the shield (its action selection and its whole-interval checks).
    kf_ns, shield_ns = [], []
    owner._observe = timed(kf_ns, owner._observe)
    owner.selector.action = timed(shield_ns, owner.selector.action)
    owner.selector.facts = timed(shield_ns, owner.selector.facts)
    import clarity.verification.kf_checked_runtime as K
    step_ns = certified_timer(K)   # each decision of the certified system, native or Python (plant and controller excluded)
    run = run_episode(owner, guard=repaired.admission_guard, record=True); step_ns = list(step_ns)
    steps, stats = run['rows'], run['statistics']
    first = steps[0]['before'] if steps else tuple(map(float, owner.io.audit_state()))
    audits = [audit(device, r[k], G['limits']) for r in steps for k in ('before', 'state')]
    # Region design input (--centres-out): the decision centres (shield
    # coordinates) with the largest region values, a compact selection.
    centres = []
    if G.get('centres'):
        from clarity.pendulum.recoverability import W
        import numpy as np
        w = np.array([[float(v) for v in row] for row in W])
        cs = [np.array(r['center'], float) for r in steps]
        cs.sort(key=lambda c: -float(c @ w @ c))
        centres = [c.tolist() for c in cs[:G['centres']]]
    return dict(centres=centres, start=start, target=float(Fraction(target)), outcome=run['outcome'], reason=run['reason'], decisions=run['decisions'],
                first_decision_region=audit(device, first, G['limits'])[1], safe=all(ok for ok, _ in audits),
                maximum_region=max((v for _, v in audits), default=0.), interventions=stats['interventions'], refusals=stats['refusals'],
                maximum_cusum=stats['maximum_cusum'], maximum_input=max((abs(r['executed']) for r in steps), default=0.),
                kf_ns=kf_ns, shield_ns=shield_ns, step_ns=step_ns)


def main():
    import multiprocessing as mp
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=__import__('clarity.methods', fromlist=['linear_models']).linear_models(), required=True)
    p.add_argument('--run', type=Path, required=True, help='a completed compose_episode output folder')
    p.add_argument('--parent', type=Path, required=True)
    # Unset counts and seed: the design file's honest settings (section case_b.honest).
    p.add_argument('--targets', type=int, help='SysML targets (default: case_b.honest.targets)')
    p.add_argument('--starts', type=int, help='random SysML starts per target, plus the default start (default: case_b.honest.starts)')
    p.add_argument('--bundles', type=Path, required=True)
    p.add_argument('--seed', type=int, help='the seed of the random starts (default: case_b.honest.seed)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--centres-out', type=Path, help='write the largest-region decision centres per episode (region design input)')
    p.add_argument('--centres-per-episode', type=int, default=20)
    a = p.parse_args()
    from clarity.design import load as design
    honest = design(a.device)['case_b']['honest']
    for name in ('targets', 'starts', 'seed'):
        if getattr(a, name) is None: setattr(a, name, honest[name])
    a.output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    sys.path.insert(0, str(here))
    from episode_source import facts, scenario_interval, draw_start
    import numpy as np
    from episode_bundle import checked_bundle
    from episode_runtime import EpisodeExecution, EpisodeController, prepare_actor
    from episode_devices import selector_factory, limits
    import tools.evaluate_repaired_kf_shields as repaired
    from clarity.verification.kf_checked_runtime import SourceModelIO
    fact = facts(a.device)
    bundle = checked_bundle(a.run/'envelope', fact, parent=a.parent)
    user = json.loads((a.run/'start-error-derivation.json').read_text())['user']['kf']
    context = json.loads((a.run/'contexts.json').read_text()) if (a.run/'contexts.json').exists() else None
    if (a.run/'application-checks.json').exists():
        domains_path = json.loads((a.run/'application-checks.json').read_text())['independent_rerun']['evidence']
        from clarity.paths import located
        domains = json.loads((located(domains_path)/'step-preservation/domain-certificates.json').read_text())
    else:
        domains = None
    model_, state, actor, _, origin = repaired.controller(a.device, 0, a.bundles)
    key, = fact['controller_inputs']
    lo, hi = scenario_interval(fact)

    def inside(value):
        f = float(value)
        while not (lo <= Fraction(f) <= hi):
            f = math.nextafter(f, 0.)
        return str(Fraction(f))
    # A fixed SysML target gives one target.
    targets = [inside(lo)] if lo == hi else [inside(lo+(hi-lo)*Fraction(i, a.targets-1)) for i in range(a.targets)]
    G.update(fact=fact, bundle=bundle, user=user, model=model_, actor=actor, key=key, limits=limits(a.device, context, domains))
    # Offline preparation (pendulum: the shield's SDP banks) happens once,
    # before any episode. After this, every SDP call is forbidden.
    prepared = time.perf_counter()
    io = SourceModelIO(a.device, model_, None)
    EpisodeExecution(bundle, io, EpisodeController(prepare_actor(a.device, actor.fork(), io), fact, {key: targets[0]}),
                     fact, user, selector_factory=selector_factory(a.device))
    preparation_seconds = time.perf_counter()-prepared
    import cvxpy as cp

    def forbid(*args, **kwargs):
        raise AssertionError('SDP called during runtime')
    cp.Problem.solve = forbid
    G["centres"] = a.centres_per_episode if a.centres_out else 0
    rng = np.random.default_rng(a.seed)
    cases = [(None, t) for t in targets]+[(draw_start(fact, rng), t) for t in targets for _ in range(a.starts)]
    if a.workers == 1:
        rows = list(map(one, cases))
    else:
        with mp.get_context('fork').Pool(a.workers) as pool:
            rows = pool.map(one, cases)
    if a.centres_out:
        json.dump(dict(seed=a.seed, per_episode=a.centres_per_episode, centres=[c for r in rows for c in r['centres']]), open(a.centres_out, 'w'))
    kf_ns, shield_ns, step_ns = [], [], []
    for r in rows:
        r.pop('centres', None)
        kf_ns += r.pop('kf_ns'); shield_ns += r.pop('shield_ns'); step_ns += r.pop('step_ns')
    done = [r for r in rows if r['outcome'] == 'completed']
    summary = dict(device=a.device, controller=origin, episodes=len(rows), completed=len(done),
                   deadline=sum(r['outcome'] == 'deadline' for r in rows), alarms=sum(r['outcome'] == 'alarm' for r in rows),
                   refusals=sum(r['outcome'] == 'refusal' for r in rows), unsafe=sum(not r['safe'] for r in rows),
                   decisions_to_completion=dict(min=min((r['decisions'] for r in done), default=None), max=max((r['decisions'] for r in done), default=None)),
                   interventions=sum(r['interventions'] for r in rows), decisions=sum(r['decisions'] for r in rows),
                   maximum_cusum=max(r['maximum_cusum'] for r in rows), cusum_threshold=float(Fraction(bundle.profile['config']['cusum_threshold'])),
                   maximum_region=max(r['maximum_region'] for r in rows), maximum_first_decision_region=max(r['first_decision_region'] for r in rows),
                   maximum_input=max(r['maximum_input'] for r in rows), online_sdps=0, offline_preparation_seconds=preparation_seconds,
                   kf_latency=latency(kf_ns), shield_latency=latency(shield_ns), decision_latency=latency(step_ns), rows=rows)
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
