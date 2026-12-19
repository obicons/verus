"""Honest runs of the certified tanks system, as honest_episodes.py does
for buck, motor and pendulum: no attacker; the certified loop of tanks_caseb.Loop
(SysML reset hold, fixed-gain EKF + CUSUM at tau = 1e-9, table shield on the carried box,
the SysML completion on the tank-2 reading) from the SysML default start and random SysML
starts (DeviceModel.draw_start), for each controller. The tanks target is fixed at
15 cm by the SysML #ScenarioConstraint, so there is one target.
Runs on the certified runtime (ekf_caseb.EKFLoop.run): the readings one hold late, as the SysML
delivers them, and the box Phi(estimate, held input) +- R_box.
Records per episode: outcome, decisions, interventions (the shield moved the
proposal), unsafe holds, the maximum CUSUM, and whether the box contained the true
state at every decision. summary.json has the fields of the linear honest runs.
Usage: python tanks_honest.py --policies DIR --starts 24 --workers N --output DIR"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np


def episode(task):
    """One honest episode on the certified runtime (ekf_caseb.EKFLoop.run, clarity/verification/ekf_runtime.py):
    the readings one hold late as the SysML delivers them, the box Phi(estimate, held input) +- R_box."""
    policy, start, seed = task
    from tanks_caseb import Loop
    from honest_episodes import timed
    import clarity.verification.ekf_runtime as rt
    clock = time.perf_counter()
    L = Loop(policy)
    # Runtime timing: each decision of the certified system (EKF and CUSUM, box, shield, gate and actuator checks),
    # the plant's hold and the controller's proposal excluded (honest_episodes.certified_timer).
    from honest_episodes import certified_timer
    step_ns = certified_timer(rt)
    r = L.run(initial_state=None if start is None else tuple(float(v) for v in start)); step_ns = list(step_ns)
    contained = all(b[0] <= x[0] <= b[1] and b[2] <= x[1] <= b[3] for x, b in L.trace)
    return dict(policy=Path(policy).name, start=None if start is None else list(start), seed=seed, outcome=r['outcome'], decisions=r['holds'],
                interventions=int(r['overrides']), unsafe=int(r['unsafe']), maximum_cusum=r['maximum_cusum'], box_contains_true_state=bool(contained),
                seconds=time.perf_counter()-clock, kf_ns=[], shield_ns=[], step_ns=step_ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policies', type=Path, required=True); ap.add_argument('--starts', type=int, help='default: case_b.honest.starts')
    ap.add_argument('--seed', type=int, help='controller i draws its starts with seed+i (default: case_b.honest.seed)')
    ap.add_argument('--workers', type=int, default=__import__('clarity.workers', fromlist=['count']).count()); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--shard', default='0/1', help='I/N: run the episodes I, I+N, I+2N, ... of the task list (the summary covers those)')
    a = ap.parse_args()
    from clarity.design import load as design
    honest = design(_MODEL)['case_b']['honest']   # the design file's honest settings
    for name in ('starts', 'seed'):
        if getattr(a, name) is None: setattr(a, name, honest[name])
    a.output.mkdir(parents=True, exist_ok=False)
    from tanks_caseb import Loop, TAU
    policies = sorted(a.policies.glob('seed-*.npz'))
    m = Loop(str(policies[0])).m
    tasks = []
    for i, pol in enumerate(policies):
        rng = np.random.default_rng(a.seed+i)
        tasks += [(str(pol), None, i)]+[(str(pol), tuple(float(v) for v in m.draw_start(rng)), i) for _ in range(a.starts)]
    i_, n_ = map(int, a.shard.split('/')); tasks = tasks[i_::n_]
    import multiprocessing as mp
    from honest_episodes import latency
    t0 = time.time(); rows = []; kf_ns, shield_ns, step_ns = [], [], []
    with mp.get_context('fork').Pool(a.workers) as pool, open(a.output/'episodes.jsonl', 'w') as f:
        for row in pool.imap_unordered(episode, tasks, chunksize=1):
            kf_ns += row.pop('kf_ns'); shield_ns += row.pop('shield_ns'); step_ns += row.pop('step_ns')
            rows.append(row); f.write(json.dumps(row)+'\n'); f.flush()
    out = dict(device=_MODEL, controllers=len(policies), episodes=len(rows),
               completed=sum(r['outcome'] == 'completed' for r in rows), deadline=sum(r['outcome'] == 'deadline' for r in rows),
               alarms=sum(r['outcome'] == 'alarm' for r in rows), refusals=sum(r['outcome'] == 'refusal' for r in rows),
               unsafe=sum(r['unsafe'] for r in rows), interventions=sum(r['interventions'] for r in rows),
               decisions=sum(r['decisions'] for r in rows), maximum_cusum=max(r['maximum_cusum'] for r in rows), cusum_threshold=TAU,
               box_contains_true_state_every_decision=all(r['box_contains_true_state'] for r in rows), wall_seconds=time.time()-t0,
               kf_latency=latency(kf_ns), shield_latency=latency(shield_ns), decision_latency=latency(step_ns), shard=a.shard)
    (a.output/'summary.json').write_text(json.dumps(out, indent=1)+'\n'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
