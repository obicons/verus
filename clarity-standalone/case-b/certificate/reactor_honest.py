"""Honest runs of the certified reactor system, as tanks_honest.py does
for the coupled tanks: no attacker; the certified loop of reactor_caseb.Loop (SysML
reset hold, fixed-gain EKF + joint CUSUM over the three readings at tau = 1e-9, the
table shield on the carried box (the readings one hold late, as the SysML delivers them:
Phi(estimate, held input) +- R_box, cut by the band), the SysML completion on the
concentration reading). The reactor starts at the SysML start; the SysML #ScenarioConstraint
ranges the target, so each controller runs the low end of the target range and
random targets in the range.
Each episode draws its sensors' calibration offsets within the SysML ranges (seed+i, stream 1).
Records per episode: outcome, decisions, interventions (the shield moved the
proposal), unsafe holds, the maximum CUSUM, and whether the box contained the true
state at every decision. summary.json has the fields of the other honest runs.
Usage: python reactor_honest.py --policies DIR --targets 24 --workers N --output DIR"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)
import argparse, json, sys, time
from pathlib import Path
import numpy as np


def episode(task):
    policy, target, seed, offsets = task
    from reactor_caseb import Loop
    from honest_episodes import timed
    clock = time.perf_counter()
    L = Loop(policy); L.bundle.filter.scenario.update(offsets)   # the episode's sensor calibration offsets
    # Runtime timings, plant excluded: the EKF and CUSUM update, and the shield's
    # admitted coolant pieces for the box (Loop.episode then projects the proposal).
    # Runtime timing: each decision of the certified system (EKF and CUSUM, band, box, shield, gate and actuator
    # checks), the plant's hold and the controller's proposal excluded (honest_episodes.certified_timer).
    import clarity.verification.ekf_runtime as rt
    from honest_episodes import certified_timer
    kf_ns, shield_ns = [], []; step_ns = certified_timer(rt)
    r = L.episode(target); step_ns = list(step_ns)
    contained = all(b[0] <= x[0] <= b[1] and b[2] <= x[1] <= b[3] for x, b in L.trace)
    return dict(policy=Path(policy).name, target=target, seed=seed, sensor_offsets=offsets, outcome=r['outcome'], decisions=r['holds'], interventions=int(r['overrides']),
                unsafe=int(r['unsafe']), maximum_cusum=r['maximum_cusum'], box_contains_true_state=bool(contained), seconds=time.perf_counter()-clock,
                kf_ns=kf_ns, shield_ns=shield_ns, step_ns=step_ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policies', type=Path, required=True); ap.add_argument('--targets', type=int, help='default: case_b.honest.targets')
    ap.add_argument('--seed', type=int, help='controller i draws its targets with seed+i (default: case_b.honest.seed)')
    ap.add_argument('--workers', type=int, default=__import__('clarity.workers', fromlist=['count']).count()); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--shard', default='0/1', help='I/N: run the episodes I, I+N, I+2N, ... of the task list (the summary covers those)')
    a = ap.parse_args()
    from clarity.design import load as design
    honest = design(_MODEL)['case_b']['honest']   # the design file's honest settings
    for name in ('targets', 'seed'):
        if getattr(a, name) is None: setattr(a, name, honest[name])
    a.output.mkdir(parents=True, exist_ok=False)
    from reactor_caseb import TAU
    from clarity.cstr.model import ReactorModel
    lo, hi = ReactorModel().target_range
    policies = sorted(a.policies.glob('seed-*.npz')); tasks = []
    from clarity.verification.ekf_model import sensor_offsets
    offs = [o for o in sensor_offsets(_MODEL) if o]
    def draw(rng):   # each sensor's calibration offset and slope, uniform within its SysML #ScenarioConstraint
        return {o[k]: float(rng.uniform(float(o[k+'_bounds'][0]), float(o[k+'_bounds'][1]))) for o in offs for k in ('offset', 'slope')}
    for i, pol in enumerate(policies):
        rng = np.random.default_rng(a.seed+i); orng = np.random.default_rng([a.seed+i, 1])
        targets = [float(lo)]+[float(t) for t in rng.uniform(lo, hi, a.targets)]
        tasks += [(str(pol), t, i, draw(orng)) for t in targets]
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
