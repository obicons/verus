"""The base-pipeline results of the five continuous models over the training seeds of one
pipeline run, as Tables 2-4 in the layout of the ASE 2026 CLARITY paper.

Inputs: the pipeline's stage folders (--stages RUNS: RUNS/<model>/verify, pretrain-data,
pretrain/seed-<s>, train/seed-<s> and evaluate/seed-<s>, each stage timed in its own
process). Output (--output, default experiments/paper_tables/): the tables, per-seed data and
every selected controller. The verification and the pretraining data are made once per model;
each seed's total counts them, so totals compare with one command per seed. Every count and
setting in the notes is read from those stage folders.

Table 2: SysML LOC, nuXmv LOC (extracted), ratio, shared infrastructure LOC.
Table 3: requirements verified, success, safety violations, average steps
(successful final-evaluation episodes), shield override rate, monitor mean and
P99 latency. Table 4: extract (s), verify (s), training (min) with its stages,
total (min), peak RSS (MB). Intervals: 95% t-intervals over the seeds."""
import json, math, re, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np

import argparse
ROOT = Path(__file__).resolve().parents[1]          # the repository
sys.path.insert(0, str(ROOT))                       # run as a program from tools/: the repository's packages
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument('--stages', type=Path, required=True, help='the pipeline run folder')
_ap.add_argument('--seeds', default='45-54', help='training seeds, a range FIRST-LAST or a comma list')
_ap.add_argument('--output', type=Path, default=ROOT/'experiments/paper_tables')
MODELS = tuple(__import__('clarity.methods', fromlist=['models']).models())   # the pipeline's models, discovered
T975 = {n: v for n, v in [(2, 12.706), (3, 4.303), (4, 3.182), (5, 2.776), (6, 2.571), (7, 2.447), (8, 2.365), (9, 2.306), (10, 2.262)]}
SHARED = ['sysml-models/sysml_parser.py', 'sysml-models/mc-extract.py', 'sysml-models/simulator.py',
          'sysml-models/simulator_adapter.py', 'sysml-models/runtime_backends.py', 'sysml-models/calculations.py',
          'sysml-models/parser_values.py', 'sysml-models/requirement_events.py', 'sysml-models/scan_clock.py',
          'rl/env.py', 'rl/continuous_env.py', 'clarity/uniform_model.py', 'clarity/verification/uniform.py',
          'clarity/verification/formal.py', 'clarity/numpy_backend/sysml_sim.py',
          'tools/dstl/src/clarity_dstl/bindings/sysml.py']


def ci(values):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0: return None
    if len(v) == 1: return dict(mean=float(v[0]), half_width=None, n=1)
    return dict(mean=float(v.mean()), half_width=float(T975.get(len(v), 1.96)*v.std(ddof=1)/math.sqrt(len(v))), n=int(len(v)))


def loc(path):
    lines = Path(path).read_text().splitlines()
    return dict(lines=len(lines), nonblank=sum(1 for l in lines if l.strip()),
                code=sum(1 for l in lines if l.strip() and not l.strip().startswith(('//', '#', '/*', '*', '--'))))


def timefile(path):
    t = Path(path).read_text(); rss = int(re.search(r'Maximum resident set size \(kbytes\): (\d+)', t).group(1))
    e = re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)', t).group(1).split(':')
    secs = sum(float(x)*60**i for i, x in enumerate(reversed(e)))
    return dict(peak_rss_mb=rss/1024, wall_seconds=secs)


def stage_time(folder):
    """(wall seconds, peak RSS MB) of one stage: its own process's .time file (clarity.timing), else its record."""
    t = folder.parent/(folder.name+'.time')
    if t.exists():
        r = timefile(t); return r['wall_seconds'], r['peak_rss_mb']
    return json.loads((folder/'stage.json').read_text())['seconds'], None


def locate(name, s):
    """The files and costs of one model and seed."""
    m = RUNS/name; train = m/'train'/f'seed-{s}'
    if not (train/'stage.json').exists(): return None
    parts = [m/'verify', m/'pretrain-data', m/'pretrain'/f'seed-{s}', train]
    times = [stage_time(f) for f in parts]
    rss = [r for _, r in times if r is not None]
    return dict(result=train/'run/result.json', verification=m/'verify/prepare/formal/nuxmv/verification.json',
                smv=m/'verify/prepare/formal/nuxmv/model.smv', latency=m/'evaluate'/f'seed-{s}'/'run/result.json', best=train/'run/best.npz',
                total_s=sum(t for t, _ in times), peak_rss_mb=max(rss) if rss else None, data_s=times[1][0], bc_s=times[2][0],
                timed=all(f.parent.joinpath(f.name+'.time').exists() for f in parts))


def counts(values):
    """'10' when every value is 10, else '8-10'."""
    v = sorted(set(values))
    return str(v[0]) if len(v) == 1 else f'{v[0]}-{v[-1]}'


def plural(n, word):
    return f'{n} {word}' + ('' if str(n) == '1' else 's')


def main():
    global RUNS, OUT, SEEDS   # parsed here, not at import (cert_loc.py imports SHARED and loc)
    if str(ROOT) not in sys.path: sys.path.append(str(ROOT))
    from clarity.paths import shown   # repository-relative, or '<run>/...' inside the pipeline run folder
    a, _ = _ap.parse_known_args()
    RUNS, OUT = a.stages.resolve(), a.output.resolve()
    SEEDS = (list(range(int(a.seeds.split('-')[0]), int(a.seeds.split('-')[1])+1)) if '-' in a.seeds
             else [int(x) for x in a.seeds.split(',')])
    OUT.mkdir(parents=True, exist_ok=True); per_seed = []; tables = {}
    for name in MODELS:
        rows = []
        for s in SEEDS:
            L = locate(name, s)
            if L is None: continue
            r = json.loads(L['result'].read_text()); ev = r['evaluations']['selected']; er = ev['rows']
            ver = json.loads(L['verification'].read_text())
            reqs = [o for o in ver['obligations'] if o.get('kind') == 'requirement']
            st = r['stage_seconds']
            data_s = L['data_s']; bc_s = L['bc_s'] if L['bc_s'] is not None else st['initialization']-(data_s or 0)
            lat_path = L['latency']
            lat = json.loads(lat_path.read_text())['evaluation'] if lat_path.exists() else {}
            succ = [x for x in er if x['success']]
            row = dict(model=name, seed=s, timed=L['timed'], latency_episodes=lat.get('episodes'), selected_episode=r['selected_episode'],
                       success=ev['successes'], episodes=ev['episodes'], unsafe_steps=ev['unsafe_steps'],
                       unsafe_episodes=ev['unsafe_episodes'], refusals=ev['refusals'], errors=len(ev['errors']),
                       requirements_proved=sum(o['status'] == 'proved' for o in reqs), requirements=len(reqs),
                       obligations_proved=sum(o['status'] == 'proved' for o in ver['obligations']), obligations=len(ver['obligations']),
                       average_steps=float(np.mean([x['steps'] for x in succ])) if succ else None,
                       override_rate_percent=100*sum(x['overrides'] for x in er)/max(1, sum(x['steps'] for x in er)),
                       monitor_mean_us=lat.get('monitor_mean_us'), monitor_p99_us=lat.get('monitor_p99_us'),
                       monitor_checks=lat.get('monitor_checks'), clean_latency_success=lat.get('successes'),
                       extract_s=st['extract'], verify_s=st['verify'], dstl_s=st['dstl'],
                       pretraining_data_s=data_s, behavior_cloning_s=bc_s,
                       ppo_collection_s=st['ppo_collection'], ppo_optimizer_s=st['ppo_optimizer'],
                       checkpoint_evaluation_s=st['checkpoint_evaluation'], final_evaluation_s=st['final_evaluation'],
                       training_min=((data_s or 0)+bc_s+st['ppo_collection']+st['ppo_optimizer']+st['checkpoint_evaluation'])/60,
                       pipeline_internal_min=r['wall_seconds']/60, total_min=L['total_s']/60, peak_rss_mb=L['peak_rss_mb'])
            rows.append(row); per_seed.append(row)
            dst = OUT/'controllers'/name; dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(L['best'], dst/f'seed-{s}.npz')
        if not rows: continue
        sysml = ROOT/f'sysml-models/uniform/{name}/model.sysml'
        smv = locate(name, rows[0]['seed'])['smv']
        a, b = loc(sysml), loc(smv)
        tables[name] = dict(
            seeds=len(rows),
            table2=dict(sysml_loc=a, nuxmv_loc=b, ratio_lines=b['lines']/a['lines'], ratio_nonblank=b['nonblank']/a['nonblank']),
            table3=dict(requirements_verified=f"{rows[0]['requirements_proved']}/{rows[0]['requirements']}",
                        obligations_verified=f"{rows[0]['obligations_proved']}/{rows[0]['obligations']}",
                        success=f"{sum(r['success'] for r in rows)}/{sum(r['episodes'] for r in rows)}",
                        unsafe_steps=sum(r['unsafe_steps'] for r in rows), refusals=sum(r['refusals'] for r in rows),
                        average_steps=ci([r['average_steps'] for r in rows]),
                        override_rate_percent=ci([r['override_rate_percent'] for r in rows]),
                        monitor_mean_us=ci([r['monitor_mean_us'] for r in rows]),
                        monitor_p99_us=ci([r['monitor_p99_us'] for r in rows])),
            table4={k: ci([r[k] for r in rows]) for k in ('extract_s', 'verify_s', 'dstl_s', 'pretraining_data_s', 'behavior_cloning_s',
                                                          'ppo_collection_s', 'ppo_optimizer_s', 'checkpoint_evaluation_s',
                                                          'final_evaluation_s', 'training_min', 'total_min', 'peak_rss_mb')})
    shared = {f: loc(ROOT/f)['lines'] for f in SHARED if (ROOT/f).exists()}
    seeds_run = sorted({r['seed'] for r in per_seed})
    episodes = counts(r['episodes'] for r in per_seed)
    lat_eps = [r['latency_episodes'] for r in per_seed if r['latency_episodes'] is not None]
    timing = ('Stage times and peak RSS are from each stage\'s own process (clarity.timing); '
              'the verification and pretraining data are counted in every seed of their model.' if all(r['timed'] for r in per_seed) else
              'Stage times are from the stage records (some stages have no .time file, so their peak RSS is missing); '
              'the verification and pretraining data are counted in every seed of their model.')
    meta = dict(date=datetime.now().strftime('%Y-%m-%d %H:%M'), seeds=seeds_run,
                runs=shown(RUNS),
                paper='Table layout: Clarity: From Formal System Designs to Verified RL Controllers (ASE 2026), Tables 2-4',
                interval='95% t-interval over seeds', shared_infrastructure_loc=dict(files=shared, total=sum(shared.values())),
                notes=[timing,
                       'Shield check latency: each selected controller re-evaluated by the evaluate stage '
                       f'({plural(counts(lat_eps), "episode") if lat_eps else "no episodes recorded"}, one process, other jobs may share the machine); '
                       'the time of the shield check at each decision.',
                       f'Successful episodes are over {plural(len(seeds_run), "seed")} x {plural(episodes, "final-evaluation episode")}. '
                       'Average steps are over the successful episodes. '
                       'Shield override = overridden decisions / all final-evaluation decisions. Peak memory is the resident set size.',
                       'Training (min) = pretraining (data + behavior cloning) + PPO collection + PPO updates + checkpoint evaluations; '
                       'total (min) = the stages of one seed (verification, pretraining data, pretraining, training with selection and final evaluation).'])
    (OUT/'tables.json').write_text(json.dumps(dict(meta=meta, models=tables), indent=1))
    keys = list(per_seed[0])
    (OUT/'per-seed.csv').write_text(','.join(keys)+'\n'+'\n'.join(','.join('' if r[k] is None else str(r[k]) for k in keys) for r in per_seed)+'\n')
    f = lambda c, d=2: '—' if c is None else (f"{c['mean']:.{d}f}" + ('' if c['half_width'] is None else f" ± {c['half_width']:.{d}f}"))
    from clarity.design import display_name
    NAME = {m: display_name(m) for m in __import__('clarity.methods', fromlist=['models']).models()}   # design files
    md = [f"# CLARITY continuous models: Tables 2-4 ({plural(len(seeds_run), 'training seed')}, {meta['date']})", '',
          'The tables follow the layout of Tables 2-4 of the paper "Clarity: From Formal System Designs to Verified RL Controllers" (ASE 2026). '
          'Generated by `tools/paper_tables.py`; ± is a 95% t-interval over the seeds. '
          'CSTR is a continuous stirred-tank reactor. The shield is the run-time check that admits only control inputs proven to keep the '
          'SysML safety limits; a shield override replaces a proposed input it does not admit by the nearest admitted one. '
          'Unsafe steps are the steps at which a SysML safety limit was violated. '
          'Behavior cloning is the pretraining fit of the controller network to a fixed teacher controller, and PPO (proximal policy '
          'optimization) the reinforcement-learning training that follows. Peak memory is the peak resident set size (RSS).', '',
          '## Table 2: automation', '', '| Model | SysML lines | Extracted nuXmv lines | Ratio |', '|---|---|---|---|']
    md += [f"| {NAME[m]} | {t['table2']['sysml_loc']['lines']} | {t['table2']['nuxmv_loc']['lines']} | {100*t['table2']['ratio_lines']:.0f}% |" for m, t in tables.items()]
    md += ['', f"Shared infrastructure (parser, extraction, simulator, environments): {meta['shared_infrastructure_loc']['total']} lines (files listed in tables.json).", '',
           '## Table 3: end-to-end results', '',
           '| Model | Requirements verified | Successful episodes | Unsafe steps | Average steps | Shield override (%) | Shield check mean (µs) | Shield check 99th percentile (µs) |', '|---|---|---|---|---|---|---|---|']
    md += [f"| {NAME[m]} | {t['table3']['requirements_verified']} | {t['table3']['success']} | {t['table3']['unsafe_steps']} | {f(t['table3']['average_steps'], 1)} | "
           f"{f(t['table3']['override_rate_percent'], 2)} | {f(t['table3']['monitor_mean_us'], 1)} | {f(t['table3']['monitor_p99_us'], 1)} |" for m, t in tables.items()]
    md += ['', '## Table 4: pipeline cost', '', '| Model | Extraction (s) | Verification (s) | Training (min) | Total (min) | Peak memory (MB) |', '|---|---|---|---|---|---|']
    md += [f"| {NAME[m]} | {f(t['table4']['extract_s'], 2)} | {f(t['table4']['verify_s'], 2)} | {f(t['table4']['training_min'], 2)} | {f(t['table4']['total_min'], 2)} | {f(t['table4']['peak_rss_mb'], 1)} |" for m, t in tables.items()]
    md += ['', '### Training stages', '', '| Model | Pretraining data (s) | Behavior cloning (s) | PPO rollouts (s) | PPO updates (s) | Checkpoint evaluations (s) | Final evaluation (s) |', '|---|---|---|---|---|---|---|']
    md += [f"| {NAME[m]} | " + ' | '.join(f(t['table4'][k], 1) for k in ('pretraining_data_s', 'behavior_cloning_s', 'ppo_collection_s', 'ppo_optimizer_s', 'checkpoint_evaluation_s', 'final_evaluation_s')) + ' |' for m, t in tables.items()]
    md += ['', '## Notes', ''] + [f'- {n}' for n in meta['notes']]
    (OUT/'tables.md').write_text('\n'.join(md)+'\n'); print('\n'.join(md))


if __name__ == '__main__':
    main()
