"""Experimental results payload: the base pipeline (no attacker) and the Case B KF/EKF + shield
certificates of one pipeline run, in one folder. Every section reads only that run's stage folders
(the results stage lists them in --stages): no recorded results and no copies of them.

  base pipeline   the paper-tables stage (Tables 2-4 in the ASE paper's layout, the run's training seeds)
  Case B          certificate construction cost per model (the Case B stages' wall time and peak RSS,
                  from each stage's <folder>.time); evaluation runs (the honest stages: runs of the
                  certified systems, not part of certification); lines of code (cert_loc.py, the
                  import closure of the certificate stages' programs)
  attacks         only for a run with attack runs (--attacks): each run's result.json, as
                  run_attacks.py writes it: the hidden-attack upper bounds, the tests of the bound
                  programs against the runtime, and the pendulum threshold sweep's lower bounds
The threat model is read from the run's attacker settings (the attack-spec stage), or, for a run
without attack runs, from case-b/attacks/attack-spec.json.
Output (--output): README.md (the results document), results.json (every number in it) and copies of
the small source tables it read."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import json, re, shutil, time
from pathlib import Path

import argparse
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument('--stages', type=Path, required=True,
                 help='JSON: every stage folder of the run the document reads, by "<model>/<stage>" (the results stage writes it)')
_ap.add_argument('--attacks', type=Path, help='the run\'s attack batteries, in the layout run_attacks.py writes (omitted: a run without attacks)')
_ap.add_argument('--output', type=Path, required=True)
_a, _ = _ap.parse_known_args()
from clarity.paths import located
STAGES = {k: located(v).resolve() for k, v in json.loads(_a.stages.read_text()).items()}
OUT = _a.output.resolve()


def stage(key):
    """The run's folder of stage `key` ("<model>/<stage>")."""
    if key not in STAGES: raise SystemExit(f'the results need the stage {key}, which the run did not list')
    return STAGES[key]


def stage_time(key):
    """Wall time and peak memory of a stage (its <folder>.time, clarity.timing), {} if absent."""
    f = stage(key); return timefile(f.parent/(f.name+'.time'))


from clarity.paths import shown   # repository-relative, or '<run>/...' inside the pipeline run folder
ATTACKS = _a.attacks is not None   # a run with attack runs (pipeline --batteries none: without)
A = (_a.attacks or OUT/'no-attacks').resolve()   # the attack runs (<run>/result.json), as run_attacks.py writes them
import attack_spec
MODELS = tuple(__import__('clarity.methods', fromlist=['models']).models())   # the pipeline's models, discovered
RUN = [m for m in MODELS if f'{m}/honest' in STAGES]   # the run's models
LINEAR, EKF = [m for m in RUN if m in __import__('clarity.methods', fromlist=['linear_models']).linear_models()], [m for m in RUN if m in __import__('clarity.methods', fromlist=['nonlinear_models']).nonlinear_models()]
# The threat model: the run's attacker settings, or without attacks the settings file the certificates read (an input).
SPEC = attack_spec.load(stage(f'{RUN[0]}/attack-spec')/'attack-spec.json' if ATTACKS else casebpaths.CASE_B/'attacks/attack-spec.json')
PROTECTION = {'training': 'shield only', 'shield': 'shield only', 'kf-none': 'KF/EKF only', 'kf': 'KF/EKF only', 'certified': 'KF/EKF + shield (certified)'}


def timefile(p):
    """Wall seconds and peak memory of a <folder>.time file (clarity.timing); a split run's file holds its pieces'
    one after another: the sum of their wall times (pieces), the largest peak."""
    t = Path(p).read_text() if Path(p).exists() else ''
    rss = [int(v) for v in re.findall(r'Maximum resident set size \(kbytes\): (\d+)', t)]
    if not rss: return {}         # the run is still going
    walls = [sum(float(x)*60**i for i, x in enumerate(reversed(e.split(':'))))
             for e in re.findall(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)', t)]
    out = dict(seconds=round(sum(walls), 2), peak_rss_mb=round(max(rss)/1024, 1))
    return dict(out, pieces=len(walls)) if len(walls) > 1 else out


def plural(n, word):
    return f'{n} {word}' + ('' if str(n) == '1' else 's')


def dash(v):
    return '—' if v in (None, '', {}) else v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(built=time.strftime('%Y-%m-%d %H:%M'), stages={k: shown(v) for k, v in STAGES.items()})
    # ---------------- data
    P = stage('shared/paper-tables')/'tables'
    for f in ('tables.md', 'tables.json', 'per-seed.csv'): shutil.copyfile(P/f, OUT/f'base-{f}')
    res['base_pipeline'] = dict(source=shown(P), tables=json.loads((P/'tables.json').read_text()))
    seeds = res['base_pipeline']['tables']['meta']['seeds']
    # certificate construction: the Case B stages of the run, each timed by the stage runner
    from clarity.stages import REGISTRY
    import clarity.stages.case_b   # noqa: F401 (registers the Case B stages: their descriptions)
    shared = ['shared/bundles', 'shared/proof'] if LINEAR else []
    own = {m: ([f'{m}/kf-synthesis', f'{m}/start-error', f'{m}/certificate'] if m in LINEAR else [f'{m}/radius', f'{m}/certificate']) for m in RUN}
    construction = shared+[k for m in RUN for k in own[m]]
    st = {k: stage_time(k) for k in construction}
    tot_shared = round(sum(st[k].get('seconds', 0) for k in shared), 1)
    per_model = {}
    for m in RUN:
        mine = own[m]+(shared if m in LINEAR else [])
        sec = round(sum(st[k].get('seconds', 0) for k in own[m]), 1)
        per_model[m] = dict(own_seconds=sec, with_shared_seconds=round(sec+(tot_shared if m in LINEAR else 0), 1),
                            peak_rss_mb=max(st[k].get('peak_rss_mb', 0) for k in mine))
    honest = {m: json.loads((stage(f'{m}/honest')/'honest/summary.json').read_text()) for m in RUN}
    ev = {m: stage_time(f'{m}/honest') for m in RUN}
    import cert_loc
    closure, loc = cert_loc.count()
    (OUT/'case-b-loc-closure.json').write_text(json.dumps(closure, indent=1)); (OUT/'case-b-loc-by-role.json').write_text(json.dumps(loc, indent=1))
    res['case_b'] = dict(certificate_construction=dict(stages=st, per_model=per_model, shared_stage_seconds=tot_shared),
                         evaluation_honest_runs=dict(summaries=honest, cost=ev), lines_of_code=loc)
    # The attack runs (run_attacks.py): each run's result.json (tests, upper bounds, the pendulum threshold sweep).
    import run_attacks
    runs = {}
    for f in sorted(A.glob('*/result.json')):
        r = json.loads(f.read_text()); runs[r.get('part', f.parent.name)] = r
    bounds = {k: v for k, v in runs.items() if '-bound-' in k}
    checks = {k: v for k, v in runs.items() if k.endswith('-check') or k.endswith('-tests') or k.endswith('.radius')}
    expected = [n for d in RUN for n in run_attacks.parts(SPEC, d, 'all') if run_attacks.reported(n)] if ATTACKS else []
    done = all(runs.get(n, {}).get('passed') for n in expected)
    from clarity.design import display_name, load as _design
    SWEPT = [m for m in RUN if _design(m).get('case_b', {}).get('threshold_sweep')]   # design file: case_b.threshold_sweep
    swept_tau = bool(SWEPT) and run_attacks.SWEEP in runs
    tsw = runs.get(run_attacks.SWEEP, {}).get('sweep', [])
    tdone = bool(swept_tau and runs[run_attacks.SWEEP].get('passed'))
    res['attacks'] = dict(ran=ATTACKS, complete=done, bounds=bounds, checks=checks, pendulum_tau_sweep=dict(complete=tdone, rows=tsw), source=shown(A),
                          specification=dict(path=shown(SPEC['path']), sha256=SPEC['sha256']))
    # ---------------- README
    NAME = {m: display_name(m) for m in MODELS}   # the design files' display names
    from clarity.facts import facts
    OUTCOME = {'completed': 'completed', 'deadline': 'time limit', 'alarm': 'alarm', 'refusal': 'refusal', 'unsafe': 'unsafe'}
    have = lambda ok: 'present' if ok else '**missing**'
    one = SPEC['threat_model']['truthful_sensors']
    forged_text = ('every sensor but one may be forged' if one == 1
                   else f'every set of sensors that leaves {one} truthful may be forged')
    tau_cert = sorted({h.get('cusum_threshold') for h in honest.values() if h.get('cusum_threshold') is not None})
    lin_h = [d for d in LINEAR if d in honest]
    targets = {d: len({str(r['target']) for r in honest[d]['rows']}) for d in lin_h}
    ctrl = lambda h: plural(h['controllers'], 'controller') if h.get('controllers') else '— controllers'
    order = {m: i for i, m in enumerate(MODELS)}; prot = {'shield only': 0, 'KF/EKF only': 1, 'KF/EKF + shield (certified)': 2}
    outcomes_text = lambda d: ', '.join(f'{OUTCOME.get(k, k)} {v}' for k, v in d.items())
    base_ok = (P/'tables.json').exists()
    base_tables = res['base_pipeline']['tables']['models']
    base_success = [t['table3']['success'] for t in base_tables.values()]
    base_md = (P/'tables.md').read_text()
    base_md = base_md[base_md.index('## Table 2'):].replace('## ', '### ')

    avail = [(f'Base pipeline: {len(base_tables)} continuous models × {len(seeds)} training seeds', base_ok), ('Certificate construction cost', bool(st)),
             ('Honest runs of the certified systems', len(honest) == len(MODELS)), ('Lines of code of the certification method', bool(loc)),
             *([('Hidden-attack upper bounds and their tests', done)] if ATTACKS else [])]+([('Rotary pendulum threshold sweep', tdone)] if swept_tau else [])
    availability = ([] if all(ok for _, ok in avail) else
                    ['| Part | Data |', '|---|---|'] + [f'| {n} | {have(ok)} |' for n, ok in avail])
    DATA = 7 if ATTACKS else 6   # the data section's number (section 6, the attacks, only with them)
    md = ['# CLARITY experimental results', '',
          f'Built {res["built"]} by `case-b/results/results_payload.py` from one pipeline run\'s stage folders (listed in `results.json`). '
          'Do not edit it by hand; rerun the results stage instead. The machine-readable form of every number below is `results.json` in this folder.', '',
          'This folder holds this document, `results.json`, copies of the base-pipeline tables it reads (`base-tables.md`, `base-tables.json`, '
          '`base-per-seed.csv`) and the line counts of section 5 (`case-b-loc-by-role.json`, `case-b-loc-closure.json`).', '',
          '## Contents', '',
          '1. [Terms](#1-terms)', '2. [Summary](#2-summary)',
          '3. [Base pipeline (no attacker)](#3-base-pipeline-no-attacker)',
          '4. [Sensor-attack certificates](#4-sensor-attack-certificates)',
          '5. [Lines of code](#5-lines-of-code)', *(['6. [Hidden-attack bounds](#6-hidden-attack-bounds)'] if ATTACKS else []),
          f'{DATA}. [Data files and how to rebuild them](#{DATA}-data-files-and-how-to-rebuild-them)', '',
          '## 1. Terms', '',
          'Terms not listed here are defined in the [glossary](../../GLOSSARY.md).', '',
          '- **Models.** The five continuous models: the rotary inverted pendulum, the DC motor (speed control), the buck converter '
          '(a DC-DC power converter), the coupled tanks (two water tanks in series) and the exothermic reactor (a continuous stirred-tank '
          'reactor, CSTR). Their SysML models are in `sysml-models/uniform/`.',
          '- **Decision and hold.** At each decision the controller proposes an input (a voltage, a duty cycle, a pump voltage or a coolant '
          'temperature). The input is then held constant for one control period: the hold.',
          '- **Shield.** The first-order Taylor table shield. Before each hold it checks the proposed input against precomputed tables: an input '
          'is admitted only if the predicted state, with a bound on the prediction error, stays inside every SysML safety limit for the whole '
          'hold and ends inside a region from which a proven backup controller keeps the system safe.',
          '- **Override and refusal.** The shield overrides a proposal by replacing it with the nearest admitted input. If no input is admitted, '
          'it refuses: the episode ends, in a safe state.',
          '- **Unsafe.** An episode is unsafe if the true state leaves a SysML safety limit during a hold.',
          '- **KF and EKF.** The state estimators, which infer the plant state from the sensor readings: a Kalman filter for the linear models '
          '(rotary pendulum, DC motor, buck converter) and a fixed-gain extended Kalman filter for the coupled tanks and the reactor. A residual is the '
          'difference between a reading and the estimator\'s prediction of it.',
          '- **CUSUM detector.** A cumulative-sum test on the estimator\'s residuals. At each decision it adds the residual score minus a drift '
          '*b* and keeps the sum at zero or above; it raises an alarm when the sum exceeds the threshold τ. An alarm ends the episode safely.',
          '- **Episode outcomes.** *Completed*: the SysML completion condition was reached. *Time limit*: the episode reached its deadline. '
          '*Alarm*, *refusal* and *unsafe*: see above.',
          '- **Sensor-attack setting (Case B in the code).** ' + f'For the whole episode, {forged_text}'
          + ''.join(f'; the {NAME[m]} model has {len(facts(m)["readings"])} readings, and there every set of sensors that leaves '
                    f'{attack_spec.truthful(SPEC, m)} truthful may be forged' for m in RUN if attack_spec.truthful(SPEC, m) != one)
          + ' (`case-b/attacks/attack-spec.json`). A forged sensor reports values chosen by the attacker; a truthful sensor reports the SysML sensor '
          'reading. The attacker knows the plant, sensors, controller, shield, estimator, detector and true state.',
          '- **Certified system.** The estimator, the CUSUM detector ' + (f'(threshold τ = {", ".join(map(str, tau_cert))})' if tau_cert else '')
          + ' and the shield applied to the whole box "estimate ± certified radius", where the certified radius is a proven bound on the '
          'estimation error. Its certificate, a machine-checked proof, shows that every hold is safe, or an alarm or a refusal ends the '
          'episode, which is also safe.',
          '- **Honest run.** A run of a certified system with no attacker (evaluation, not part of certification).',
          *(['- **Hidden attack, usage and upper bound.** A hidden attack forges readings without raising the CUSUM alarm; its *usage* is the largest fraction of a SysML safety limit that the true state reaches over a hold (above 1, the episode is unsafe); an upper bound is a proof that no hidden attack exceeds a usage (`case-b/attacks/ATTACKER-AND-BOUNDS.md`).'] if ATTACKS else []),
          '- **Training and cost.** Each controller network is first fitted to a fixed teacher controller (pretraining, also called behavior '
          'cloning), then trained by proximal policy optimization (PPO), a reinforcement-learning method. *Unsafe steps* are the steps at which '
          'a SysML safety limit was violated. Peak memory is the peak resident set size (RSS) of a stage\'s process.',
          f'- **Training seeds and ±.** Each continuous model was trained with {plural(len(seeds), "random seed")} ({", ".join(map(str, seeds))}). ± is a 95% t-interval over them.', '',
          '## 2. Summary', '',
          *(availability + [''] if availability else []),
          f'- **Base pipeline:** successful final-evaluation episodes per model, over {plural(len(seeds), "seed")}: '
          + ', '.join(f'{NAME[m]} {t["table3"]["success"]}' for m, t in base_tables.items()) + '. '
          + 'Unsafe steps: ' + ', '.join(f'{NAME[m]} {t["table3"]["unsafe_steps"]}' for m, t in base_tables.items()) + '.',
          *([f'- **Hidden-attack upper bounds:** ' + '; '.join(
              f'{NAME[d]} {max(v["upper_bound"] for k, v in bounds.items() if k.startswith(d+"-") and v.get("passed"))}'
              for d in MODELS if any(k.startswith(d+'-') and v.get('passed') for k, v in bounds.items()))
              + ' (the largest over each model\'s forged sets; below 1: no hidden attack makes the model unsafe; a forged set without an established bound is listed in section 6.1).'] if ATTACKS and bounds else []),
          f'- **Honest runs (the certified systems with no attacker):** ' + '; '.join(
              f'{NAME[d]} {honest[d]["completed"]} of {honest[d]["episodes"]} completed'
              + (f', {honest[d].get("deadline", 0)} reached the time limit' if honest[d].get('deadline') else '')
              + f', {honest[d]["alarms"]} alarms, {honest[d]["refusals"]} refusals, {honest[d]["unsafe"]} unsafe' for d in MODELS if d in honest) + '.', '',
          '## 3. Base pipeline (no attacker)', '',
          f'Tables 2-4 follow the layout of the ASE 2026 paper: {len(seeds)} training seed{"s" if len(seeds) != 1 else ""} per continuous model, from the run\'s paper-tables '
          'stage (`tools/paper_tables.py` over the train and evaluate stages). The reactor model has two independent temperature sensors; '
          'its runs use both.', '',
          base_md, '',
          'The shield tables are built by the tables stage (`clarity/taylor_lookup/payload/`) before training; Table 4 excludes '
          'their construction.', '',
          '## 4. Sensor-attack certificates', '',
          '### 4.1 Certificate construction cost', '',
          f'The linear models ({", ".join(NAME[d] for d in LINEAR) or "none in this run"}) share {len(shared)} stages: the estimator bundles (each model\'s estimator and detector '
          'parameters with their exact error bounds) and the combined proof of their runtime code. Each then has its own stages: the KF synthesis, the initial error bound and the episode certificate '
          '(`case-b/certificate/compose_episode.py`), which composes the shared proof with that model\'s bundle, shield table and initial error bound. The '
          'coupled-tanks and reactor certificates are separate: the radius stage, then the certificate. Times are the wall-clock times '
          'of the run\'s stages (each stage timed in its own process, `clarity/timing.py`).', '',
          '| Stage | Covers | What it does | Wall time (s) | Peak memory (MB) |', '|---|---|---|---|---|']
    covers = lambda k: ', '.join(NAME[d] for d in LINEAR) if k.startswith('shared/') else NAME[k.split('/')[0]]
    md += [f'| {k} | {covers(k)} | {REGISTRY[k.split("/")[1]].about} | {dash(st[k].get("seconds"))} | {dash(st[k].get("peak_rss_mb"))} |'
           for k in construction]
    md += ['',
           f'The shared stages take {tot_shared} s and run once for the linear models together.', '',
           '| Model | Own certificate stages (s) | Including the shared stages (s) | Peak memory (MB) |', '|---|---|---|---|']
    md += [f'| {NAME[d]} | {v["own_seconds"]} | {v["with_shared_seconds"]} | {v["peak_rss_mb"]} |' for d, v in per_model.items()]
    md += ['', '### 4.2 Honest runs of the certified systems', '',
           'The certified system with no attacker, from the SysML default start and random SysML starts.', '',
           '- ' + '; '.join(f'{NAME[d]}: ' + (f'{targets[d]} SysML targets × {honest[d]["episodes"]//(targets[d]*honest[d].get("controllers", 1))} starts' if targets[d] > 1
                                              else f'the fixed SysML target × {honest[d]["episodes"]//honest[d].get("controllers", 1)} starts')
                              + f' for each of {plural(honest[d].get("controllers", 1), "controller")}' for d in lin_h) + '.',
           *[f'- {NAME[d]}: {ctrl(honest[d])} × '
             f'{(honest[d]["episodes"]//honest[d]["controllers"]) if honest[d].get("controllers") else "—"} episodes each.'
             for d in MODELS if d in honest and d not in lin_h], '',
           '| Model | Episodes | Completed | Time limit | Alarms | Refusals | Unsafe holds | Decisions | Shield overrides | Largest CUSUM sum | Wall time (s) |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for d in MODELS:
        h = honest.get(d)
        if h is None: md.append(f'| {NAME[d]} | missing | | | | | | | | | |'); continue
        md.append(f'| {NAME[d]} | {h["episodes"]} | {h["completed"]} | {h.get("deadline", 0)} | {h["alarms"]} | {h["refusals"]} | {h["unsafe"]} | '
                  f'{h["decisions"]} | {h["interventions"]} | {h["maximum_cusum"]} | {dash(ev.get(d, {}).get("seconds"))} |')
    md += ['', '## 5. Lines of code', '',
           'Base pipeline: section 3, Table 2 (SysML lines per model, extracted nuXmv lines and the shared infrastructure).', '',
           'Certification method: the files that the certificate programs import, directly or indirectly (their import closure), this project\'s own files only, minus the base '
           'pipeline\'s shared infrastructure, grouped by role. Files in the closure that are not part of the method are counted separately.', '',
           '| Part | Lines | Code lines | Files |', '|---|---|---|---|']
    total = 0
    for k, v in loc.items():
        md.append(f'| {k} | {v["lines"]} | {v["code"]} | {len(v["files"])} |')
        if not k.startswith('excluded'): total += v['lines']
    md += ['', f'Certification method total: {total} lines. Per-file counts: `case-b-loc-by-role.json`, `case-b-loc-closure.json`.', '']
    six = len(md)   # section 6, dropped below for a run without attacks
    from clarity.methods import recovery as _method
    holds = lambda d: 'its controller' if _method(d) == 'offset' else 'any controller'
    def forged_names(d, f):
        if d in __import__('clarity.methods', fromlist=['linear_models']).linear_models():
            from clarity.design import load as design_file
            names = [m_[0] for m_ in design_file(d)['kf']['measurements']]
        else:
            names = run_attacks.readings(d)
        return ', '.join(names[i] for i in f)
    md += ['## 6. Hidden-attack bounds', '',
           'For each model and set of forged readings, an upper bound on the usage of a hidden attack: the largest fraction of a SysML '
           'safety limit that the true state can reach while no decision raises the CUSUM alarm (forward reachability over a grid of cells, '
           'every hidden attack, rounding error and estimation error covered; `case-b/attacks/ATTACKER-AND-BOUNDS.md`, assumptions in '
           '`case-b/attacks/BOUNDS-ASSUMPTIONS.md`). A bound is reported only when the reached set closes and its coverage test finds no '
           'sampled state outside the reached cells. Evidence, not part of certification.', '',
           '### 6.1 Upper bounds', '',
           '| Model | Forged readings | Upper bound on usage | Below 1 (no hidden attack is unsafe) | Holds for | Reached cells | Coverage test: states outside |', '|---|---|---|---|---|---|---|']
    for k, v in sorted(bounds.items(), key=lambda kv: (order.get(kv[0].split('-')[0], 9), kv[0])):
        d = k.split('-')[0]
        if not v.get('passed'):
            md.append(f'| {NAME[d]} | {k} | **not established**: {v.get("reason", "")} | | | | |'); continue
        claim = f' ({v["starts"]} starts)' if v.get('starts') else ''
        md.append(f'| {NAME[d]}{claim} | {forged_names(d, v["forged"])} | {v["upper_bound"]:.4f} | {"yes" if v["upper_bound"] < 1 else "**no**"} | {holds(d)} | {dash(v.get("cells"))} | {v["cover"].get("outside", "—")} |')
    md += ['', '### 6.2 Tests of the bound programs against the runtime', '',
           '| Run | Result |', '|---|---|']
    for k, v in sorted(checks.items(), key=lambda kv: (order.get(kv[0].split('-')[0].split('.')[0], 9), kv[0])):
        md.append(f'| {k} | {"passed" if v.get("passed") else "**failed**: "+v.get("reason", "")} |')
    sw = SPEC['sweeps']['pendulum_tau']
    md += [] if not swept_tau else ['', '### 6.3 Rotary pendulum threshold sweep', '',
           'Lower bounds: at each absolute threshold τ, the largest usage of the attacks `linear_twin.py search` found and replayed on the '
           'runtime, KF only and KF + shield with the box radius R(τ) exactly optimal for that τ (`case-b/results/tau_sweep_radius.py`); '
           f'every forged set, the default start and {sw["starts"]} random SysML starts.', '',
           '| τ | Protection | Lower bound on usage | Worst forged readings | Its outcome |', '|---|---|---|---|---|']
    for r in tsw:
        md.append(f'| {r["tau"]} | {PROTECTION.get(r["mode"], r["mode"])} | {r["lower_bound"]:.4f} | {forged_names(SWEPT[0], r["worst"]["forged"])} | {r["worst"]["outcome"]} |')
    if not ATTACKS:
        del md[six:]; md.append('')
    src = res['attacks']['source']
    md += ['', f'## {DATA}. Data files and how to rebuild them', '',
           '| Data | Where | Built by |', '|---|---|---|',
           '| Base pipeline tables, per-seed data and selected controllers | the paper-tables stage (copied here as `base-*`) | `tools/paper_tables.py` |',
           '| Certificates, initial error bounds, radii, honest-run summaries and stage timings | the sensor-attack stages (`<model>/certificate`, '
           '`start-error`, `radius`, `honest`; `<folder>.time`) | `pipeline.py --stages certificate,honest` |',
           *([f'| Hidden-attack bounds, tests and the threshold sweep (each run\'s result.json and the programs\' JSON lines) | the attacks stages (`{src}/`; `<run>/` is the pipeline run folder) | `case-b/attacks/run_attacks.py` |'] if ATTACKS else []),
           '| Lines of code | `case-b-loc-*.json` here | `case-b/results/cert_loc.py` |',
           '| This document and `results.json` | the results stage; record-results copies it into `experiments/results_payload/` | '
           '`pipeline.py --stages results,record-results` |', '',
           'Every stage folder read is listed in `results.json` (`stages`).', '',
           ]
    (OUT/'results.json').write_text(json.dumps(res, indent=1))
    (OUT/'README.md').write_text('\n'.join(md)+'\n'); print('\n'.join(md))


if __name__ == '__main__':
    main()
