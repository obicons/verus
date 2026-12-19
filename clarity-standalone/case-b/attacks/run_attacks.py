"""The pipeline's attack runs: the hidden-attack upper bounds, their tests and the pendulum
threshold sweep (the programs of ATTACKER-AND-BOUNDS.md), every setting from attack-spec.json
(section 'bounds' and sweeps.pendulum_tau). No attack quantity is written here.

Batteries (--batteries):
- 'bounds' ('all'): per model, the tests of the programs against the runtime and the upper bound
  of every forged set (attack_spec.forged_sets of the SysML readings and the truthful count);
- 'tau-sweep' (named only): the pendulum's lower bounds over the sweep's thresholds tau, KF only
  and KF + shield at the exact radius R(tau).

The runs of a model (--list: name, cpus, needs), each its own invocation (--part):
- pendulum, motor, buck: '<m>-check' (the programs' copies of the runtime loop give the runtime's
  executed inputs: linear_twin.py check, certified and KF only, and for the buck hidden_attack.py
  check); per forged set '<m>-bound-<set>': the motor and pendulum shield_bound.py error, contain
  and table tests then its closure; the buck invariant_bound.py closure for each start claim;
- tanks, reactor: '<m>.radius' (tanks_radius.py check: each forged reading's radius and box radius),
  '<m>-tests' (tanks_bound.py or reactor_bound.py flow and shield), and per forged reading
  '<m>-bound-<F>': the closure with that box radius, the coverage of the reached cells by the radius
  proof (tanks_radius.py cover), and while cells are uncovered the joint search of radius and
  reached cells (tanks_radius.py search, closure again) until the box radius stops growing;
- the sweep: 'pendulum-tau.radius' (tau_sweep_radius.py: R(tau)), per tau and protection
  'pendulum-tau-<tau>-<kf-none|certified>' (linear_twin.py search over every forged set and start)
  and 'pendulum-tau-sweep', which collects them.

A run passes only when every test passes and the bound is established (the closure closes, its
coverage test finds no state outside the reached cells); it writes <output>/<part>/result.json
(passed, and the bound or the reason it is not established) and the programs' JSON lines
(<step>.jsonl). A failed test or a bound not established is a result, not an error: the run
finishes (<output>/status.log ends with ALL-DONE) and the results document reports it; only an
error of this runner stops the run.

usage: run_attacks.py --model M --list [--batteries all|bounds|tau-sweep,...]
       run_attacks.py --model M --part NAME --output DIR --spec FILE --certificates DIR [--bundles DIR]
                      [--controllers DIR] [--need RUN=DIR ...]
--certificates: the certificate stage's folder (episode-<model>-<tag> for the linear models);
--bundles: the linear models' bundles; the tanks and reactor radius file comes from
CLARITY_RADIUS_FILE, the linear controllers from CLARITY_<MODEL>_POLICIES and the run's seed from
CLARITY_CONTROLLER_SEED (the battery stage sets them). The programs run in the run's tree, which
holds its generated tables."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import attack_spec

S = casebpaths.REPO
LINEAR, EKF = ('pendulum', 'motor', 'buck'), ('tanks', 'reactor')
BATTERIES = 'bounds'          # the batteries of every model ('all')
OPTIONAL = 'tau-sweep'        # named only: the pendulum's threshold sweep
SWEEP = 'pendulum-tau-sweep'
# bit-identical arithmetic on every machine (OpenBLAS kernels pinned; ATTACKER-AND-BOUNDS.md section 6)
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OPENBLAS_CORETYPE='Haswell', OPENBLAS_L2_SIZE='256',
           PYTHONDONTWRITEBYTECODE='1')
PATHS = {}


class Failed(Exception):
    pass


def selected(batteries):
    """The batteries a --batteries value names: 'all' is BATTERIES; OPTIONAL ones only when named."""
    names = [b for b in batteries.split(',') if b]
    return (set(BATTERIES.split(',')) if 'all' in names else set()) | {b for b in names if b != 'all'}


def readings(model):
    from clarity.uniform_model import readings as fields
    return fields(model)


def channels(model):
    """The readings an attacker forges: a linear model's KF measurements (design file kf.measurements, the
    rows of its residual covariance S, as hidden_attack.setup counts them); an EKF model's SysML readings."""
    if model in LINEAR:
        from clarity.design import load
        return len(load(model)['kf']['measurements'])
    return len(readings(model))


def forged(spec, model):
    """Every forged set of the model (the threat model's truthful count against its forgeable readings)."""
    return attack_spec.forged_sets(channels(model), attack_spec.truthful(spec, model))


def label(s):
    return '-'.join(map(str, s))


def parts(spec, model, batteries, shard=0):
    """The independent runs of the model's batteries: {name: (cpus, needs)} (module docstring).
    shard: unused (every run is one program sequence)."""
    want = selected(batteries); out = {}
    if model not in (*LINEAR, *EKF):
        raise ValueError('no attack runs for '+model)
    b = spec['bounds']['models'][model]
    if 'bounds' in want:
        if model in LINEAR:
            out[f'{model}-check'] = (1, [])
            for s in forged(spec, model):
                if model == 'buck':
                    for starts in b['starts']:
                        out[f'buck-bound-{label(s)}-{starts}'] = (b['cpus'], [])
                else:
                    out[f'{model}-bound-{label(s)}'] = (b['cpus'], [])
        else:
            out[f'{model}.radius'] = (b['radius_cpus'], []); out[f'{model}-tests'] = (1, [])
            for s in forged(spec, model):
                out[f'{model}-bound-{label(s)}'] = (b['cpus'], [f'{model}.radius'])
    sw = spec['sweeps']['pendulum_tau']
    if 'tau-sweep' in want and model == sw['model']:
        out['pendulum-tau.radius'] = (1, []); runs = []
        for t in sw['taus']:
            for mode in ('kf-none', 'certified'):
                n = f'pendulum-tau-{t}-{mode}'; out[n] = (sw['workers'], ['pendulum-tau.radius'] if mode == 'certified' else []); runs.append(n)
        out[SWEEP] = (1, ['pendulum-tau.radius', *runs])
    return out


def reported(name):
    """A run the results read (not a step of one)."""
    return '.' not in name


# -- program calls ----------------------------------------------------------------------------

def call(folder, step, program, args, status):
    """One program run in the run's tree: its JSON lines into <step>.jsonl (other output into
    <step>.log), its time and memory into <step>.time; returns the merged JSON objects (later keys
    win) and the list of lines."""
    from clarity.timing import run_timed   # wall time and peak memory, on Linux and macOS
    argv = [str(HERE/program) if program.endswith('.py') and '/' not in program else str(S/program), *map(str, args)]
    t = time.time()
    with open(folder/f'{step}.out', 'w') as out, open(folder/f'{step}.log', 'w') as log:
        rc = run_timed([sys.executable, *argv], folder/f'{step}.time', stdout=out, stderr=log, cwd=S, env=ENV)
    lines, merged = [], {}
    with open(folder/f'{step}.jsonl', 'w') as js, open(folder/f'{step}.log', 'a') as log:
        for line in (folder/f'{step}.out').read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                log.write(line+'\n'); continue
            js.write(line+'\n'); lines.append(row)
            if isinstance(row, dict): merged.update(row)
    (folder/f'{step}.out').unlink()
    with open(status, 'a') as f: f.write(f'{folder.name}/{step} rc={rc} {time.strftime("%H:%M:%S")} ({time.time()-t:.0f} s)\n')
    if rc:
        raise Failed(f'{step}: {program} exited {rc} (log {folder/(step+".log")})')
    return merged, lines


def need(merged, path, step):
    """merged[path] (dotted); a missing key is a failure (the program did not report it)."""
    node = merged
    for k in path.split('.'):
        if not isinstance(node, dict) or k not in node:
            raise Failed(f'{step}: no {path} in its output')
        node = node[k]
    return node


def require(ok, message):
    if not ok:
        raise Failed(message)


def linear_args(model):
    cert = episode(model); bundles = PATHS['bundles']
    return ['--device', model, '--run', cert, '--parent', bundles/model/'synthesis', '--bundles', bundles]


def episode(model):
    """The model's certificate folder in the certificate stage's folder (episode-<model>-<tag>)."""
    found = sorted(PATHS['certificates'].glob(f'episode-{model}-*'))
    if len(found) != 1:
        raise Failed(f'one certificate folder episode-{model}-<tag> expected in {PATHS["certificates"]}, found {len(found)}')
    return found[0]


def art(folder, model):
    """shield_bound.py reads its inputs from a run layout (--art: <art>/<m>/certificate/episode-<m>-cb1117,
    <art>/shared/bundles/bundles): links to this run's certificate and bundles in that layout."""
    a = folder/'art'; (a/model/'certificate').mkdir(parents=True, exist_ok=True); (a/'shared'/'bundles').mkdir(parents=True, exist_ok=True)
    link = a/model/'certificate'/f'episode-{model}-cb1117'
    if not link.exists(): link.symlink_to(episode(model))
    bl = a/'shared'/'bundles'/'bundles'
    if not bl.exists(): bl.symlink_to(PATHS['bundles'])
    return a


def check_rows(rows, decisions, step, exact_outcomes):
    """The twin checks: no input mismatch in any plan, and the same outcome (a twin row that stopped at
    --decisions may report 'deadline' where the runtime went on)."""
    plans = [r for r in rows if isinstance(r, dict) and 'first_input_mismatch' in r]
    require(plans, f'{step}: no plan rows')
    for r in plans:
        require(r['first_input_mismatch'] is None, f'{step}: plan {r.get("plan")} forged {r.get("forged")}: input mismatch at decision {r["first_input_mismatch"]}')
        same = r['twin']['outcome'] == r['runtime']['outcome'] or (not exact_outcomes and r['twin']['decisions'] == decisions)
        require(same, f'{step}: plan {r.get("plan")} forged {r.get("forged")}: twin {r["twin"]["outcome"]}, runtime {r["runtime"]["outcome"]}')
    return dict(plans=len(plans), decisions=sum(r['twin']['decisions'] for r in plans))


# -- the runs ---------------------------------------------------------------------------------

def run_check(spec, model, folder, status):
    b = spec['bounds']['models'][model]; c = spec['bounds']['check']; out = {}
    start = ['--start', *b['test_start']] if b.get('test_start') else []
    ref = ['--ref', b['ref']] if b.get('ref') is not None else []
    decisions = b.get('check_decisions', c['decisions'])
    for mode in ('certified', 'kf-none'):
        _, rows = call(folder, f'check-{mode}', 'linear_twin.py', ['check', *linear_args(model), '--mode', mode, '--plans', c['plans'],
                                                                   '--decisions', decisions, *start, *ref], status)
        out[mode] = check_rows(rows, decisions, f'check-{mode}', exact_outcomes=not start)
    if model == 'buck':
        _, rows = call(folder, 'check-hidden', 'hidden_attack.py', ['check', '--device', 'buck', '--run', episode('buck'), '--parent', PATHS['bundles']/'buck'/'synthesis',
                                                                    '--bundles', PATHS['bundles'], '--plans', c['plans'], '--decisions', decisions], status)
        out['hidden_attack'] = check_rows(rows, decisions, 'check-hidden', exact_outcomes=True)
    return dict(passed=True, checks=out)


def run_shield_bound(spec, model, s, folder, status, cpus):
    """The motor or pendulum bound of forged set s: the error, contain and table tests, then the closure."""
    b = spec['bounds']['models'][model]; t = spec['bounds']['tests']; a = art(folder, model); env = dict(SB_SOUND='1')
    base = ['--device', model, '--art', a, '--forged', ','.join(map(str, s)), '--procs', cpus, *(['--eh-certificate'] if b.get('eh_certificate') else [])]
    start = ['--start', *b['test_start']] if b.get('test_start') else []
    ref = ['--ref', b['ref']] if b.get('ref') is not None else []
    ENV.update(env)
    tests = {}
    m, _ = call(folder, 'error', 'shield_bound.py', ['error', *base, '--plans', t['plans'], '--decisions', t['decisions'], *start, *ref], status)
    require(need(m, 'error_test.inside', 'error') is True, f'error test: centre error outside its bound ({m["error_test"]})'); tests['error'] = m['error_test']
    m, _ = call(folder, 'contain', 'shield_bound.py', ['contain', *base, '--plans', t['plans'], '--decisions', t['decisions'], *start, *ref], status)
    require(need(m, 'contain_test.violations', 'contain') == 0, f'contain test: {m["contain_test"]["violations"]} violations'); tests['contain'] = m['contain_test']
    m, _ = call(folder, 'table', 'shield_bound.py', ['table', *base], status)
    require(need(m, 'table_test.violations', 'table') == 0, f'table test: {m["table_test"]["violations"]} violations'); tests['table'] = m['table_test']
    m, _ = call(folder, 'closure', 'shield_bound.py', ['closure', *base, '--size', *b['size'], '--check-plans', b['check_plans'],
                                                       '--decisions', b['decisions'], *start, *ref, '--check-search', b['check_search']], status)
    return established(m, 'closure', forged=list(s), tests=tests)


def established(m, step, **extra):
    """The bound of a closure's output: its invariant closes and its coverage test finds no state outside."""
    inv, U, outside = need(m, 'result.invariant', step), need(m, 'result.U', step), need(m, 'cover_test.outside', step)
    require(inv is True, f'{step}: the reached set did not close (invariant {inv})')
    require(outside == 0, f'{step}: the coverage test found {outside} states outside the reached cells')
    # passed: the bound is proven; below_one: it also shows that no hidden attack makes the model unsafe
    return dict(passed=True, upper_bound=U, below_one=U < 1, cells=m['result'].get('cells'), cover=m['cover_test'], **extra)


def run_buck_bound(spec, s, starts, folder, status, cpus):
    b = dict(spec['bounds']['models']['buck']); b.update(b.get('by_starts', {}).get(starts, {}))   # the claim's own settings
    m, _ = call(folder, 'closure', 'invariant_bound.py', ['closure', *linear_args('buck'), '--forged', s[0], '--size', *b['size'], '--book', 'bitmap',
                                                           '--kernel', 'sound', '--eps-tanh', spec['bounds']['eps_tanh'], '--starts', starts,
                                                           '--check-plans', b['check_plans'], '--max-cells', b['max_cells'], '--procs', cpus], status)
    return established(m, 'closure', forged=list(s), starts=starts)


def true_cell(b):
    """reactor_bound.py's true-cell rule (bounds.models.reactor.true_cell)."""
    return ['--true-cell'] if b.get('true_cell') else []


def ekf_program(model):
    return 'tanks_bound.py' if model == 'tanks' else 'reactor_bound.py'


def radius_file():
    f = os.environ.get('CLARITY_RADIUS_FILE')
    if not f or not Path(f).is_file():
        raise Failed('CLARITY_RADIUS_FILE (the run\'s radius file) is required')
    return Path(f)


def model_args(model):
    return ['--model', 'reactor'] if model == 'reactor' else []


def run_ekf_radius(spec, model, folder, status, cpus):
    _, rows = call(folder, 'radius', 'tanks_radius.py', ['check', *model_args(model), '--envelope', radius_file(), '--procs', cpus], status)
    res = {str(r['result']['forged']): r['result'] for r in rows if isinstance(r, dict) and 'result' in r}
    for s in forged(spec, model):
        F = str(s[0]); require(F in res, f'radius: no result for forged reading {F}')
        require(res[F]['closed'] is True, f'radius: the windows of forged reading {F} do not close')
    (folder/'radius.json').write_text(json.dumps(res, indent=1)+'\n')
    return dict(passed=True, radius=res)


def run_ekf_tests(spec, model, folder, status):
    t = spec['bounds']['tests']; R = radius_file(); out = {}
    m, _ = call(folder, 'flow', ekf_program(model), ['flow', '--radius', R, '--samples', t['samples']], status)
    f = need(m, 'flow_test', 'flow')
    require(f.get('violations', f.get('cell_violations', 0)) == 0 and f.get('point_violations', 0) == 0, f'flow test: {f}'); out['flow'] = f
    m, _ = call(folder, 'shield', ekf_program(model), ['shield', '--radius', R, '--samples', t['samples'], *true_cell(spec['bounds']['models'][model])], status)
    require(need(m, 'shield_test.violations', 'shield') == 0, f'shield test: {m["shield_test"]}'); out['shield'] = m['shield_test']
    return dict(passed=True, tests=out)


def run_ekf_bound(spec, model, s, folder, status, cpus, needs):
    """The bound of forged reading F: closure with its box radius, then coverage by the radius proof; while
    cells are uncovered, the joint search (radius over the reached cells, closure with the new box radius)."""
    b = spec['bounds']['models'][model]; R = radius_file(); F = s[0]
    radius = json.loads(needed(needs, f'{model}.radius', 'radius.json').read_text())
    hyp = list(radius[str(F)]['radius'])   # the search of this forged reading alone (tanks_radius --forged)
    box = list(radius[str(F)]['box_radius']); rounds = []
    for r in range(b['joint_rounds']+1):
        omega = folder/f'reached-{r}.npy'
        m, _ = call(folder, f'closure-{r}', ekf_program(model), ['closure', '--radius', R, '--size', *b['size'], '--forged', F, '--eh', *box, *true_cell(b),
                                                                 '--check-episodes', b['check_episodes'], '--procs', cpus, '--save', omega], status)
        result = established(m, f'closure-{r}', forged=[F], box_radius=box)
        # the cover's grid is the closure's (tanks_radius.closure_grid, from the SysML)
        c, _ = call(folder, f'cover-{r}', 'tanks_radius.py', ['cover', *model_args(model), '--envelope', R, '--reached', omega, '--size', *b['size']], status)
        uncovered = need(c, 'cover.outside_start_cells', f'cover-{r}'); rounds.append(dict(box_radius=box, upper_bound=result['upper_bound'], uncovered=uncovered))
        if uncovered == 0:
            return dict(result, rounds=rounds)
        if r == b['joint_rounds']:
            break
        # the joint search: the radius whose windows close over the recovery and the reached cells
        _, rows = call(folder, f'search-{r}', 'tanks_radius.py', ['search', *model_args(model), '--envelope', R, '--reached', omega, '--size', *b['size'],
                                                                  '--forged', F, '--hyp', *hyp, '--procs', cpus], status)
        found = [x['result'] for x in rows if isinstance(x, dict) and 'result' in x and x['result'].get('forged') == F]
        require(found and found[-1]['closed'], f'search-{r}: the joint radius search did not close for forged reading {F}')
        new = found[-1]['box_radius']
        if all(n <= o for n, o in zip(new, box)):
            return dict(result, rounds=rounds, joint=dict(radius=found[-1]['radius'], box_radius=new))
        hyp = list(found[-1]['radius'])
        box = [max(n, o) for n, o in zip(new, box)]
    raise Failed(f'the joint search of forged reading {F} did not converge in {b["joint_rounds"]} rounds: {rounds}')


def needed(needs, run, name):
    """A file of a run this one needs; that run not established: this one is not either."""
    r = needs[run]/run
    if not json.loads((r/'result.json').read_text()).get('passed'):
        raise Failed(f'{run}, which this run needs, is not established')
    return r/name


def run_tau_radius(spec, folder, status):
    call(folder, 'radius', 'case-b/results/tau_sweep_radius.py', ['--certificate', episode('pendulum'), '--sweep', folder, '--spec', PATHS['spec']], status)
    return dict(passed=True, radius_by_tau=json.loads((folder/'radius-by-tau.json').read_text()))


def run_tau(spec, t, mode, folder, status, cpus, needs):
    """The sweep's lower bounds at tau t for one protection: linear_twin.py search over every forged set
    and start (the default start and sweeps.pendulum_tau.starts random SysML starts)."""
    sw = spec['sweeps']['pendulum_tau']; q = sw['search']; extra = []
    if mode == 'certified':
        R = json.loads(needed(needs, 'pendulum-tau.radius', 'radius-by-tau.json').read_text())['taus'][str(t)]
        extra = ['--radius', ','.join(map(repr, R))]
    jobs = [(s, i) for s in forged(spec, 'pendulum') for i in range(sw['starts']+1)]
    def one(job):
        s, i = job; step = f'search-{label(s)}-{i}'
        call(folder, step, 'linear_twin.py', ['search', *linear_args('pendulum'), '--sets', ','.join(map(str, s)), '--random-starts', sw['starts'],
                                              '--start-index', i, '--mode', mode, '--tau', t, *extra, '--lam', q['lam'], '--generations', q['generations'],
                                              '--onset-step', q['onset_step'], '--refine', q['refine'], '--seeds', q['seeds'], '--refine-window', q['refine_window'],
                                              '--output', folder/f'{step}-result.jsonl'], status)
        rows = [json.loads(l) for l in (folder/f'{step}-result.jsonl').read_text().splitlines()]
        require(rows, f'{step}: no result row')
        return dict(forged=list(s), start=i, peak=rows[-1]['runtime']['peak'], outcome=rows[-1]['runtime']['outcome'])
    with ThreadPoolExecutor(cpus) as pool:
        found = list(pool.map(one, jobs))
    worst = max(found, key=lambda r: r['peak'])
    return dict(passed=True, tau=t, mode=mode, lower_bound=worst['peak'], worst=worst, searches=found)


def run_sweep(spec, folder, needs):
    rows = []
    for n, d in needs.items():
        r = json.loads((d/n/'result.json').read_text())
        if 'lower_bound' in r: rows.append(dict(tau=r['tau'], mode=r['mode'], lower_bound=r['lower_bound'], worst=r['worst']))
    return dict(passed=True, sweep=sorted(rows, key=lambda r: (r['tau'], r['mode'])))


def run_part(spec, model, part, output, status, needs, cpus):
    folder = output/part; folder.mkdir()
    if part == f'{model}-check':
        return run_check(spec, model, folder, status)
    if part == f'{model}.radius':
        return run_ekf_radius(spec, model, folder, status, cpus)
    if part == f'{model}-tests':
        return run_ekf_tests(spec, model, folder, status)
    if part == 'pendulum-tau.radius':
        return run_tau_radius(spec, folder, status)
    if part == SWEEP:
        return run_sweep(spec, folder, needs)
    if part.startswith('pendulum-tau-'):
        rest = part[len('pendulum-tau-'):]; t, _, mode = rest.partition('-')
        sw = spec['sweeps']['pendulum_tau']; tau = next(x for x in sw['taus'] if str(x) == t)
        return run_tau(spec, tau, mode, folder, status, cpus, needs)
    for s in forged(spec, model):
        if model == 'buck':
            for starts in spec['bounds']['models']['buck']['starts']:
                if part == f'buck-bound-{label(s)}-{starts}': return run_buck_bound(spec, s, starts, folder, status, cpus)
        elif part == f'{model}-bound-{label(s)}':
            return (run_shield_bound(spec, model, s, folder, status, cpus) if model in LINEAR else run_ekf_bound(spec, model, s, folder, status, cpus, needs))
    raise Failed('unknown run '+part)


def record(status, line):
    with open(status, 'a') as f: f.write(line+'\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path); ap.add_argument('--spec', type=Path, default=attack_spec.PATH)
    ap.add_argument('--model', required=True, help='pendulum, motor, buck, tanks or reactor')
    ap.add_argument('--batteries', default='all', help=f'all (= {BATTERIES}) or some of them; {OPTIONAL} only when named (all,{OPTIONAL})')
    ap.add_argument('--list', action='store_true', help='print the runs of the model\'s batteries (name, cpus, needs) as JSON and stop')
    ap.add_argument('--part', help='the run to do (one of --list)')
    ap.add_argument('--shard-cpus', type=int, default=0, help='unused (every run is one program sequence)')
    ap.add_argument('--need', action='append', default=[], metavar='RUN=DIR', help='the folder of a run this one reads (its needs in --list), in order')
    ap.add_argument('--starts', type=int, default=None, help='unused (the starts are attack-spec settings)')
    ap.add_argument('--limit', type=int, default=0, help='unused')
    ap.add_argument('--default-start-only', action='store_true', help='unused')
    ap.add_argument('--certificates', type=Path, help='the certificate stage\'s folder (episode-<model>-<tag> for the linear models)')
    ap.add_argument('--bundles', type=Path, help='the linear models\' bundles (required with a linear model)')
    ap.add_argument('--controllers', type=Path, help='the controllers folder (the programs read the linear ones from CLARITY_<MODEL>_POLICIES)')
    a = ap.parse_args()
    spec = attack_spec.load(a.spec); table = parts(spec, a.model, a.batteries)
    if a.list:
        print(json.dumps([dict(name=n, cpus=c, needs=d) for n, (c, d) in table.items()])); return
    if a.part not in table: ap.error(f'--part: one of {", ".join(table)}')
    if a.output is None or a.certificates is None: ap.error('--output and --certificates are required with --part')
    if a.model in LINEAR and a.bundles is None: ap.error('--bundles is required with '+a.model)
    PATHS.update({k: getattr(a, k).resolve() for k in ('certificates', 'bundles', 'controllers') if getattr(a, k) is not None}); PATHS['spec'] = a.spec.resolve()
    a.output = a.output.resolve(); a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'tmp').mkdir(); ENV['TMPDIR'] = str(a.output/'tmp')
    needs = {n: Path(d) for n, _, d in (x.partition('=') for x in a.need)}
    if list(needs) != table[a.part][1]:
        ap.error(f'--need: the folders of {", ".join(table[a.part][1]) or "no runs"}, in order')
    status = a.output/'status.log'; cpus = table[a.part][0]
    try:
        result = run_part(spec, a.model, a.part, a.output, status, needs, cpus)
    except Failed as e:   # a test that fails or a bound not established is a result: recorded, reported, the run finishes
        (a.output/a.part).mkdir(exist_ok=True)
        (a.output/a.part/'result.json').write_text(json.dumps(dict(part=a.part, passed=False, reason=str(e), spec_sha256=spec['sha256']), indent=1)+'\n')
        record(status, f'not established {a.part}: {e} {time.strftime("%H:%M:%S")}')
        record(status, f'ALL-DONE {time.strftime("%H:%M:%S")} spec {spec["sha256"]} (not established)')
        print(f'{a.part}: not established: {e}', file=sys.stderr)
        return
    (a.output/a.part/'result.json').write_text(json.dumps(dict(part=a.part, **result, spec_sha256=spec['sha256']), indent=1)+'\n')
    record(status, f'ALL-DONE {time.strftime("%H:%M:%S")} spec {spec["sha256"]}')


if __name__ == '__main__':
    main()
