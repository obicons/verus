"""The sensor-attack (Case B) stages.

Which stages a model has follows from its SysML: affine #ContinuousHold rates give a KF
(bundle, combined proof, initial error bound, episode certificate), nonlinear rates a
fixed-gain EKF (estimation radius, certificate). Every model then has honest runs, attack
batteries (opt-in: --batteries) and the copy into the certificates of record. Each stage runs the existing
Case B program with the pipeline's run folders as its inputs and outputs.

Settings: the design file (section case_b: the initial error bound, the honest-run counts
and seeds, the certificates' evidence runs), the attacker settings file
(case-b/attacks/attack-spec.json, or --attack-settings FILE, with --attack-set KEY=VALUE
overrides: the attack-spec stage writes the effective settings into its folder, and the attack
programs read them from there) and the command line (workers, attack batteries and their
lengths, controllers given in place of the trained ones)."""
import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from clarity.paths import ROOT, located, record_copy, record_ignore, shown
from . import Stage, StageError, register, sha
from clarity.methods import recovery

# The file-name prefix of each nonlinear recovery method's Case B programs (case-b/certificate/<prefix>_*.py).
PROGRAMS = {'concave': 'tanks', 'exp-inverse': 'reactor'}


def programs(model):
    method = recovery(model)
    if method not in PROGRAMS:
        raise StageError(f'{model}: no Case B programs for the {method} method')
    return PROGRAMS[method]

CASE_B = ROOT/'case-b'
SPEC = CASE_B/'attacks/attack-spec.json'
LINEAR_PROOF_MODELS = tuple(__import__('clarity.methods', fromlist=['linear_models']).linear_models())   # the KF bundles the combined proof reads: the models with affine SysML rates
for _p in (ROOT/'sysml-models', ROOT/'rl', ROOT/'case-b/attacks'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))


@lru_cache(None)
def kind(model):
    """'kf' when the SysML #ContinuousHold rates are affine in the state and input, else 'ekf'
    (clarity.methods.estimator)."""
    from clarity.methods import estimator
    return estimator(model)


@lru_cache(None)
def state_fields(model):
    from clarity.uniform_model import load, model_path
    return [k.split('::')[-1] for k in load(model_path(model)).state_keys]


def design(model):
    from clarity.design import load
    return load(model).get('case_b', {})


def tag():
    return json.loads(SPEC.read_text())['certificates']['tag']


def is_kf(ctx): return ctx.model != 'shared' and kind(ctx.model) == 'kf'
def is_ekf(ctx): return ctx.model != 'shared' and kind(ctx.model) == 'ekf'


def environment(out, **extra):
    tmp = out/'tmp'; tmp.mkdir(exist_ok=True)
    return dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                TMPDIR=str(tmp), **{k: str(v) for k, v in extra.items()})


def program(out, name, argv, env, cwd=ROOT):
    """Run one Case B program, timed (clarity.timing: <name>.time); its output goes to <name>.log."""
    from clarity.timing import run_timed
    with open(out/f'{name}.log', 'w') as log:
        rc = run_timed([sys.executable, *map(str, argv)], out/f'{name}.time', stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if rc:
        tail = (out/f'{name}.log').read_text().splitlines()[-15:]
        raise StageError(f'{name} failed (rc={rc}); last lines of {out/name}.log:\n'+'\n'.join(tail))


def cleanup(out):
    shutil.rmtree(out/'tmp', ignore_errors=True)


def runs_outside(ctx):
    if ctx.runs.resolve().is_relative_to(ROOT):
        raise StageError('the Case B programs refuse outputs inside the source they check; give --output outside '+str(ROOT))


def common_inputs(ctx):
    return [ctx.sysml, SPEC]


# -- controllers ----------------------------------------------------------------------

def policy_override(ctx):
    for item in (ctx.args.policies or '').split(','):
        if '=' in item and item.split('=', 1)[0] in (ctx.model, ctx.pipeline_name):
            return Path(item.split('=', 1)[1]).resolve()
    return None


def seeds(ctx):
    return [int(s) for s in str(ctx.args.seeds or ctx.args.seed).split(',')]


def run_controllers(ctx, out, upstream):
    """The controllers the Case B stages run: the pipeline's trained ones, one per seed, or a
    folder given with --policies MODEL=DIR. Names as the Case B programs read them."""
    given = policy_override(ctx)
    files = {}
    if given is not None:
        files = {p.name: sha(p) for p in sorted(given.glob('*.npz'))}
        (out/'controllers.json').write_text(json.dumps(dict(folder=shown(given), files=files), indent=1)+'\n')
        return dict(given=shown(given), controllers=len(files))
    folder = out/'controllers'; folder.mkdir()
    for s in seeds(ctx):
        best = upstream[(ctx.model, f'train@{s}')]/'run/best.npz'
        name = f'{ctx.model}-{s}.npz' if kind(ctx.model) == 'kf' else f'seed-{s}.npz'
        (folder/name).symlink_to(os.path.relpath(best, folder))   # relative: the run folder can move
        files[name] = sha(best)
    (out/'controllers.json').write_text(json.dumps(dict(folder=shown(folder), files=files), indent=1)+'\n')
    return dict(controllers=len(files))


def controllers_folder(upstream, model):
    return located(json.loads((upstream[(model, 'controllers')]/'controllers.json').read_text())['folder'])


def controller_environment(upstream, model, seed):
    """The controllers folder and the --seed whose controller the linear models' programs run."""
    folder = controllers_folder(upstream, model)
    linear = {f'CLARITY_{model.upper()}_POLICIES': folder} if kind(model) == 'kf' else {}
    return linear | dict(CLARITY_CONTROLLER_SEED=seed)


def controllers_needs(ctx):
    if policy_override(ctx) is not None:
        return []
    return [(ctx.model, f'train@{s}') for s in seeds(ctx)]


def controllers_parameters(ctx):
    given = policy_override(ctx)
    return dict(policies=str(given)) if given is not None else dict(seeds=seeds(ctx))


register(Stage('controllers', run_controllers, needs=controllers_needs, parameters=controllers_parameters,
               about='the trained controllers the sensor-attack stages use (one per seed)'))


# -- the linear models: bundles, combined proof, initial error bound, certificate ------

def run_kf_synthesis(ctx, out, upstream):
    program(out, 'kf-synthesis', ['-m', 'clarity.verification.kf_synthesis', '--device', ctx.model, '--output', out/'synthesis',
                                  '--workers', ctx.args.workers], environment(out, PYTHONPATH=f"{ROOT}:{ROOT/'rl'}:{ROOT/'sysml-models'}"))
    cleanup(out)
    setup = json.loads((out/'synthesis/setup.json').read_text())
    return dict(drift=setup['config']['cusum_drift'], rule=setup['drift_rule'])


register(Stage('kf-synthesis', run_kf_synthesis, applies=is_kf, needs=lambda ctx: [(ctx.model, 'tables')],
               design=('kf', 'cusum', 'case_b.initial_error_bound'),
               about='the KF, its CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and '
                     'proposed bounds on its estimation error, which the bundles stage checks exactly'))


def run_bundles(ctx, out, upstream):
    runs_outside(ctx); env = environment(out); bundles = out/'bundles'
    for dev in LINEAR_PROOF_MODELS:
        program(out, f'bundle-{dev}', [ROOT/'tools/repair_kf_shields.py', '--device', dev, '--output', bundles,
                                       '--record', upstream[(dev, 'kf-synthesis')]/'synthesis'], env)
    program(out, 'bundle-check', [ROOT/'tools/repair_kf_shields.py', '--device', 'all', '--output', bundles, '--check'], env)
    cleanup(out)
    return dict(devices=list(LINEAR_PROOF_MODELS))


def bundle_inputs(ctx):
    """The SysML models."""
    return [ROOT/'sysml-models/uniform'/dev/'model.sysml' for dev in LINEAR_PROOF_MODELS]


def bundle_design(ctx):
    """The kf, cusum and case_b sections of each bundled model's design file (what the bundles read)."""
    from . import design_section
    import hashlib
    return {f'{m}:{k}': hashlib.sha256(json.dumps(design_section(m, k), sort_keys=True).encode()).hexdigest()
            for m in LINEAR_PROOF_MODELS for k in ('kf', 'cusum', 'case_b')}


register(Stage('bundles', run_bundles, shared=True, inputs=bundle_inputs, parameters=bundle_design,
               needs=lambda ctx: [(m, 'tables') for m in LINEAR_PROOF_MODELS]+[(m, 'kf-synthesis') for m in LINEAR_PROOF_MODELS],
               about='the bundles of the linear models: the KF and CUSUM settings with their exact error bounds'))


def run_proof(ctx, out, upstream):
    runs_outside(ctx)
    program(out, 'proof', [CASE_B/'proof/verify_case_b.py', '--source', ROOT, '--bundles', upstream[('shared', 'bundles')]/'bundles',
                           '--timeout', ctx.args.timeout, '--output', out/'combined'], environment(out), cwd=Path.home())
    cleanup(out)
    return json.loads((out/'combined/summary.json').read_text()) if (out/'combined/summary.json').exists() else {}


register(Stage('proof', run_proof, shared=True, inputs=lambda ctx: [], needs=lambda ctx: [('shared', 'bundles')],
               parameters=lambda ctx: dict(timeout=ctx.args.timeout),
               about='the combined proof of the linear models: exact bounds and nuXmv proofs of the runtime code'))


def run_start_error(ctx, out, upstream):
    bound = design(ctx.model).get('initial_error_bound')
    if bound is None:
        raise StageError(f'{ctx.model}: design file section case_b has no initial_error_bound')
    value = dict(schema='clarity.case-b.episode-start-error.v1', device=ctx.model, model_sha256=sha(ctx.sysml),
                 coordinate_system='physical-state', maximum_absolute_error={f: str(bound) for f in state_fields(ctx.model)})
    (out/'start-error.json').write_text(json.dumps(value, indent=2)+'\n')
    return dict(fields=len(value['maximum_absolute_error']), bound=str(bound))


register(Stage('start-error', run_start_error, applies=is_kf, design=('case_b.initial_error_bound',),
               about="the bound on the estimator's initial error, one per SysML state (design file)"))


def episode_name(model):
    return f'episode-{model}-{tag()}'


def run_kf_certificate(ctx, out, upstream):
    runs_outside(ctx); b = upstream[('shared', 'bundles')]/'bundles'
    program(out, 'certificate', [CASE_B/'certificate/compose_episode.py', '--device', ctx.model, '--source', ROOT, '--proof', CASE_B/'proof',
                                 '--evidence', upstream[('shared', 'proof')]/'combined', '--bundles', b, '--parent', b/ctx.model/'synthesis',
                                 '--start-error', upstream[(ctx.model, 'start-error')]/'start-error.json', '--output', out/episode_name(ctx.model)],
            environment(out, **controller_environment(upstream, ctx.model, ctx.args.seed)))
    cleanup(out)
    return json.loads((out/episode_name(ctx.model)/'summary.json').read_text())


# -- the EKF models: estimation radius and certificate -----------------------------------

def run_radius(ctx, out, upstream):
    program(out, 'radius', ['-m', 'clarity.verification.ekf_radius', '--model', ctx.model, 'write', out/'envelope.json',
                            '--workers', ctx.args.workers], environment(out, PYTHONPATH=f"{ROOT}:{ROOT/'rl'}:{ROOT/'sysml-models'}"))
    cleanup(out)
    r = json.loads((out/'envelope.json').read_text())
    if not r['closed']:
        raise StageError('the estimation radius did not close')
    return dict(radius=r['radius'], closed=r['closed'], drift=r['drift'], honest_score_bound=r['honest'].get('score_bound_float'))


register(Stage('radius', run_radius, applies=is_ekf, needs=lambda ctx: [(ctx.model, 'tables')], inputs=common_inputs,
               design=('case_b.ekf', 'case_b.cusum', 'case_b.initial_error_bound'),
               about='the EKF\'s CUSUM drift (1.1 times a proven bound on the residual score without an attacker) and its '
                     'certified radius, one bound per forgeable reading, each checked in exact arithmetic'))


def radius_environment(upstream, model):
    return dict(CLARITY_RADIUS_FILE=upstream[(model, 'radius')]/'envelope.json') if kind(model) == 'ekf' else {}


def run_ekf_certificate(ctx, out, upstream):
    policy = controllers_folder(upstream, ctx.model)/f'seed-{ctx.args.seed}.npz'
    program(out, 'certificate', [CASE_B/f'certificate/{programs(ctx.model)}_certificate.py', policy, out/f'{ctx.model}-certificate.json'],
            environment(out, **radius_environment(upstream, ctx.model)))
    cleanup(out)
    return {k: v for k, v in json.loads((out/f'{ctx.model}-certificate.json').read_text()).items() if k in ('status',)}


def certificate_needs(ctx):
    if kind(ctx.model) == 'kf':
        return [('shared', 'bundles'), ('shared', 'proof'), (ctx.model, 'start-error'), (ctx.model, 'controllers')]
    return [(ctx.model, 'tables'), (ctx.model, 'radius'), (ctx.model, 'controllers')]


def run_certificate(ctx, out, upstream):
    runs_outside(ctx)
    return (run_kf_certificate if kind(ctx.model) == 'kf' else run_ekf_certificate)(ctx, out, upstream)


register(Stage('certificate', run_certificate, needs=certificate_needs, parameters=lambda ctx: dict(seed=ctx.args.seed), inputs=common_inputs, design=('kf', 'ekf', 'cusum', 'case_b', 'tables'),
               applies=lambda ctx: ctx.model != 'shared',
               about='the sensor-attack certificate: every hold is safe, or an alarm or a refusal ends the episode'))


# -- honest runs ---------------------------------------------------------------------------

def run_honest(ctx, out, upstream):
    h = design(ctx.model).get('honest')
    if h is None:
        raise StageError(f'{ctx.model}: design file section case_b has no honest settings')
    w = ctx.args.workers
    if kind(ctx.model) == 'kf':   # every controller, as the tanks and reactor: controller i draws its starts with seed+i
        b = upstream[('shared', 'bundles')]/'bundles'
        parts = []
        for i, s in enumerate(controller_seeds(upstream, ctx.model)):
            part = out/'honest'/f'seed-{s}'
            program(out, f'honest-{s}', [CASE_B/'certificate/honest_episodes.py', '--device', ctx.model,
                    '--run', upstream[(ctx.model, 'certificate')]/episode_name(ctx.model), '--parent', b/ctx.model/'synthesis', '--bundles', b,
                    '--targets', h['targets'], '--starts', h['starts'], '--seed', h['seed']+i, '--workers', w, '--output', part],
                    environment(out, **controller_environment(upstream, ctx.model, s)))
            parts.append((s, json.loads((part/'summary.json').read_text())))
            shutil.rmtree(part)   # its rows and summary are in the merged summary
        summary = merged_honest(ctx.model, parts)
        (out/'honest/summary.json').write_text(json.dumps(summary, indent=1)+'\n')
        cleanup(out)
        return {k: v for k, v in summary.items() if k not in ('rows', 'by_controller')}
    elif recovery(ctx.model) == 'concave':
        argv = [CASE_B/'certificate/tanks_honest.py', '--policies', controllers_folder(upstream, ctx.model), '--starts', h['starts'], '--seed', h['seed'],
                '--workers', w]
        env = environment(out, **radius_environment(upstream, ctx.model))
    else:
        argv = [CASE_B/f'certificate/{programs(ctx.model)}_honest.py', '--policies', controllers_folder(upstream, ctx.model), '--targets', h['targets'],
                '--seed', h['seed'], '--workers', w]
        env = environment(out, **radius_environment(upstream, ctx.model))
    program(out, 'honest', [*argv, '--output', out/'honest'], env)
    cleanup(out)
    return json.loads((out/'honest/summary.json').read_text())


def controller_seeds(upstream, model):
    """The training seeds of a linear model's controllers (<model>-<seed>.npz in its controllers folder)."""
    names = json.loads((upstream[(model, 'controllers')]/'controllers.json').read_text())['files']
    out = sorted(int(n[len(model)+1:-4]) for n in names if n.startswith(model+'-') and n.endswith('.npz') and n[len(model)+1:-4].isdigit())
    if not out:
        raise StageError(f'{model}: no controllers named {model}-<seed>.npz')
    return out


def merged_honest(model, parts):
    """One summary of a linear model's honest runs over its controllers [(seed, summary)]: the
    counts added, the largest values the largest, every episode row tagged with its controller's seed."""
    add = lambda k: sum(p[k] for _, p in parts)
    most = lambda k: max(p[k] for _, p in parts)
    done = [p['decisions_to_completion'] for _, p in parts]
    rows = [dict(r, controller_seed=s) for s, p in parts for r in p['rows']]
    return dict(device=model, controllers=len(parts), episodes=add('episodes'), completed=add('completed'), deadline=add('deadline'),
                alarms=add('alarms'), refusals=add('refusals'), unsafe=add('unsafe'),
                decisions_to_completion=dict(min=min((d['min'] for d in done if d['min'] is not None), default=None),
                                             max=max((d['max'] for d in done if d['max'] is not None), default=None)),
                interventions=add('interventions'), decisions=add('decisions'), maximum_cusum=most('maximum_cusum'),
                cusum_threshold=parts[0][1]['cusum_threshold'], maximum_region=most('maximum_region'),
                maximum_first_decision_region=most('maximum_first_decision_region'), maximum_input=most('maximum_input'),
                online_sdps=add('online_sdps'), offline_preparation_seconds=add('offline_preparation_seconds'),
                by_controller=[dict(seed=s, **{k: v for k, v in p.items() if k != 'rows'}) for s, p in parts], rows=rows)


def honest_needs(ctx):
    base = [(ctx.model, 'certificate'), (ctx.model, 'controllers')]
    return base+([('shared', 'bundles')] if kind(ctx.model) == 'kf' else [(ctx.model, 'radius')])


register(Stage('honest', run_honest, needs=honest_needs, applies=lambda ctx: ctx.model != 'shared', design=('kf', 'ekf', 'cusum', 'case_b', 'tables'),
               about='honest runs of the certified system over SysML targets and starts (evidence, not certification)'))


# -- the attacker settings file --------------------------------------------------------------

@lru_cache(None)
def readings(model):
    """The sensor readings of the model's SysML (clarity.uniform_model.readings)."""
    from clarity.uniform_model import readings as fields
    try:
        return fields(model)
    except ValueError as e:
        raise StageError(str(e))


def settings_file(ctx):
    """The attacker settings file: --attack-settings FILE, else case-b/attacks/attack-spec.json."""
    path = Path(ctx.args.attack_settings).resolve() if ctx.args.attack_settings else SPEC
    if not path.is_file():
        raise StageError(f'attacker settings file not found: {path}')
    return path


def overrides(ctx):
    """--attack-set KEY=VALUE, in command-line order: [dotted key, the value parsed as JSON]."""
    out = []
    for item in ctx.args.attack_set or []:
        key, sep, text = item.partition('=')
        if not sep or not key.strip():
            raise StageError(f'--attack-set {item}: expected KEY=VALUE (a dotted key into the attacker settings, a JSON value)')
        try:
            value = json.loads(text)
        except json.JSONDecodeError as e:
            raise StageError(f'--attack-set {item}: the value is not JSON ({e})')
        out.append([key.strip(), value])
    return out


def attack_spec_parameters(ctx):
    """The settings file's sha256 and the overrides: a change to either reruns the stage."""
    return dict(settings_sha256=sha(settings_file(ctx)), overrides=overrides(ctx))


def effective_settings(ctx):
    """The text of the effective attacker settings: the settings file with the --attack-set overrides."""
    import attack_spec
    source, changes = settings_file(ctx), overrides(ctx)
    text = source.read_text()
    if changes:
        spec = json.loads(text)
        for key, value in changes:
            try:
                attack_spec.override(spec, key, value)
            except KeyError as e:
                raise StageError(f'--attack-set {key}: {e.args[0]} in {source}')
        text = json.dumps(spec, indent=2)+'\n'
    return text


def run_attack_spec(ctx, out, upstream):
    """The effective attacker settings: the settings file with the --attack-set overrides, written
    to attack-spec.json in this folder (every attack program of the run reads it from here), and
    checked against the SysML: the model's entry, its number of truthful sensors against the
    controller's SysML readings, the search box rows, and for an EKF model the one forged reading
    the radius method covers. The certificate stages read the threat model and the certificates'
    tag of case-b/attacks/attack-spec.json: settings that change either for this model are refused
    (their attacks would not be against the certified system's threat model)."""
    import attack_spec
    source, changes, m = settings_file(ctx), overrides(ctx), ctx.model
    (out/'attack-spec.json').write_text(effective_settings(ctx))
    try:
        spec = attack_spec.load(out/'attack-spec.json')
    except (ValueError, KeyError, TypeError) as e:
        raise StageError(f'the effective attacker settings are not valid: {e}')
    if m not in spec['models']:
        raise StageError(f'the attacker settings file has no entry for {m}')
    entry = spec['models'][m]; n = len(readings(m)); t = attack_spec.truthful(spec, m)
    if not 1 <= t < n:
        raise StageError(f'{m}: {t} truthful sensors of {n} SysML readings')
    if not (CASE_B/'attacks'/entry['program']).exists():
        raise StageError(f'{m}: attack program {entry["program"]} not found')
    if kind(m) == 'ekf' and n-t != 1:
        raise StageError(f'{m}: the EKF radius method covers one forged reading; the settings forge {n-t}')
    certified = attack_spec.load(SPEC); tag_ = spec.get('certificates', {}).get('tag')
    if t != attack_spec.truthful(certified, m) or tag_ != certified['certificates']['tag']:
        raise StageError(f'{m}: the settings leave {t} sensors truthful with certificates tag {tag_!r}; the certificate '
                         f'stages read {attack_spec.truthful(certified, m)} and {certified["certificates"]["tag"]!r} from {SPEC.relative_to(ROOT)}')
    sets = attack_spec.forged_sets(n, t)
    report = dict(model=m, readings=readings(m), truthful=t, forged_sets=[list(s) for s in sets], program=entry['program'],
                  settings=shown(source), settings_sha256=sha(source), overrides=changes, spec_sha256=spec['sha256'])
    (out/'check.json').write_text(json.dumps(report, indent=1)+'\n')
    return dict(readings=n, truthful=t, forged_sets=len(sets), overrides=len(changes), spec_sha256=spec['sha256'])


register(Stage('attack-spec', run_attack_spec, applies=lambda ctx: ctx.model != 'shared' and attacks_on(ctx), parameters=attack_spec_parameters,
               about='the effective attacker settings (case-b/attacks/attack-spec.json or --attack-settings, with --attack-set overrides), '
                     'checked against the SysML'))


# -- attack batteries ------------------------------------------------------------------------

def attacks_on(ctx):
    """Whether the command runs attack batteries: opt-in with --batteries (default none: certificates and honest runs only)."""
    return getattr(ctx.args, 'batteries', 'none') != 'none'


def batteries(ctx):
    """The batteries of the command that apply to the model (the threshold sweep, tau-sweep, only
    where the design file's case_b.threshold_sweep says so)."""
    sweep = design(ctx.model).get('threshold_sweep', False)
    return ','.join(b for b in ctx.args.batteries.split(',') if b != 'tau-sweep' or sweep)


def battery_runs(ctx):
    """The model's battery runs, {name: (cpus, needs)} (run_attacks.parts over the effective settings)."""
    if not attacks_on(ctx):
        return {}
    import run_attacks
    try:
        return run_attacks.parts(json.loads(effective_settings(ctx)), ctx.model, batteries(ctx), ctx.args.battery_shards)
    except (KeyError, ValueError) as e:
        raise StageError(f'{ctx.model}: the attacker settings do not define its batteries ({e})')


def battery_needs(ctx):
    runs = battery_runs(ctx)
    if ctx.args.part not in runs:
        raise StageError(f'{ctx.model}: no battery run {ctx.args.part} (runs: {", ".join(runs)})')
    return honest_needs(ctx)+[(ctx.model, 'attack-spec')]+[(ctx.model, f'battery@{n}') for n in runs[ctx.args.part][1]]


def run_battery(ctx, out, upstream):
    """One run of the model's attack batteries (run_attacks.py --part), in its own folder."""
    a, m = ctx.args, ctx.model
    argv = [CASE_B/'attacks/run_attacks.py', '--output', out/'attacks', '--model', m, '--part', a.part, '--batteries', batteries(ctx),
            '--shard-cpus', a.battery_shards,
            '--spec', upstream[(m, 'attack-spec')]/'attack-spec.json',   # the effective attacker settings
            '--certificates', upstream[(m, 'certificate')], '--controllers', controllers_folder(upstream, m)]
    if kind(m) == 'kf':
        argv += ['--bundles', upstream[('shared', 'bundles')]/'bundles']
    for need in battery_runs(ctx)[a.part][1]:   # the runs this one reads: their folders
        argv += ['--need', f"{need}={upstream[(m, f'battery@{need}')]/'attacks'}"]
    if a.attack_starts is not None:
        argv += ['--starts', a.attack_starts]
    if a.attack_limit:
        argv += ['--limit', a.attack_limit]
    if a.default_start_only:
        argv += ['--default-start-only']
    program(out, 'battery', argv, environment(out, **controller_environment(upstream, m, a.seed), **radius_environment(upstream, m)))
    cleanup(out)
    return dict(status=(out/'attacks/status.log').read_text().splitlines()[-1:])


def attack_parameters(ctx):
    return dict(batteries=batteries(ctx), starts=ctx.args.attack_starts, limit=ctx.args.attack_limit, default_start_only=ctx.args.default_start_only,
                shards=ctx.args.battery_shards)


register(Stage('battery', run_battery, needs=battery_needs, applies=lambda ctx: ctx.model != 'shared' and attacks_on(ctx) and getattr(ctx.args, 'part', None) is not None,
               design=('kf', 'ekf', 'cusum', 'case_b', 'tables'), inputs=lambda ctx: [ctx.sysml],   # the attacker settings: the attack-spec stage's
               key=lambda ctx: f'battery/{ctx.args.part}', parameters=lambda ctx: dict(part=ctx.args.part, **attack_parameters(ctx)),
               about='one run of the attack batteries (battery@<run>)'))


def run_attacks(ctx, out, upstream):
    """Every run of the model's attack batteries: their folders (batteries.json, which the results
    stage reads) and status lines; refuses a run that did not finish. The steps and pieces of a run
    are not listed (the run collects them)."""
    runs, status = {}, {}
    for name in whole_runs(ctx):
        folder = upstream[(ctx.model, f'battery@{name}')]/'attacks'; lines = (folder/'status.log').read_text().splitlines()
        if not lines or not lines[-1].startswith('ALL-DONE'):
            raise StageError(f'{ctx.model}: battery run {name} did not finish ({folder}/status.log)')
        runs[name] = shown(folder); status[name] = lines
    (out/'batteries.json').write_text(json.dumps(dict(runs=runs, status=status), indent=1)+'\n')
    return dict(runs=len(runs))


def whole_runs(ctx):
    import run_attacks
    return [n for n in battery_runs(ctx) if run_attacks.reported(n)]


register(Stage('attacks', run_attacks, needs=lambda ctx: [(ctx.model, f'battery@{n}') for n in whole_runs(ctx)],
               applies=lambda ctx: ctx.model != 'shared' and attacks_on(ctx), inputs=lambda ctx: [ctx.sysml], parameters=attack_parameters,
               about='every run of the attack batteries (evidence, not certification)'))


# -- the certificates of record --------------------------------------------------------------

def run_record(ctx, out, upstream):
    """Copy (record_copy: no machine folders) this model's certificate (a KF model's includes its
    bundle), radius, initial error bound and honest summary into case-b/certificates/ (the
    certificates of record)."""
    d = CASE_B/'certificates'; t = tag(); m = ctx.model; copied = []
    d.mkdir(exist_ok=True)
    cert = upstream[(m, 'certificate')]; honest = upstream[(m, 'honest')]
    if kind(m) == 'kf':
        record_copy(upstream[(m, 'start-error')]/'start-error.json', d/f'start-error-{m}-{t}.json'); copied.append(f'start-error-{m}-{t}.json')
        target = d/episode_name(m)
        shutil.rmtree(target, ignore_errors=True); shutil.copytree(cert/episode_name(m), target, copy_function=record_copy, ignore=record_ignore); copied.append(target.name+'/')
    else:
        record_copy(cert/f'{m}-certificate.json', d/f'{m}-certificate.json'); copied.append(f'{m}-certificate.json')
        record_copy(upstream[(m, 'radius')]/'envelope.json', d/f'{m}-envelope.json'); copied.append(f'{m}-envelope.json')
    (d/f'honest-{m}-{t}').mkdir(exist_ok=True)
    record_copy(honest/'honest/summary.json', d/f'honest-{m}-{t}/summary.json'); copied.append(f'honest-{m}-{t}/summary.json')
    (out/'record.json').write_text(json.dumps(dict(folder=shown(d), copied=copied), indent=1)+'\n')
    return dict(copied=copied)


def record_needs(ctx):
    extra = [(ctx.model, 'start-error'), ('shared', 'proof')] if kind(ctx.model) == 'kf' else [(ctx.model, 'radius')]
    return [(ctx.model, 'certificate'), (ctx.model, 'honest')]+extra


register(Stage('record', run_record, needs=record_needs, applies=lambda ctx: ctx.model != 'shared',
               about='copy the certificates into case-b/certificates (the certificates of record)'))


CASE_B_STAGES = ('controllers', 'kf-synthesis', 'bundles', 'proof', 'start-error', 'radius', 'certificate', 'honest', 'attack-spec', 'attacks', 'record')
