"""The attack-free stages: shield tables, design-level verification, pretraining data,
pretraining, PPO training with checkpoint selection, and final evaluation."""
import copy
import sys
import json
from pathlib import Path
from types import SimpleNamespace

from clarity.paths import ROOT
from . import Stage, StageError, register, sha

MODELS = tuple(__import__('clarity.methods', fromlist=['models']).models())   # the pipeline's models, discovered (clarity.verification.uniform)
LOOKUP = ROOT/'clarity/taylor_lookup'
def table_files(model):
    """The shield's table files of a model, as the runtime loads them from the source tree: its
    table, inputs and recovery region, the recovery pieces where the method has them (the
    nonlinear models), and its recovery method's checker (clarity.methods.RECOVERY)."""
    from clarity.methods import RECOVERY, recovery, linear
    pieces = [] if linear(model) else [f'payload/{model}-recovery.npz']
    rows = [] if linear(model) else [f'inputs/{model}-recovery-rows.json']
    checker = '../'+Path(RECOVERY[recovery(model)][1]).relative_to('clarity').as_posix()   # relative to LOOKUP
    return [f'payload/{model}.bin', *pieces, f'inputs/{model}.json', *rows, f'inputs/{model}-recovery-region.json', checker]


def table_paths(model):
    return [(LOOKUP/p).resolve() for p in table_files(model)]+[LOOKUP/'derivatives'/f'{model}.json', LOOKUP/'manifest.json']


def shield_options(ctx):
    return dict(backend=ctx.args.shield_backend)


def trainer_args(ctx, output, **extra):
    """The argument namespace the existing trainer functions read."""
    a = ctx.args
    ns = SimpleNamespace(model=ctx.model, mode='train', output=Path(output), seed=a.seed,
                         episodes=a.episodes, schedule_episodes=a.schedule_episodes, checkpoint_count=a.checkpoint_count,
                         eval_episodes=a.eval_episodes, policy=None, initializer=None, initialization_data=None,
                         initialization_epochs=a.initialization_epochs, shield_backend=a.shield_backend,
                         shield_options=shield_options(ctx), nuxmv=a.nuxmv, timeout=a.timeout, cpu=a.cpu)
    for k, v in extra.items():
        setattr(ns, k, v)
    return ns


def seed_key(name):
    return lambda ctx: f'{name}/seed-{ctx.args.seed}'


# -- tables -------------------------------------------------------------------------

def run_tables(ctx, out, upstream):
    # The tables are generated: one build per build key serves every model of the command (the
    # recovery regions, the inputs from the SysML, the safety tables and the recovery rows,
    # clarity/taylor_lookup/regenerate.py), in the run folder, recorded into this checkout with
    # the key (also on a machine that did not build it: the build folder is part of the run folder).
    from clarity.taylor_lookup.regenerate import build_key, ensure, recorded_key
    try:
        key, build = ensure(ctx.runs/'shared'/f'tables-build-{build_key()["sha256"][:12]}', ctx.args.workers,
                            force=ctx.args.regenerate_tables)
    except RuntimeError as e:
        raise StageError(str(e))
    rebuilt = json.loads((build/'compare.json').read_text()) if build is not None else None
    from clarity.numpy_backend.runtime_adapters import verify_payload
    manifest = verify_payload()          # the table payload matches its manifest
    files = {str(p.relative_to(ROOT)): sha(p) for p in table_paths(ctx.model)}
    if recorded_key() != key:
        raise StageError('the recorded tables do not carry the current build key after the rebuild')
    (out/'tables.json').write_text(json.dumps(dict(model=ctx.model, manifest_sha256=manifest, build_key=key, files=files), indent=1)+'\n')
    if rebuilt is not None:
        changed = {k: v for k, v in rebuilt['files'].items() if v != 'identical' and k in files}
        return dict(files=len(files), rebuilt=True, changed_by_rebuild=changed)
    return dict(files=len(files))


register(Stage('tables', run_tables, defer=True, design=('tables', 'recovery'),
               inputs=lambda ctx: [ctx.sysml, *table_paths(ctx.model)],
               about='the shield tables: safety tables, recovery regions and recovery rows (built when missing or when their '
                     'inputs change, reused otherwise)'))


# -- design-level verification -------------------------------------------------------

def run_verify(ctx, out, upstream):
    from clarity.numpy_backend.dispatch import prepare
    report = prepare(trainer_args(ctx, out/'prepare'))
    if not report['formal']['verified']:
        raise StageError('formal verification failed; see '+str(out/'prepare'))
    return dict(verified=True, obligations=len(report['formal'].get('obligations', [])))


register(Stage('verify', run_verify, needs=lambda ctx: [(ctx.model, 'tables')], design=('training.ppo',),
               parameters=lambda ctx: dict(timeout=ctx.args.timeout, shield_backend=ctx.args.shield_backend),
               about='the nuXmv proof of the SysML requirements, and the DSTL companion, validated'))


def preparation(upstream, model):
    path = upstream[(model, 'verify')]/'prepare/preparation.json'
    return json.loads(path.read_text())


# -- pretraining data and pretraining -------------------------------------------------

def reactor_shield_options(ctx, options):
    from clarity.methods import recovery
    if recovery(ctx.model) != 'exp-inverse':   # the reactor shield's option names
        return options
    return {('shield_'+k if k in ('backend', 'artifact', 'prepared_digest') else k): v for k, v in options.items()}


def run_pretrain_data(ctx, out, upstream):
    from clarity.initialization.data import collect
    report = collect(ctx.pipeline_name, out/'data', shield_options=reactor_shield_options(ctx, shield_options(ctx)),
                     motor_coordinates='legacy')
    return {split: dict(examples=r['examples'], dataset_sha256=r['dataset_sha256']) for split, r in report['splits'].items()}


register(Stage('pretrain-data', run_pretrain_data, needs=lambda ctx: [(ctx.model, 'verify')], design=('training.pretraining',),
               parameters=lambda ctx: dict(shield_backend=ctx.args.shield_backend),
               about='the teacher run behind the shield over the SysML start and target sets'))


def run_pretrain(ctx, out, upstream):
    from clarity.numpy_backend.initializers import load_initializer
    args = trainer_args(ctx, out, initialization_data=upstream[(ctx.model, 'pretrain-data')]/'data')
    engine, metadata, path = load_initializer(args)
    return dict(initializer=path.name, selected=metadata['coverage_initialization']['selected'])


register(Stage('pretrain', run_pretrain, needs=lambda ctx: [(ctx.model, 'pretrain-data')], key=seed_key('pretrain'), seeded=True,
               design=('training.pretraining', 'training.ppo'),
               parameters=lambda ctx: dict(seed=ctx.args.seed, epochs=ctx.args.initialization_epochs),
               about='the network fitted to the pretraining data'))


# -- PPO training, selection and final evaluation -------------------------------------

def run_train(ctx, out, upstream):
    from clarity.numpy_backend.training import train
    args = trainer_args(ctx, out/'run', initializer=upstream[(ctx.model, 'pretrain')]/'initializer.npz',
                        preparation_report=preparation(upstream, ctx.model))
    report = train(args)
    return dict(selected_episode=report['selected_episode'], selected=report['evaluations']['selected'].get('successes'))


register(Stage('train', run_train, needs=lambda ctx: [(ctx.model, 'verify'), (ctx.model, 'pretrain')], key=seed_key('train'), seeded=True,
               design=('training',),
               parameters=lambda ctx: dict(seed=ctx.args.seed, episodes=ctx.args.episodes, schedule_episodes=ctx.args.schedule_episodes,
                                           checkpoint_count=ctx.args.checkpoint_count, eval_episodes=ctx.args.eval_episodes,
                                           shield_backend=ctx.args.shield_backend),
               about='PPO under the shield, checkpoint selection on validation cases and the final evaluation'))


def run_evaluate(ctx, out, upstream):
    from clarity.numpy_backend.training import evaluate
    args = trainer_args(ctx, out/'run', mode='evaluate', policy=upstream[(ctx.model, 'train')]/'run/best.npz')
    result = evaluate(args)
    return dict(successes=result['evaluation'].get('successes'), episodes=result['evaluation'].get('episodes'))


register(Stage('evaluate', run_evaluate, needs=lambda ctx: [(ctx.model, 'train')], key=seed_key('evaluate'), seeded=True,
               design=('training',),
               parameters=lambda ctx: dict(seed=ctx.args.seed, eval_episodes=ctx.args.eval_episodes),
               about='the selected controller evaluated alone'))


BASE = ('tables', 'verify', 'pretrain-data', 'pretrain', 'train', 'evaluate')
