"""The results stages: the base-pipeline tables over the training seeds, the results document
(base pipeline, sensor-attack certificates, honest runs, attack batteries), and their copy
into the recorded results of the repository."""
import json
import shutil
from pathlib import Path

import os

from clarity.paths import ROOT, located, record_copy, shown
from . import Stage, register
from .case_b import CASE_B, attacks_on, environment, program, cleanup, seeds, kind

RECORDED = dict(tables=ROOT/'experiments/paper_tables', attacks=ROOT/'experiments/attack_runs',
                results=ROOT/'experiments/results_payload')


def models(ctx):
    return list(ctx.args.models)


def run_paper_tables(ctx, out, upstream):
    program(out, 'paper-tables', [ROOT/'tools/paper_tables.py', '--stages', ctx.runs, '--seeds', ','.join(map(str, seeds(ctx))),
                                  '--output', out/'tables'], environment(out))
    cleanup(out)
    return dict(models=models(ctx), seeds=seeds(ctx))


register(Stage('paper-tables', run_paper_tables, shared=True, inputs=lambda ctx: [],
               needs=lambda ctx: [(m, f'{n}@{s}') for m in models(ctx) for s in seeds(ctx) for n in ('train', 'evaluate')],
               parameters=lambda ctx: dict(models=models(ctx), seeds=seeds(ctx)),
               about='the summary tables of the base pipeline over the training seeds (tools/paper_tables.py)'))


def run_results(ctx, out, upstream):
    attacks = out/'attacks'; attacks.mkdir()
    for m in models(ctx) if attacks_on(ctx) else []:   # one folder of every model's battery runs, as results_payload.py reads them
        runs = json.loads((upstream[(m, 'attacks')]/'batteries.json').read_text())['runs']
        for folder in runs.values():
            for entry in sorted(located(folder).iterdir()):
                if entry.name in ('status.log', 'attack-spec.json', 'tmp'):
                    continue
                (attacks/entry.name).symlink_to(os.path.relpath(entry, attacks))   # relative: the run folder can move
    # every stage folder the document reads: this run's own, nothing recorded
    stages = {f'{m}/{n}': shown(folder) for (m, n), folder in upstream.items()}
    (out/'stages.json').write_text(json.dumps(stages, indent=1, sort_keys=True)+'\n')
    program(out, 'results', [CASE_B/'results/results_payload.py', '--stages', out/'stages.json',
                             *(['--attacks', attacks] if attacks_on(ctx) else []), '--output', out/'payload'], environment(out))
    cleanup(out)
    return dict(document=shown(out/'payload/README.md'))


def results_needs(ctx):
    """The stages the document reads: the base tables, and per model its attacker settings,
    attacks, honest runs and certificate stages (the KF synthesis and starting error, or the
    radius), with the linear models' shared bundles and proof."""
    linear = [m for m in models(ctx) if kind(m) == 'kf']
    own = lambda m: ('kf-synthesis', 'start-error') if kind(m) == 'kf' else ('radius',)
    attack = ('attack-spec', 'attacks') if attacks_on(ctx) else ()   # --batteries none: no attack stages
    return ([('shared', 'paper-tables')]+[(m, n) for m in models(ctx) for n in (*attack, 'honest', 'certificate', *own(m))]
            + ([('shared', 'bundles'), ('shared', 'proof')] if linear else []))


register(Stage('results', run_results, shared=True, inputs=lambda ctx: [],
               needs=results_needs,
               parameters=lambda ctx: dict(models=models(ctx)),
               about='the results document (case-b/results/results_payload.py)'))


def replace_tree(source, target, keep=lambda p: True):
    shutil.rmtree(target, ignore_errors=True); target.mkdir(parents=True)
    files = sorted(Path(root)/f for root, _, names in os.walk(source, followlinks=True) for f in names)   # into the linked run folders
    for p in files:
        rel = p.relative_to(source)
        if not keep(rel) or p.suffix == '.log':   # logs stay in the run folder
            continue
        (target/rel).parent.mkdir(parents=True, exist_ok=True)
        record_copy(p, target/rel)   # no machine folders in the records


def compact(rel):
    """The attack-run files the record keeps (AGENTS.md): each run's result (result.json: its tests, bound
    or lower bound, and the reason when not established), the threshold sweep's radii and the timings; not
    the programs' line logs or the reached cells (.npy)."""
    return rel.name in ('result.json', 'radius-by-tau.json') or rel.suffix == '.time'


def run_record_results(ctx, out, upstream):
    r = upstream[('shared', 'results')]
    replace_tree(upstream[('shared', 'paper-tables')]/'tables', RECORDED['tables'])
    if attacks_on(ctx):   # a run without attacks keeps the recorded attack runs as they are
        replace_tree(r/'attacks', RECORDED['attacks'], compact)
    replace_tree(r/'payload', RECORDED['results'])
    (out/'record.json').write_text(json.dumps({k: shown(v) for k, v in RECORDED.items()}, indent=1)+'\n')
    return {k: str(v.relative_to(ROOT)) for k, v in RECORDED.items()}


register(Stage('record-results', run_record_results, shared=True, inputs=lambda ctx: [],
               needs=lambda ctx: [('shared', 'results'), ('shared', 'paper-tables')],
               about='copy the summary tables, the attack runs and the results document into experiments/'))


RESULT_STAGES = ('paper-tables', 'results', 'record-results')
