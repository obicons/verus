"""Pipeline stages: each stage runs alone or after the stages it needs, and later
commands reuse the files earlier commands saved.

Run folder (`--output RUNS`): RUNS/<model>/<stage key>/, and RUNS/shared/<stage key>/ for a
stage that serves several models. Every stage folder holds the stage's files and
`stage.json`, written last:
  stage, model, key, parameters (the run settings that define the result, such as the
  seed), inputs (sha256 of the SysML model, of each design-file section the stage reads and
  of any other input file), upstream (the identity of every stage it read), source (sha256
  of the code snapshot), outputs (sha256 of every file it wrote), command, seconds, and the
  machine it ran on (host name, processor, core count: its timings belong to that machine).
  A stage's identity is the sha256 of its stage, model, key, parameters, inputs, upstream,
  source and outputs (not where, when or by which command it ran).

One run folder holds the results of one code version: every saved stage must come from the
current code snapshot (the repository's source and input files; the recorded shield tables are
the tables stage's inputs instead).

When a command needs a stage:
  - no folder, or a folder without stage.json (an unfinished run): the stage runs; an
    unfinished folder is removed first;
  - a stage.json whose parameters, inputs, upstream and code snapshot equal the current ones:
    reused;
  - a changed parameter, input, upstream or code snapshot: the command stops and names what
    changed, unless the stage is regenerated;
  - a deferring stage (the shield tables): recorded again from the current files when anything
    changed; the tables are rebuilt when their build key (the hashes of everything the build
    reads, clarity/taylor_lookup/regenerate.build_key) differs from the recorded one, or with
    `--regenerate tables`;
  - `--regenerate` reruns every stage the command needs but a deferring one; `--regenerate S1,S2`
    reruns those stages and every needed stage after them (`--regenerate tables` rebuilds the shield
    tables from the SysML, records them into this checkout and reruns everything after them).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from clarity.paths import ROOT, RUN, portable, shown

SCHEMA = 'clarity.stage.v1'
# The code snapshot: every source file of the repository, as the combined proof hashes it.
SNAPSHOT_SUFFIXES = {'.py', '.sysml', '.json', '.jsonl', '.sh', '.bin', '.npz', '.smv', '.cpp', '.c', '.h', '.hpp', '.java'}
SNAPSHOT_SKIP = {'.git', '.venv', '__pycache__', 'experiments', 'archive', 'certificates', 'nuxmv', 'runs'}
# The recorded shield tables: the tables stage's inputs (their hashes are in its record).
SNAPSHOT_DATA = ('clarity/taylor_lookup/derivatives/', 'clarity/taylor_lookup/payload/', 'clarity/taylor_lookup/inputs/', 'clarity/taylor_lookup/manifest.json',
                 'clarity/taylor_lookup/preparation.json', 'clarity/taylor_lookup/build-key.json',
                 'clarity/taylor_lookup/motor_source.h',   # every file the table build writes (regenerate.GENERATED)
                 # the native decisions' build products, regenerated from the source on first use
                 'clarity/native_step/build/', 'clarity/native_shield/build/')
IDENTITY = ('schema', 'stage', 'model', 'key', 'parameters', 'inputs', 'upstream', 'source', 'outputs')


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_snapshot = None


def snapshot() -> str:
    """sha256 over the repository's source files (names and contents)."""
    global _snapshot
    if _snapshot is None:
        h = hashlib.sha256()
        for path in sorted(ROOT.rglob('*')):
            rel = path.relative_to(ROOT)
            if any(p in SNAPSHOT_SKIP for p in rel.parts) or path.suffix not in SNAPSHOT_SUFFIXES \
                    or str(rel).startswith(SNAPSHOT_DATA):
                continue
            if path.is_file() and not path.is_symlink():
                h.update(str(rel).encode()+b'\0'+sha(path).encode()+b'\n')
        _snapshot = h.hexdigest()
    return _snapshot


class StageError(RuntimeError):
    pass


@dataclass
class Context:
    """One model's view of a command: the model, the run folder and the run settings."""
    model: str            # folder name in sysml-models/uniform (pendulum, motor, buck, tanks, reactor) or 'shared'
    runs: Path
    args: object

    @property
    def pipeline_name(self):
        from clarity.design import pipeline_name
        return pipeline_name(self.model)

    @property
    def sysml(self) -> Path:
        return ROOT/'sysml-models/uniform'/self.model/'model.sysml'

    @property
    def design(self) -> Path:
        return ROOT/'sysml-models/uniform'/self.model/'design.json'


@dataclass
class Stage:
    name: str
    run: Callable                      # run(ctx, out, upstream) -> dict | None; upstream: {(model, name): folder}
    needs: Callable = lambda ctx: []   # [(model, stage name)], the stages whose files it reads
    applies: Callable = lambda ctx: True
    parameters: Callable = lambda ctx: {}
    inputs: Callable = lambda ctx: [ctx.sysml] if ctx.model != 'shared' else []
    design: tuple = ()                 # the design-file sections it reads (dotted keys), hashed as inputs
    key: Callable = None               # folder name under the model; default the stage name
    seeded: bool = False               # one result per training seed (name@seed)
    shared: bool = False
    defer: bool = False
    about: str = ''

    def folder(self, ctx):
        return ctx.runs/('shared' if self.shared else ctx.model)/(self.key(ctx) if self.key else self.name)


REGISTRY: dict[str, Stage] = {}


def register(stage: Stage):
    if stage.name in REGISTRY:
        raise ValueError('stage registered twice: '+stage.name)
    REGISTRY[stage.name] = stage
    return stage


def split(name):
    """'train@46' -> ('train', 46): a seeded stage for one training seed. A stage of several runs
    names its run instead ('battery@reactor-shield' -> ('battery', None); part() gives the run)."""
    base, _, tag = name.partition('@')
    return base, (int(tag) if tag.isdigit() else None)


def part(name):
    """'battery@reactor-shield' -> 'reactor-shield': the run of a stage of several runs (else None)."""
    tag = name.partition('@')[2]
    return tag if tag and not tag.isdigit() else None


def context_for(ctx, model, name):
    import copy
    base, seed = split(name)
    args = ctx.args
    if (seed is not None and seed != args.seed) or part(name) != getattr(args, 'part', None):
        args = copy.copy(args); args.part = part(name)
        if seed is not None: args.seed = seed
    return Context(model, ctx.runs, args)


def normalize(model, name, requester):
    """The (model, name) a request or a need refers to: shared stages under 'shared', a
    seeded stage named without a seed gets the requester's seed."""
    base, seed = split(name)
    if base not in REGISTRY:
        raise StageError('unknown stage: '+base)
    stage = REGISTRY[base]
    if stage.seeded and seed is None:
        name = f'{base}@{requester.args.seed}'
    return ('shared' if stage.shared else model), name


def needs(ctx, model, name):
    c = context_for(ctx, model, name)
    return c, [normalize(m, n, c) for m, n in REGISTRY[split(name)[0]].needs(c)]


def design_section(model, dotted):
    from clarity.design import load
    value = load(model)
    for part in dotted.split('.'):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def expected(stage, ctx, upstream):
    """The parameters, inputs and upstream a stage's record must carry. A deferring stage's inputs
    include the files it produces (the shield tables): one that does not exist yet is hashed as
    None, so the stage runs and its record is taken again after it ran."""
    params = stage.parameters(ctx)
    inputs = {}
    if ctx.model != 'shared':
        for key in stage.design:
            text = json.dumps(design_section(ctx.model, key), sort_keys=True)
            inputs[f'design.json:{key}'] = hashlib.sha256(text.encode()).hexdigest()
    for p in stage.inputs(ctx):
        p = Path(p).resolve()
        inputs[shown(p)] = \
            sha(p) if p.exists() or not stage.defer else None
    ups = {f'{m}/{n}': identity(json.loads((folder/'stage.json').read_text())) for (m, n), folder in upstream.items()}
    return dict(parameters=params, inputs=inputs, upstream=ups)


def identity(record):
    """What a saved stage is: its identifying fields (not where, when or by which command it ran)."""
    return hashlib.sha256(json.dumps({k: record.get(k) for k in IDENTITY}, sort_keys=True, default=str).encode()).hexdigest()


def changed(record, want):
    out = []
    for part in ('parameters', 'inputs', 'upstream'):
        a, b = record.get(part, {}), want[part]
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append(f'{part}: {k}')
    return out


def outputs(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.name not in ('stage.json', 'stage.json.tmp')}


def order(ctx, requested):
    """Every (model, stage) the request needs, dependencies first."""
    out = []

    def visit(item, chain):
        if item in chain:
            raise StageError('stage cycle: '+' -> '.join(f'{m}/{n}' for m, n in chain+(item,)))
        if item in out:
            return
        c, deps = needs(ctx, *item)
        if not REGISTRY[split(item[1])[0]].applies(c):
            raise StageError(f'stage {item[1]} does not apply to {item[0]}')
        for dep in deps:
            visit(dep, chain+(item,))
        out.append(item)
    for model, name in requested:
        visit(normalize(model, name, ctx), ())
    return out


def plan(ctx, requested):
    """The stages a command would run, dependencies first, as (model, stage, state); state: saved
    (a record exists; the run reuses it if its inputs and code are unchanged) or to run."""
    rows = []
    for model, name in order(ctx, requested):
        c = context_for(ctx, model, name)
        saved = (REGISTRY[split(name)[0]].folder(c)/'stage.json').exists()
        rows.append((model, name, 'saved' if saved else 'to run'))
    return rows


def say(text):
    print(text, flush=True)


def execute(ctx, requested, regenerate=None, log=say):
    """Run the requested (model, stage) pairs and every stage they need. regenerate: None,
    'all', or a set of stage names. Returns {(model, stage): folder}."""
    os.environ[RUN] = str(Path(ctx.runs).resolve())   # records name the run's files relative to it (clarity.paths.shown)
    plan = order(ctx, requested)
    rerun = set()
    if regenerate == 'all':   # every stage but a deferring one (the shield tables: only when named)
        rerun = {item for item in plan if not REGISTRY[split(item[1])[0]].defer}
    elif regenerate:
        unknown = set(regenerate)-set(REGISTRY)
        if unknown:
            raise StageError('unknown stage to regenerate: '+', '.join(sorted(unknown)))
        for item in plan:   # the named stages and every needed stage after them
            if split(item[1])[0] in regenerate or any(dep in rerun for dep in needs(ctx, *item)[1]):
                rerun.add(item)
    done = {}
    for model, name in plan:
        c, deps = needs(ctx, model, name)
        stage = REGISTRY[split(name)[0]]
        folder = stage.folder(c)
        upstream = {dep: done[dep] for dep in deps}
        for (m, n), f in list(upstream.items()):      # also by plain stage name, for the run functions
            upstream.setdefault((m, split(n)[0]), f)
        # A deferring stage (the shield tables) is recorded by the first command on a machine that needs
        # it; commands running at the same time check, record and save it one at a time.
        lock = defer_lock(folder) if stage.defer and getattr(ctx.args, 'base_argv', None) is None else None
        try:
            want = expected(stage, c, {dep: done[dep] for dep in deps})
            record_path = folder/'stage.json'
            if record_path.exists() and (model, name) not in rerun:
                record = json.loads(record_path.read_text())
                diff = changed(record, want)
                if record.get('source') != snapshot():
                    diff.append('code: saved by another code version')
                if not diff:
                    if record.get('outputs') != outputs(folder):
                        raise StageError(f'{model}/{name}: saved files changed since the stage wrote them ({folder}); '
                                         f'rerun with --regenerate {stage.name}')
                    log(f'reuse {model}/{name}: {folder}')
                    done[(model, name)] = folder
                    continue
                if not stage.defer:
                    raise StageError(f'{model}/{name}: saved files are stale ({"; ".join(diff)}); '
                                     f'rerun with --regenerate {stage.name}')
                log(f'record again {model}/{name} ({"; ".join(diff)})')   # a deferring stage: its record follows the files
            isolated = getattr(ctx.args, 'base_argv', None) is not None
            if folder.exists() and not (isolated and stage.defer):   # a deferring stage's own process re-checks it under the lock
                shutil.rmtree(folder)
            if isolated:
                # Its own process, timed (clarity.timing: wall time and peak memory in <folder>.time);
                # the stages it needs are saved, so the child reuses them and runs only this one.
                log(f'run {model}/{name}: {folder}')
                run_isolated(ctx, model, name, folder)
                done[(model, name)] = folder
                continue
            folder.mkdir(parents=True)
            log(f'run {model}/{name}: {folder}')
            started = time.time()
            summary = stage.run(c, folder, upstream) or {}
            if stage.defer:   # its inputs are the files it may have just written
                want = expected(stage, c, {dep: done[dep] for dep in deps})
            record = dict(schema=SCHEMA, stage=stage.name, model=model, key=str(folder.relative_to(ctx.runs)), **want,
                          source=snapshot(), outputs=outputs(folder), summary=portable(summary), command=portable(sys.argv),
                          seconds=round(time.time()-started, 3), machine=machine())
            tmp = folder/'stage.json.tmp'
            tmp.write_text(json.dumps(record, indent=1, default=str)+'\n'); tmp.replace(record_path)
            done[(model, name)] = folder
        finally:
            if lock is not None:
                lock.close()
    return done


def defer_lock(folder):
    """An exclusive POSIX record lock (fcntl.lockf: NFS clients share it) on a deferring stage of the run folder, held until closed."""
    import fcntl
    folder.parent.mkdir(parents=True, exist_ok=True)
    lock = open(folder.parent/f'.{folder.name}.lock', 'w')
    fcntl.lockf(lock, fcntl.LOCK_EX)
    return lock


def machine():
    """The kind of machine a stage ran on (for its times): processor model and core count, no host name."""
    import os, platform
    cpu = platform.processor()
    try:   # Linux: /proc/cpuinfo; macOS: sysctl
        cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except (OSError, StopIteration):
        import subprocess
        out = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True)
        cpu = out.stdout.strip() or cpu
    return dict(processor=cpu, cores=os.cpu_count())


def run_isolated(ctx, model, name, folder):
    import subprocess
    base, seed = split(name)
    argv = [sys.executable, str(ROOT/'pipeline.py'), *ctx.args.base_argv, '--stages', base if part(name) is None else name,
            '--model', model if model != 'shared' else ','.join(ctx.args.models), '--in-process']   # a shared stage: every model of the command
    if seed is not None:
        argv += ['--seed', str(seed)]
    if base == 'tables' and getattr(ctx.args, 'regenerate_tables', False):
        argv += ['--regenerate', 'tables']
    folder.parent.mkdir(parents=True, exist_ok=True)
    timer = folder.parent/(folder.name+'.time')
    from clarity.timing import run_timed
    rc = run_timed(argv, timer)
    if rc or not (folder/'stage.json').exists():
        raise StageError(f'{model}/{name} failed (rc={rc})')


def status(ctx, model):
    """(stage, state) for every stage that applies to the model; state: saved | stale | missing."""
    rows = []
    for name, stage in REGISTRY.items():
        c = Context('shared' if stage.shared else model, ctx.runs, ctx.args)
        if not stage.applies(c):
            continue
        record = stage.folder(c)/'stage.json'
        rows.append((name, 'saved' if record.exists() else 'missing', stage.about))
    return rows
