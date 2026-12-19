"""A deferring stage (the shield tables) whose inputs include files it produces: it runs when
they do not exist yet, records their hashes after it ran, and the next command reuses it."""
import json
from types import SimpleNamespace

from clarity import stages
from clarity.stages import Context, Stage, execute, register


def test_deferring_stage_runs_without_its_produced_inputs(tmp_path):
    produced = tmp_path/'table.bin'
    calls = []

    def run(ctx, out, upstream):
        calls.append(1)
        produced.write_bytes(b'table')
        (out/'tables.json').write_text('{}')

    name = 'defer-test'
    register(Stage(name, run, defer=True, inputs=lambda ctx: [produced]))
    try:
        ctx = Context('shared', tmp_path/'runs', SimpleNamespace(seed=1, part=None, base_argv=None))
        log = []
        execute(ctx, [('shared', name)], log=log.append)
        record = json.loads((tmp_path/'runs/shared'/name/'stage.json').read_text())
        assert record['inputs'][str(produced.resolve())] == stages.sha(produced)   # the hash after the run
        execute(ctx, [('shared', name)], log=log.append)
        assert len(calls) == 1 and log[-1].startswith('reuse ')
        produced.write_bytes(b'changed')   # the files changed: recorded again (the stage runs again)
        execute(ctx, [('shared', name)], log=log.append)
        assert len(calls) == 2 and any(l.startswith('record again ') for l in log)
    finally:
        stages.REGISTRY.pop(name)


def test_every_file_the_table_build_writes_is_table_data_not_code():
    """A machine records the tables when its stage first needs them: no file the table build writes
    may count as code (stages.snapshot), or machines that have and have not recorded them yet would
    see different code versions."""
    from clarity.taylor_lookup.regenerate import GENERATED
    for name in GENERATED:
        rel = f'clarity/taylor_lookup/{name}'+('/' if name in ('payload', 'inputs') else '')
        assert rel.startswith(stages.SNAPSHOT_DATA) or not any(rel.endswith(s) for s in stages.SNAPSHOT_SUFFIXES), rel


def _record_concurrently(args):
    """One command (its own process) that needs the deferring stage and a stage after it."""
    import time
    root, produced, i = args
    from pathlib import Path
    from clarity.stages import Stage, register, execute, Context, REGISTRY
    produced = Path(produced)

    def run(ctx, out, upstream):
        time.sleep(0.2)   # the window in which another command could rewrite the folder
        produced.write_bytes(b'table')
        (out/'tables.json').write_text('{}')

    def after(ctx, out, upstream):
        (out/'x.json').write_text('{}')
    REGISTRY.pop('defer-race', None); REGISTRY.pop(f'after-race-{i}', None)
    register(Stage('defer-race', run, defer=True, inputs=lambda ctx: [produced]))
    register(Stage(f'after-race-{i}', after, needs=lambda ctx: [('shared', 'defer-race')]))   # each command's own next stage
    ctx = Context('shared', Path(root)/'runs', SimpleNamespace(seed=1, part=None, base_argv=None))
    execute(ctx, [('shared', f'after-race-{i}')], log=lambda line: None)
    return 'ok'


def test_concurrent_commands_record_a_deferring_stage_one_at_a_time(tmp_path):
    """Several commands on one machine that first need the tables at once: one records them, the
    others wait and reuse the record (no command sees a half-written stage)."""
    import multiprocessing as mp
    produced = tmp_path/'table.bin'
    with mp.get_context('fork').Pool(4) as pool:
        assert pool.map(_record_concurrently, [(str(tmp_path), str(produced), i) for i in range(4)]) == ['ok']*4
