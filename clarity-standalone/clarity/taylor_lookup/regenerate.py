"""Rebuild the shield tables from the SysML (the tables stage, when the build key changed or with
--regenerate tables).

The build key (build_key, recorded with the tables as clarity/taylor_lookup/build-key.json): what
the tables are computed from. Data: the SysML models, the design file sections the build reads,
the margins file (sysml-models/uniform/Rounding-margins.json) and the versions of the numerical
libraries. Code: only the definitions the build can reach from its
entry programs (reachable()), each hashed as its syntax tree without docstrings, so comments,
docstrings, layout and code the build never reaches do not count; the native lookup sources whole.
The tables stage rebuilds when the recorded key differs from the current one, and reuses the tables
otherwise.

In a throwaway copy of the source under OUTPUT/work (the builders write where they live):
  0. every uniform model's derivative file (derivatives/<model>.json): its #ContinuousHold rates,
     their Jacobians and the second derivative y'' = J f, derived symbolically from its SysML
     (clarity/symbolic_derivatives.py); everything after reads a model's derivatives from it;
  1. the recovery regions (inputs/<model>-recovery-region.json), synthesized from the SysML
     (clarity/recovery_synthesis.py, proposals in binary64 and Clarabel), then
     every region's exact acceptance by its checker in a fresh process
     (clarity.taylor_lookup.recovery_region --check; report in OUTPUT/recovery-regions.json);
  2. the table inputs of every model from the SysML and the design file (table_inputs.py), with
     the inputs manifest's file hashes updated;
  3. the safety tables from them (prepare.py through tools/build_taylor_lookup.py
     --regenerate-tables, which also records the manifest and builds the native library; the
     pendulum's grid is the box of its recovery region);
  4. the recovery rows from the regions of step 1 (case-b/tables/build_recovery_tables.py
     for the pendulum and the motor, build_buck_table.py, build_tanks_table.py,
     build_reactor_table.py).
Then the build key is written (build-key.json), every file of clarity/taylor_lookup is compared with the recorded one (OUTPUT/compare.json),
the files that differ or are new are kept in OUTPUT/tables/<path> and the copy is removed.
record(OUTPUT) copies them into the repository and removes the recorded files the build no longer
writes. The copy starts without any file the build writes (GENERATED), so a build from no tables
and a build over recorded ones are the same.

Usage: python -m clarity.taylor_lookup.regenerate --output DIR [--workers N]"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from clarity.paths import ROOT

SKIP = ('experiments', 'tests', '.venv', '.git')   # the copy holds the source, not the recorded experiments
# The recovery-row builder of each recovery method (chosen from each model's SysML: clarity.methods).
BUILDER = {'free-coordinate': 'build_recovery_tables', 'centred': 'build_recovery_tables', 'offset': 'build_buck_table',
           'concave': 'build_tanks_table', 'exp-inverse': 'build_reactor_table'}
BUILDERS = tuple(dict.fromkeys(BUILDER.values()))   # every builder (the build key reaches all of them)


def models():
    from clarity.methods import models
    return models()


def builders():
    """The builders the run's models need, in order."""
    from clarity.methods import recovery
    return tuple(dict.fromkeys(BUILDER[recovery(m)] for m in models()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


ENTRIES = ('clarity/taylor_lookup/regenerate.py', 'clarity/symbolic_derivatives.py', 'clarity/taylor_lookup/table_inputs.py', 'clarity/taylor_lookup/recovery_region.py',
           'clarity/taylor_lookup/prepare.py',   # run as programs
           'tools/build_taylor_lookup.py', *(f'case-b/tables/{b}.py' for b in BUILDERS))
SEARCH = ('', 'rl', 'sysml-models', 'tools', 'tools/dstl/src', 'case-b', 'case-b/tables', 'case-b/certificate', 'case-b/attacks')
LIBRARIES = ('numpy', 'scipy', 'cvxpy', 'clarabel', 'python-flint', 'gmpy2')
KEY = 'clarity/taylor_lookup/build-key.json'
# Everything the build writes in clarity/taylor_lookup; removed from the copy first, so every
# build starts from none of them (the same build with or without recorded tables).
GENERATED = ('derivatives', 'payload', 'inputs', 'manifest.json', 'preparation.json', 'build-key.json', 'liblookup.so', 'motor_source.h')


def _module(name, near, root):
    """The project file of an imported module: the importing file's folder, then SEARCH."""
    rel = name.replace('.', '/')
    for base in (near, *(Path(root)/d for d in SEARCH)):
        for cand in (Path(base)/(rel+'.py'), Path(base)/rel/'__init__.py'):
            if cand.is_file():
                return cand.resolve()
    return None


SECTIONS = ('tables', 'training', 'case_b', 'kf')   # the design file's sections the build's code reads (the teacher of the region synthesis is in training)


def _parse(f):
    import ast
    return ast.parse(Path(f).read_text())


def _imports(f, tree, root):
    """{local name: [(module file, attribute or None)]} of the import statements of file f (every
    import of the name, function-level ones included)."""
    import ast
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                g = _module(a.name, f.parent, root)
                top = _module(a.name.split('.')[0], f.parent, root)
                if a.asname and g: out.setdefault(a.asname, []).append((g, None))
                elif top: out.setdefault(a.name.split('.')[0], []).append((top, None))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = f.parent
                for _ in range(node.level-1): base = base.parent
                mod = str((base/(node.module or '').replace('.', '/')).relative_to(root)).replace('/', '.').strip('.')
            else:
                mod = node.module or ''
            g = _module(mod, f.parent, root) if mod else None
            for a in node.names:
                sub = _module(f'{mod}.{a.name}' if mod else a.name, f.parent, root)
                if sub: out.setdefault(a.asname or a.name, []).append((sub, None))
                elif g: out.setdefault(a.asname or a.name, []).append((g, a.name))
    return out


def _strip(node):
    """The node without docstrings (the first string statement of a module, class or function)."""
    import ast, copy
    node = copy.deepcopy(node)
    for n in ast.walk(node):
        body = getattr(n, 'body', None)
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body and \
                isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            n.body = body[1:] or [ast.Pass()]
    return node


def reachable(root=ROOT):
    """{'<file>:<definition>': sha256 of its syntax tree} of every definition the build can reach.
    From each entry program (ENTRIES and the region syntheses) every top-level statement; then
    transitively each top-level function, class (whole) or assignment that a reached one refers
    to by name: a name of its own file, an imported name, or module.attribute of an imported
    module (with that module's top-level code and its packages' __init__). '<module>' stands for
    a file's top-level code other than definitions."""
    import ast
    from clarity.methods import RECOVERY
    root = Path(root).resolve(); files = {}

    def info(f):
        if f not in files:
            tree = _parse(f); defs = {}; body = []
            for st in tree.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs[st.name] = st
                elif isinstance(st, (ast.Assign, ast.AnnAssign)):
                    targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                    names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
                    for n in names: defs[n] = st
                    if not names: body.append(st)
                else:
                    body.append(st)
            files[f] = dict(defs=defs, body=ast.Module(body=body, type_ignores=[]), imports=_imports(f, tree, root))
        return files[f]
    seen = set(); todo = []
    def reach(f, name):
        if (root in f.parents or f == root) and '.venv' not in f.parts and (f, name) not in seen:
            seen.add((f, name)); todo.append((f, name))
            if name != '<module>':
                reach(f, '<module>')
            else:   # the packages' __init__ run first
                for d in f.parents:
                    if d == root or root not in d.parents: break
                    if (d/'__init__.py').is_file() and d/'__init__.py' != f: reach(d/'__init__.py', '<module>')
    for e in (*ENTRIES, *(synth for synth, _ in RECOVERY.values())):
        f = (root/e).resolve(); reach(f, '<module>')
        for n in info(f)['defs']: reach(f, n)
    while todo:
        f, name = todo.pop(); i = info(f)
        node = i['body'] if name == '<module>' else i['defs'].get(name)
        if node is None: continue
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                if n.id in i['defs']: reach(f, n.id)
                for g, attr in i['imports'].get(n.id, []):
                    reach(g, attr or '<module>')
            elif isinstance(n, ast.Attribute):
                chain = []; v = n
                while isinstance(v, ast.Attribute): chain.append(v.attr); v = v.value
                for g, attr0 in (i['imports'].get(v.id, []) if isinstance(v, ast.Name) else []):
                    if attr0 is not None: continue
                    for attr in reversed(chain):   # module.sub.attr: through submodules to the definition
                        sub = g.parent/attr/'__init__.py' if g.name == '__init__.py' else None
                        sub = sub if sub and sub.is_file() else (g.parent/(attr+'.py') if g.name == '__init__.py' else None)
                        if sub is not None and sub.is_file():
                            g = sub; reach(g, '<module>')
                        else:
                            reach(g, attr); break
    out = {}
    for f, name in sorted(seen, key=lambda x: (str(x[0]), x[1])):
        i = info(f); node = i['body'] if name == '<module>' else i['defs'].get(name)
        if node is not None:
            out[f'{f.relative_to(root)}:{name}'] = hashlib.sha256(ast.dump(_strip(node)).encode()).hexdigest()
    return out


def build_key(root=ROOT):
    """What the tables are computed from (the module docstring), and its sha256 (sha256)."""
    from importlib.metadata import version, PackageNotFoundError
    root = Path(root)
    def section(m):
        d = json.loads((root/'sysml-models/uniform'/m/'design.json').read_text())
        return {s: d.get(s) for s in SECTIONS}
    def ver(lib):
        try: return version(lib)
        except PackageNotFoundError: return None
    native = sorted(p for p in (root/'clarity/taylor_lookup').glob('*') if p.suffix in ('.cpp', '.h') and p.name not in GENERATED)
    key = dict(code=reachable(root), native={str(p.relative_to(root)): sha(p) for p in native},
               margins=sha(root/'sysml-models/uniform/Rounding-margins.json'),
               models={m: dict(sysml=sha(root/'sysml-models/uniform'/m/'model.sysml'), design=section(m)) for m in models()},
               libraries={lib: ver(lib) for lib in LIBRARIES})
    return dict(key, sha256=hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest())


def recorded_key(root=ROOT):
    """The build key recorded with the present tables, or None."""
    f = Path(root)/KEY
    return json.loads(f.read_text())['sha256'] if f.exists() else None


def table_files(root):
    """Every file of clarity/taylor_lookup (tables, inputs, manifest), by path; not this machine's
    native library (common.build_native), which is specific to its platform."""
    base = Path(root)/'clarity/taylor_lookup'
    return {str(p.relative_to(root)): p for p in sorted(base.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('liblookup')
            and not any(part.startswith('.liblookup') for part in p.parts)}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--output', type=Path, required=True); p.add_argument('--workers', type=int, default=__import__('clarity.workers', fromlist=['count']).count())
    a = p.parse_args(); out = a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    key = build_key()   # of the source as it is now: the copy below builds from the same files
    work = out/'work'; shutil.rmtree(work, ignore_errors=True); work.mkdir()
    for src in sorted(ROOT.iterdir()):
        if src.name in SKIP:
            continue
        (shutil.copytree(src, work/src.name, symlinks=True) if src.is_dir() else shutil.copy2(src, work/src.name))
    if (ROOT/'.venv').exists():
        (work/'.venv').symlink_to((ROOT/'.venv').resolve())
    for rel in GENERATED:
        q = work/'clarity/taylor_lookup'/rel
        shutil.rmtree(q) if q.is_dir() else q.unlink(missing_ok=True)
    # One BLAS kernel set on every machine: OpenBLAS picks its kernels by CPU, and its AVX-512
    # dot and vector-matrix products (and LAPACK's inverse) round differently from the AVX2 ones,
    # which moves the builders' float searches (their exact checks pass either way). Haswell:
    # AVX2 and FMA, which every x86-64 compute machine has (arm64 has its own BLAS kernels). The fixed
    # L2 size goes with it: without it OpenBLAS 0.3.34 sizes its blocks from the machine's cache, and on
    # some processors (AMD Zen 5) it crashes or rounds differently.
    import platform
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               **(dict(OPENBLAS_CORETYPE='Haswell', OPENBLAS_L2_SIZE='256') if platform.machine() in ('x86_64', 'AMD64') else {}),
               PYTHONPATH=':'.join(str(work/d) for d in ('', 'rl', 'sysml-models')))   # the copy's modules only: it writes only there
    log = open(out/'regenerate.log', 'w'); steps = []

    def run(label, argv):
        import resource
        t = time.time(); r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        rc = subprocess.run([sys.executable, *map(str, argv)], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)   # every process of the step (waited for)
        steps.append(dict(step=label, returncode=rc, seconds=round(time.time()-t, 1),
                          cpu_seconds=round(r1.ru_utime-r0.ru_utime+r1.ru_stime-r0.ru_stime, 1))); log.flush()
        if rc:
            raise SystemExit(f'{label} failed (rc={rc}); see {out/"regenerate.log"}')
    lookup = work/'clarity/taylor_lookup'
    # 0. the derivative files, of every uniform model in the copy
    uniform = sorted(d.name for d in (work/'sysml-models/uniform').iterdir() if (d/'model.sysml').is_file())
    run('derivatives', ['-m', 'clarity.symbolic_derivatives', '--model', ','.join(uniform), '--output', lookup/'derivatives'])
    # 1. the recovery regions, then their exact acceptance (a fresh process reads the new files)
    from clarity.taylor_lookup.recovery_region import synthesis
    for name in models():
        run(f'{name} recovery region', [synthesis(name), '--model', name, '--workers', a.workers])
    run('recovery regions accepted', ['-m', 'clarity.taylor_lookup.recovery_region', '--check', ','.join(models()),
                                      '--report', out/'recovery-regions.json'])
    # 2. the inputs, and the inputs manifest's hashes
    run('table inputs', ['-m', 'clarity.taylor_lookup.table_inputs', '--model', ','.join(models()), '--output', lookup/'inputs',
                         '--workers', a.workers])
    files = {q.name: sha(q) for q in sorted((lookup/'inputs').iterdir()) if q.is_file() and q.name != 'manifest.json'}
    (lookup/'inputs/manifest.json').write_text(json.dumps(dict(schema='clarity.explicit-first-order.v2', files=files), indent=2)+'\n')
    # 3. the safety tables (prepare.py writes the payload folder)
    run('safety tables', ['tools/build_taylor_lookup.py', '--regenerate-tables'])
    # 4. the recovery rows from the regions of step 1
    for b in builders():
        run(b, [f'case-b/tables/{b}.py'])
    (work/KEY).write_text(json.dumps(key, indent=1, sort_keys=True)+'\n')
    produced, recorded = table_files(work), table_files(ROOT)
    report = {rel: ('identical' if rel in recorded and sha(p) == sha(recorded[rel]) else 'new' if rel not in recorded else 'differs')
              for rel, p in produced.items()}
    report.update({rel: 'missing' for rel in recorded if rel not in produced})
    tables = out/'tables'; shutil.rmtree(tables, ignore_errors=True)
    for rel, p in produced.items():
        if report[rel] != 'identical':
            (tables/rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, tables/rel)
    shutil.rmtree(work)
    summary = dict(steps=steps, files=report, identical=sum(v == 'identical' for v in report.values()), total=len(report))
    (out/'compare.json').write_text(json.dumps(summary, indent=1)+'\n')
    print(json.dumps(dict(summary, files={k: v for k, v in report.items() if v != 'identical'}), indent=1))


def record(output, root=ROOT):
    """Copy the rebuilt table files that differ from the recorded ones into the repository, and
    remove the recorded ones the build no longer writes."""
    tables = Path(output)/'tables'; copied = []
    for rel, state in json.loads((Path(output)/'compare.json').read_text())['files'].items():
        if state == 'missing' and Path(rel).relative_to('clarity/taylor_lookup').parts[0] in GENERATED:
            (Path(root)/rel).unlink(missing_ok=True); copied.append(rel)
    for p in sorted(tables.rglob('*')):
        if p.is_file():
            rel = p.relative_to(tables); (Path(root)/rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, Path(root)/rel); copied.append(str(rel))
    return copied


def ensure(build=None, workers=1, force=False, log=print):
    """Make the shield tables present and current: build them from the SysML when they are missing,
    when their build key changed, or with force, and record them into this checkout (they are
    generated files, never committed). build: the build folder (default: tables-build-<key> in
    <repository>-runs/, next to the repository). Returns (build key, build folder, or None when the
    recorded tables were current)."""
    import fcntl, subprocess, sys
    key = build_key()['sha256']
    if not force and recorded_key() == key:
        return key, None
    build = Path(build) if build is not None else ROOT.parent/f'{ROOT.name}-runs'/f'tables-build-{key[:12]}'
    if not (build/'compare.json').exists():
        log(f'building the shield tables from the SysML models into {build} ({workers} worker processes)')
        build.mkdir(parents=True, exist_ok=True)
        import os
        rc = subprocess.run([sys.executable, '-m', 'clarity.taylor_lookup.regenerate', '--output', str(build),
                             '--workers', str(workers)], cwd=ROOT, env=dict(os.environ, CLARITY_WORKERS=str(workers))).returncode
        if rc:
            raise RuntimeError(f'building the shield tables failed (rc={rc}); see {build/"regenerate.log"}')
    with open(ROOT.parent/f'.{ROOT.name}.tables.lock', 'w') as lock:   # one recording at a time per checkout
        fcntl.lockf(lock, fcntl.LOCK_EX)
        if force or recorded_key() != key:
            copied = record(build)
            if not (build/'recorded.json').exists():
                (build/'recorded.json').write_text(json.dumps(copied, indent=1)+'\n')
    if recorded_key() != key:
        raise RuntimeError('the recorded tables do not carry the current build key after the build')
    return key, build


if __name__ == '__main__':
    main()
