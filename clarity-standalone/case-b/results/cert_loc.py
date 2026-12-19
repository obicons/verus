"""Lines of code of the Case B certification method, counted as
tools/paper_tables.py counts the base pipeline (lines, non-blank, code lines):
the static import closure of the certificate chain's entry points (every import
statement in every file, function-level ones included, resolved on the project
path and followed), the project's own files only, minus the base pipeline's
shared infrastructure (paper_tables.SHARED). Tests and experiment programs
(attackers, battery runners) are not entry points. The result: the closure, per file, and the
same files grouped by role (the role of each file is given by the rules in role() below).
Paths are relative to the repository.
count() computes both from the current files; the results stage (results_payload.py) calls it on
every run and writes them into the results folder."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import ast, importlib.util, json, re, sys
from pathlib import Path
S, C, P = casebpaths.REPO, casebpaths.CASE_B, casebpaths.PROOF
ROOTS = [C/'attacks', C/'certificate', C/'tables', C/'results', S, S/'sysml-models', S/'rl', P]
sys.path[:0] = [str(r) for r in ROOTS]+[str(S/'tools')]
from paper_tables import SHARED, loc

V = S/'clarity/verification'
from clarity.methods import linear_models, nonlinear_models, recovery
from clarity.stages.case_b import programs
# The entry programs of each certification method: the linear models' shared KF method, and each
# nonlinear model's EKF certificate (its programs chosen by its detected method; the exp-inverse
# method also has its own table check).
LINEAR_GROUP = 'linear ('+', '.join(sorted(linear_models()))+')'
ENTRIES = {LINEAR_GROUP: [V/'kf_synthesis.py', S/'tools/repair_kf_shields.py', P/'verify_case_b.py', C/'certificate/compose_episode.py',
                          C/'certificate/episode_runtime.py'],
           **{m: [V/'ekf_radius.py', V/'ekf_runtime.py', C/'certificate/ekf_runtime_proof.py', C/f'certificate/{programs(m)}_certificate.py',
                  C/f'certificate/{programs(m)}_caseb.py']+([C/f'certificate/{programs(m)}_table_check.py'] if recovery(m) == 'exp-inverse' else [])
              for m in nonlinear_models()}}
shared = {str((S/f).resolve()) for f in SHARED}
OWN = [str(S.resolve())+'/']   # the repository (case-b/ included)


def own(f):
    return bool(f) and f.endswith('.py') and any(f.startswith(r) for r in OWN) and '/.venv/' not in f


def resolve(name):
    try: spec = importlib.util.find_spec(name)
    except Exception: return None
    f = getattr(spec, 'origin', None) if spec else None
    return str(Path(f).resolve()) if f and f.endswith('.py') else None


def imports(f):
    tree = ast.parse(Path(f).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names: yield resolve(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:        # relative import: against the file's package
                base = Path(f).parent
                for _ in range(node.level-1): base = base.parent
                mod = (node.module or '').replace('.', '/')
                for cand in [base/(mod+'.py') if mod else base/'__init__.py', base/mod/'__init__.py' if mod else None]:
                    if cand is not None and cand.exists(): yield str(cand.resolve())
                for a in node.names:
                    c2 = base/((mod+'/') if mod else '')/(a.name+'.py')
                    if c2.exists(): yield str(c2.resolve())
            elif node.module:
                yield resolve(node.module)
                for a in node.names: yield resolve(node.module+'.'+a.name)


def closure():
    """Per entry group: the files of the import closure (minus the shared infrastructure and
    tests), with their line counts."""
    out = {}
    for group, entries in ENTRIES.items():
        files = set(); todo = [str(e.resolve()) for e in entries]
        while todo:
            f = todo.pop()
            if f in files: continue
            files.add(f)
            for g in imports(f):
                if g and own(g) and g not in files: todo.append(g)
        files = {f for f in files if f not in shared and '/tests/' not in f and not Path(f).name.startswith('test_')}
        counts = {str(Path(f).relative_to(S.resolve())): loc(f) for f in sorted(files)}
        out[group] = dict(files=counts, lines=sum(c['lines'] for c in counts.values()), code=sum(c['code'] for c in counts.values()))
    both = {k: v for g in ENTRIES for k, v in out[g]['files'].items()}
    out['all (union)'] = dict(lines=sum(c['lines'] for c in both.values()), code=sum(c['code'] for c in both.values()), files=len(both))
    out['method'] = __doc__
    return out


# The same files grouped by role. The KF/EKF runtime, table-shield and excluded files of the
# repository are listed by name; the excluded files are imported by the entry points but are
# not the certification method (the training backend,
# earlier shields and experiment programs, the battery runner the attacks stages read the runs from).
PROOF = 'Combined sensor-attack proof (case-b/proof: verify_case_b.py and its obligations)'
KF = 'KF/EKF and CUSUM runtime, error envelopes, bundle repair, certificate composition'
SHIELD = 'Table shield (Taylor table and recovery)'
TANKS = 'Coupled-tanks EKF certificate'
REACTOR = 'Exothermic-reactor EKF certificate'
EXCLUDED = 'excluded: imported, but not the certification method'
NAMED = {KF: """fastq.py case-b/casebpaths.py clarity/design.py sysml-models/sysml_validation.py clarity/dc_motor/kf_sensor_shield.py clarity/pendulum/kf_envelope.py
  clarity/prepared_devices/buck_kf_model.py clarity/verification/conic_pendulum.py
  clarity/verification/fast_rational.py clarity/verification/kf_certificate_replay.py clarity/verification/kf_checked_runtime.py
  clarity/verification/kf_config.py clarity/verification/kf_dispatch.py clarity/verification/kf_endpoint.py
  clarity/verification/kf_models.py clarity/verification/kf_protocol.py clarity/verification/kf_repair.py
  clarity/verification/kf_validated_flow.py clarity/verification/linear_actuator.py clarity/verification/linear_binding.py
  clarity/verification/linear_block.py clarity/verification/linear_bounds.py clarity/verification/linear_check.py
  clarity/verification/linear_contract.py clarity/verification/linear_enclosure.py clarity/verification/linear_execution_check.py
  clarity/verification/linear_factory.py clarity/verification/linear_kf.py
  clarity/verification/linear_limits.py clarity/verification/linear_live.py clarity/verification/linear_policy.py
  clarity/verification/linear_sensor.py clarity/verification/linear_spec.py clarity/verification/parallel.py
  clarity/verification/prepared_events.py clarity/verification/taylor_box.py
  tools/prove_kf_shields.py tools/repair_kf_shields.py""",
  SHIELD: """clarity/dc_motor/model.py clarity/dc_motor/shield.py clarity/dc_motor/shield_factory.py clarity/dc_motor/taylor.py
  clarity/dc_motor/taylor_recovery.py clarity/pendulum/lipschitz_shield.py clarity/pendulum/recoverability.py
  clarity/pendulum/shield_factory.py clarity/prepared_devices/buck_taylor_recovery.py clarity/prepared_devices/models.py
  clarity/prepared_devices/shield.py clarity/prepared_devices/tanks_plant.py clarity/prepared_devices/tanks_taylor_recovery.py
  clarity/cstr/model.py clarity/cstr/shield.py clarity/cstr/taylor_recovery.py clarity/cstr/verification.py
  clarity/dc_motor/bridge.py clarity/taylor_lookup/adapters.py clarity/taylor_lookup/common.py clarity/taylor_lookup/lookup.py clarity/taylor_lookup/taylor_rate.py
  clarity/taylor_lookup/recovery_region.py clarity/rate_forms.py clarity/facts.py clarity/methods.py
  clarity/steady_state.py clarity/enclosure.py clarity/recovery_synthesis.py clarity/symbolic_derivatives.py""",
  EXCLUDED: """case-b/attacks/run_attacks.py clarity/continuous_hold.py
  clarity/dc_motor/compiled_monitor.py
  clarity/numpy_backend/core.py clarity/numpy_backend/faithful.py
  clarity/numpy_backend/runtime_adapters.py clarity/paths.py clarity/workers.py clarity/pendulum/experiment_policy.py
  clarity/pendulum/observation_scales.py
  clarity/pendulum/residual_detector.py
  clarity/pendulum/scenarios.py
  clarity/pendulum/tracking_reward.py clarity/prepared_devices/timing.py
  clarity/verification/linear_attacks.py rl/continuous_spec.py rl/continuous_training_modes.py
  tools/evaluate_repaired_kf_shields.py clarity/dc_motor/experiment_policy.py"""}
NAMED = {f: r for r, names in NAMED.items() for f in names.split()}


def role(f):
    if f.startswith('case-b/proof/'): return PROOF
    if f.startswith('case-b/certificate/tanks_') or f == 'case-b/tables/build_tanks_table.py': return TANKS
    if f.startswith('case-b/certificate/reactor_') or f in ('case-b/tables/build_reactor_table.py', 'clarity/cstr/reactor_exact.py', 'clarity/cstr/invariant_band.py'): return REACTOR
    if f in NAMED: return NAMED[f]
    # by directory: the certificate programs, the KF/EKF verification library and the attacker
    # settings reader (the forged sets); the table code; the pipeline's infrastructure
    # the native decisions of the certified runtimes (clarity/native_step/) belong with the runtimes
    if f.startswith(('case-b/certificate/', 'clarity/native_step/')) or f in ('case-b/attacks/attack_spec.py', 'clarity/verification/__init__.py') or \
            re.match(r'clarity/verification/(kf_|linear_|ekf_|honest_score)', f): return KF
    if f.startswith('clarity/native_shield/'): return SHIELD
    if f.startswith('clarity/taylor_lookup/'): return SHIELD
    if f.startswith(('tools/dstl/', 'clarity/stages/', 'clarity/initialization/')): return EXCLUDED
    return 'unclassified'


def count():
    """(closure, by role): the import closure per entry group and the same files grouped by role."""
    out = closure()
    files = {k: v for g in ENTRIES for k, v in out[g]['files'].items()}
    by_role = {}
    for r in (PROOF, KF, SHIELD, TANKS, REACTOR, EXCLUDED, 'unclassified'):
        fs = {f: c for f, c in files.items() if role(f) == r}
        if fs or r != 'unclassified':
            by_role[r] = dict(lines=sum(c['lines'] for c in fs.values()), code=sum(c['code'] for c in fs.values()),
                              files={f: c['lines'] for f, c in fs.items()})
    if 'unclassified' in by_role:
        raise ValueError('files with no role: '+' '.join(by_role['unclassified']['files']))
    return out, by_role


if __name__ == '__main__':
    out, by_role = count()
    for g in (*ENTRIES, 'all (union)'):
        v = out[g]; n = len(v['files']) if isinstance(v['files'], dict) else v['files']
        print(g, 'lines', v['lines'], 'code', v['code'], 'files', n)
    for r, v in by_role.items(): print(r, 'lines', v['lines'], 'code', v['code'], 'files', len(v['files']))
