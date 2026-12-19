"""Combined Case B verification, including chronological final composition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The source the proof binds to: every source and data file of the application,
# hashed when the proof runs (no maintained file list). Recorded outputs, the
# environment and the nuXmv distribution are not part of it.
SNAPSHOT_SUFFIXES = {'.py', '.sysml', '.json', '.jsonl', '.sh', '.bin', '.npz', '.smv', '.cpp', '.c', '.h', '.hpp', '.java'}
SNAPSHOT_SKIP = {'.git', '.venv', '__pycache__', 'experiments', 'archive', 'certificates', 'nuxmv'}


def snapshot(source):
    out = {}
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source)
        if any(part in SNAPSHOT_SKIP for part in relative.parts) or path.suffix not in SNAPSHOT_SUFFIXES:
            continue
        if path.is_file() and not path.is_symlink():
            out[str(relative)] = digest(path)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--bundles', required=True, type=Path)
    parser.add_argument('--conic-guard', action='append', default=[], type=Path)   # optional: the table shield has no conic guard
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--timeout', type=int, default=30)
    args = parser.parse_args()
    args.source, args.bundles, args.output = [p.resolve() for p in (args.source, args.bundles, args.output)]
    if args.output.is_relative_to(args.source):
        raise ValueError('verification output must be outside the read-only application source')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    # This machine's native table evaluator, before the source is pinned: the backend proof rebuilds
    # it independently and requires the two to be bit-identical (a compiled library is per platform).
    sys.path.insert(0, str(args.source))
    from clarity.taylor_lookup.common import build_native
    build_native()
    def source_identity():
        return snapshot(args.source)

    source_before = source_identity()
    write(args.output/'source-binding.json', source_before)
    numerical_inputs = [p for p in args.bundles.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl')]
    # The proof's own files; fastq.py here links to the repository's, which the source record hashes.
    implementation = [p for p in (*Path(__file__).parent.glob('*.py'), *Path(__file__).parent.joinpath('case_b_proof').glob('*.py'))
                      if not p.is_symlink()]
    native_payloads = [args.source/'clarity/taylor_lookup/payload'/(name+'.bin') for name in (_named('centred'),_named('free-coordinate'))]
    input_before = {str(p.resolve()): digest(p) for p in numerical_inputs+args.conic_guard+native_payloads}
    implementation_before = {str(p.resolve()): digest(p) for p in implementation}
    nuxmv_before = digest(args.source/'tools/nuxmv/bin/nuXmv')
    from clarity.paths import portable, shown   # records name files repository- or run-relative (clarity.paths.located reads them)
    write(args.output/'invocation.json', dict(command=portable(sys.argv), source=shown(args.source), bundles=shown(args.bundles),
          input_sha256=portable(input_before),
          implementation_sha256=portable(implementation_before), nuxmv_sha256=nuxmv_before))
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for directory in (args.source, args.source/'rl', args.source/'sysml-models'):
        sys.path.insert(0, str(directory))
    from tools.prove_kf_shields import Job, run_job
    from case_b_proof.models import source_cusum_model, nonnegative_certificate_model, target_from_certificate_model
    from case_b_proof.support import check_support
    from case_b_proof.runtime_order import ControlSlice, NativeControlSlice
    from prove_step_preservation import prove as prove_preservation
    from prove_history_application import prove as prove_history
    from prove_backend_application import prove as prove_backends
    from prove_final_composition import prove as prove_composition
    from case_b_proof.application_links import application_links

    # Rebuild and check all numerical/source premises and rerun the existing
    # nuXmv components. The new algebra checks below are independent of this
    # process, so they can run while its source reconstruction is in progress.
    from clarity.workers import count, cap
    threads = cap(2); budget = count(); sequential = budget <= threads   # within the worker budget
    legacy_command = [sys.executable, str(args.source/'tools/prove_kf_repairs.py'),
                      '--bundles', str(args.bundles), '--output', str(args.output/'existing-components'),
                      '--workers', str(budget if sequential else budget-threads)]
    legacy_log = (args.output/'existing-components.log').open('w')
    legacy = subprocess.Popen(legacy_command, stdout=legacy_log, stderr=subprocess.STDOUT,
                              env=os.environ.copy(), start_new_session=True)
    try:
        if sequential:
            legacy.wait()                      # the budget holds one of them at a time: this one first
        rules_dir = args.output/'certificate-rules'
        rules_dir.mkdir()
        models = [('source-cusum-budget', source_cusum_model, 'accepted_energy_cap'),
                  ('nonnegative-certificate', nonnegative_certificate_model, 'every_certificate_term_nonnegative'),
                  ('target-from-certificate', target_from_certificate_model, 'checked_certificate_bounds_target')]
        jobs = [Job(name, model(), statement=name) for name, model, _ in models]
        jobs += [Job('negative-'+name, model(broken=True), 'counterexample', selected_property=prop)
                 for name, model, prop in models]
        control = ControlSlice((args.source/'clarity/verification/kf_checked_runtime.py').read_text())
        jobs += [Job('source-runtime-order', control.model(), statement='The source control slice checks observation, guard, authorization and actuator identity before physical advance.'),
                 Job('negative-source-missing-authorization', ControlSlice(control.source, mutation='omit_authorization_guard').model(),
                     'counterexample', selected_property='authorized_checked_before_physical_advance'),
                 Job('source-advance-reachability', control.model()+'INVARSPEC NAME advance_reachable := !advancing;\n',
                     'counterexample', selected_property='advance_reachable')]
        # The native decision (NativeExecution.step through core.h's step_begin and step_finish).
        native_sources = ((args.source/'clarity/native_step/__init__.py').read_text(), (args.source/'clarity/native_step/core.h').read_text())
        native_control = NativeControlSlice(control.source, *native_sources)
        jobs += [Job('native-runtime-order', native_control.model(), statement='The native decision checks observation, guard, authorization and actuator identity before physical advance.'),
                 Job('negative-native-missing-authorization', NativeControlSlice(control.source, *native_sources, mutation='omit_authorization_guard').model(),
                     'counterexample', selected_property='authorized_checked_before_physical_advance'),
                 Job('native-advance-reachability', native_control.model()+'INVARSPEC NAME advance_reachable := !advancing;\n',
                     'counterexample', selected_property='advance_reachable')]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(lambda job: run_job(job, rules_dir, args.source/'tools/nuxmv/bin/nuXmv', args.timeout), jobs))
        if not all(r['passed'] for r in results):
            raise ValueError('a certificate-rule obligation or negative control failed')
        write(args.output/'certificate-rules.json', results)
        write(args.output/'runtime-control-binding.json', dict(control.binding(), native=native_control.binding()))

        preservation = prove_preservation(args.source, args.bundles, args.output/'step-preservation', args.timeout)
        if preservation['status'] != 'passed':
            raise ValueError('source/step-preservation obligation or negative control failed')
        print(json.dumps(dict(stage='step-preservation', models=preservation['models'],
              proved_invariants=preservation['proved_invariants'], negative_controls=preservation['negative_controls'],
              reachable_hold_models=preservation['reachable_hold_models'])), flush=True)

        support = {}
        for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models():
            support[device] = check_support(args.bundles/device/'synthesis',
                progress=lambda row: print(json.dumps(dict(stage='envelope-polynomial-check', **row)), flush=True))
            print(json.dumps(dict(stage='envelope-polynomial-check', **support[device])), flush=True)
            write(args.output/'envelope-polynomial-proofs.json', support)
        # The table shield: independent
        # exact checks of each device's table (Taylor rows, pruning, recovery
        # rows, region certificate).
        from case_b_proof.table_shield import check_table
        conic = []
        tables = {}
        for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models():
            profile = json.loads((args.bundles/device/'synthesis/setup.json').read_text())['profile']
            tables[device] = check_table(device, args.source, profile)
            print(json.dumps(dict(stage='table-shield-check', device=device, cells=tables[device]['cells'],
                  recovery_cells=tables[device]['recovery_cells_checked'], refusing_cells=tables[device]['refusing_cells'])), flush=True)
        write(args.output/'table-shield-proofs.json', tables)
        history = prove_history(args.source, args.bundles, args.output/'history-application', args.timeout,
                                conic_guards=args.conic_guard)
        if history['status'] != 'passed':
            raise ValueError('source-history or numerical endpoint application failed')
        print(json.dumps(dict(stage='history-application', models=history['models'],
              proved_invariants=history['proved_invariants'], negative_controls=history['negative_controls'])), flush=True)
        backends = prove_backends(args.source,args.bundles,args.output/'backend-application',args.timeout)
        if backends['status'] != 'passed':
            raise ValueError('native or startup whole-hold backend application failed')
        print(json.dumps(dict(stage='backend-application',models=backends['models'],
              proved_invariants=backends['proved_invariants'],negative_controls=backends['negative_controls'],
              motor_cells=backends['native_motor_certificate']['pruning']['cells'])),flush=True)
        returncode = legacy.wait()
        if returncode:
            raise ValueError('existing source/numerical/nuXmv components failed; see existing-components.log')
        existing = json.loads((args.output/'existing-components/summary.json').read_text())
        if existing['status'] != 'passed':
            raise ValueError('existing component summary was not passed')
        composition = prove_composition(args.source,args.bundles,args.output,args.output/'final-composition',args.timeout)
        if composition['status']!='passed' or composition['dependency_closure']['open_dependencies']:
            raise ValueError('final chronological composition is not closed')
        print(json.dumps(dict(stage='final-composition',models=composition['models'],
              proved_invariants=composition['proved_invariants'],negative_controls=composition['negative_controls'])),flush=True)
        test_environment = dict(os.environ, CASE_B_PROOF_SOURCE=str(args.source), CASE_B_PROOF_EVIDENCE=str(args.bundles),
                                CASE_B_PROOF_RUN=str(args.output))
        test_command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        '--basetemp='+str(args.output/'mutation-tmp'),
                        '--junitxml='+str(args.output/'mutation-tests.xml'),
                        str(Path(__file__).with_name('test_polynomial_certificates.py')),
                        str(Path(__file__).with_name('test_step_preservation.py')),
                        str(Path(__file__).with_name('test_history_application.py')),
                        str(Path(__file__).with_name('test_backend_application.py')),
                        str(Path(__file__).with_name('test_native_application.py')),
                        str(Path(__file__).with_name('test_final_composition.py'))]
        with (args.output/'mutation-tests.log').open('w') as log:
            tests = subprocess.run(test_command, env=test_environment, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=max(60, args.timeout))
        if tests.returncode:
            raise ValueError('proof mutation/unit checks failed; see mutation-tests.log')
        applications = application_links(args.output, source_before)
        applications.update(certificate_complete=True,scope='Per-step records discharged by the checked final chronological composition.',
                            final_composition_sha256=digest(args.output/'final-composition/closed-dependencies.json'))
        for claim in applications['claims'].values():
            claim['remaining_premises']=[]
            claim['discharged_by']='final-composition/closed-dependencies.json'
        write(args.output/'application-links.json', applications)
        if source_identity() != source_before:
            raise ValueError('source binding changed during verification')
        if any(digest(Path(path)) != expected for path, expected in input_before.items()):
            raise ValueError('numerical input changed during verification')
        if any(digest(Path(path)) != expected for path, expected in implementation_before.items()):
            raise ValueError('proof implementation changed during verification')
        if digest(args.source/'tools/nuxmv/bin/nuXmv') != nuxmv_before:
            raise ValueError('nuXmv executable changed during verification')
    finally:
        if legacy.poll() is None:
            os.killpg(legacy.pid, signal.SIGTERM)
            try:
                legacy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(legacy.pid, signal.SIGKILL)
                legacy.wait()
        legacy_log.close()

    open_obligations = composition['dependency_closure']['open_dependencies']
    write(args.output/'open-obligations.json', open_obligations)
    all_results = existing['results']+results+preservation['results']+history['results']+backends['results']+composition['results']
    unique_proved = {r['smv_sha256']: r for r in all_results if r['expected'] == 'proved'}
    unique_negative = {r['smv_sha256']: r for r in all_results if r['name'].startswith('negative-')}
    complete=not open_obligations and all(r['passed'] for r in all_results) and tests.returncode==0
    summary = dict(status='passed' if complete else 'incomplete', component_checks='passed', certificate_complete=complete,
                   source_sha256=source_before, implementation_sha256=portable(implementation_before),
                   input_sha256=portable(input_before), nuxmv_sha256=nuxmv_before,
                   support_proofs=support, conic_proofs=conic,
                   runtime_control=dict(control.binding(), native=native_control.binding()),
                   step_preservation={k: v for k, v in preservation.items() if k != 'results'},
                   history_application={k: v for k, v in history.items() if k != 'results'},
                   backend_application={k:v for k,v in backends.items() if k != 'results'},
                   final_composition={k:v for k,v in composition.items() if k != 'results'},
                   application_links=applications,
                   mutation_tests='passed',
                   unique_proved_invariants=sum(r['true'] for r in unique_proved.values()),
                   unique_negative_controls=sum(r['passed'] for r in unique_negative.values()),
                   open_obligations=open_obligations,
                   trust_boundary=['SysML/parser semantics and source-to-contract compiler', 'executed-input interface; non-mutating packet/proposal callbacks',
                                   'exact-rational polynomial checker implementation', 'validated interval/source-flow implementations',
                                   'Python/native arithmetic and libraries', 'nuXmv/MathSAT proof engine'],
                   seconds=time.monotonic()-start)
    write(args.output/'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('source_sha256', 'implementation_sha256', 'input_sha256')}, indent=2), flush=True)
    return 0 if complete else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps(dict(status='failed', error=str(exc))), file=sys.stderr, flush=True)
        sys.exit(1)
