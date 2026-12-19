"""Check the converged start and the actual-to-witness history applications."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def prove(source, bundles, output, timeout=30, *, conic_guards=()):
    source, bundles, output = [Path(p).resolve() for p in (source, bundles, output)]
    if output.is_relative_to(source):
        raise ValueError('history output must be outside the read-only application source')
    for directory in (source, source/'rl', source/'sysml-models'):
        sys.path.insert(0, str(directory))
    from tools.prove_kf_shields import Job
    from case_b_proof.runner import run_job
    from case_b_proof.history_application import bind_history, linear_history, linear_start
    from case_b_proof.history_models import signed_affine_support_model, window_coverage_model
    from case_b_proof.numerical_application import bind_numerical, conic_numerical
    output.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

    bindings = bind_history(source)
    write('source-binding.json', bindings)
    numerical = bind_numerical(source)
    write('numerical-binding.json', numerical)
    profiles = {device: json.loads((bundles/device/'synthesis/setup.json').read_text())['profile']
                for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    applications, starts = {}, {}
    for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models():
        applications[device] = linear_history(profiles[device])
        starts[device] = linear_start(profiles[device], source)
        print(json.dumps(dict(stage='converged-start', device=device, verified=True)), flush=True)
    write('actual-error-systems.json', applications)
    write('linear-start.json', starts)
    # Table shield: no conic guard runs; the table rows include
    # their own binary64 evaluation rounding (table_shield.check_rounded_row)
    # and the shield box is rounded outward (taylor_box._box, bound in
    # backend_bindings), so no conic numerical endpoint map is applied.
    numerical_conic = conic_numerical(profiles[_named('free-coordinate')], [json.loads(Path(path).read_text()) for path in conic_guards]) if conic_guards else \
        dict(verified=True, guards=0, scope='table shield: no conic numerical endpoint map')
    write('conic-numerical-endpoint.json', numerical_conic)
    jobs = [Job('signed-affine-prefix-support', signed_affine_support_model())]
    for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models():
        p = profiles[device]
        jobs.append(Job(device+'-actual-window-coverage', window_coverage_model(p['horizon'], p['suffix'])))
    jobs += [Job('negative-incomplete-history-window', window_coverage_model(4, 2, broken=True),
                 'counterexample', selected_property='every_actual_step_has_a_complete_window')]
    for job in jobs:
        job.dependencies = ('source-binding.json', 'actual-error-systems.json', 'linear-start.json')
    with ThreadPoolExecutor(max_workers=__import__('clarity.workers', fromlist=['cap']).cap(2)) as pool:
        results = list(pool.map(lambda job: run_job(job, output, source/'tools/nuxmv/bin/nuXmv', timeout), jobs))
    summary = dict(status='passed' if all(row['passed'] for row in results) else 'failed',
        source_relations=len(bindings['checked_relations']), source_sha256=bindings['source_sha256'],
        numerical_relations=len(numerical['checked_relations']), numerical_source_sha256=numerical['source_sha256'],
        conic_numerical_endpoint=numerical_conic,
        converged_start=starts, error_system_applications=applications,
        models=len(results), proved_invariants=sum(row['true'] for row in results if row['expected']=='proved'),
        negative_controls=sum(row['passed'] for row in results if row['name'].startswith('negative-')),
        per_step_envelope_application_checked=all(row['passed'] for row in results),
        remaining_dependencies=['previous certified source-hold and source-domain applicability',
            'checked support/comparison witnesses and conic/case radii',
            'final mutual induction with all backend and dispatch contracts'],
        certificate_complete=False, results=results)
    write('summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'bundles', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=30)
    parser.add_argument('--conic-guard', action='append', type=Path, default=[])
    args = parser.parse_args()
    result = prove(args.source, args.bundles, args.output, args.timeout, conic_guards=args.conic_guard)
    return 0 if result['status']=='passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
