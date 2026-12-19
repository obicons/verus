"""Source equation binding, domain certificates and step-preservation lemmas."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def prove(source, bundles, output, timeout=40):
    source, bundles, output = [Path(p).resolve() for p in (source, bundles, output)]
    if output.is_relative_to(source):
        raise ValueError('preservation output must be outside the read-only application source')
    for directory in (source, source/'rl', source/'sysml-models'):
        sys.path.insert(0, str(directory))
    from tools.prove_kf_shields import Job
    from case_b_proof.runner import run_job
    from case_b_proof.runtime_equations import EquationBinding
    from case_b_proof.domain_closure import linear_decision_certificate, endpoint_coefficient_certificate, conic_source_certificate, free_source_coordinate_certificate
    from case_b_proof.backend_bindings import check_backend_bindings
    from case_b_proof.preservation_models import (guarded_update_model, interval_prediction_model, conversion_model,
        comparison_model, protected_timing_model, squared_coordinate_model, bounded_product_model, motor_center_model, hull_center_model,
        conic_loop_model, interval_domain_loop_model, free_coordinate_model)


    def write(name, value):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

    output.mkdir(parents=True, exist_ok=False)
    equations = EquationBinding(source).check()
    write('runtime-equations.json', equations)
    backends = check_backend_bindings(source)
    write('backend-equations.json', backends)
    profiles = {device: json.loads((bundles/device/'synthesis/setup.json').read_text())['profile']
                for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    decisions = {device: linear_decision_certificate(profiles[device]) for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    endpoints = {device: endpoint_coefficient_certificate(profiles[device]) for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    from case_b_proof.domain_closure import table_source_certificate
    tables = {device: table_source_certificate(profiles[device], device) for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    conic = tables[_named('free-coordinate')]
    free = free_source_coordinate_certificate(profiles[_named('free-coordinate')])
    write('domain-certificates.json', dict(decisions=decisions, endpoints=endpoints, tables=tables, free_coordinates=free))
    jobs = [Job('guarded-observer-update', guarded_update_model()),
            Job('validated-interval-prediction', interval_prediction_model()),
            Job('squared-coordinate', squared_coordinate_model()),
            Job('bounded-product', bounded_product_model()),
            Job('negative-missing-prediction-guard', guarded_update_model(broken=True), 'counterexample', selected_property='accepted_prediction_error_guarded'),
            Job('negative-incomplete-interval-guard', interval_prediction_model(broken=True), 'counterexample', selected_property='validated_reference_covers_point_error')]
    for device, p in profiles.items():
        delay = p['construction']['kf']['delay_steps']
        jobs.append(Job(device+'-protected-timing', protected_timing_model(p['horizon'], delay)))
        for h in range(len(p['coarse'])):
            jobs.append(Job(device+f'-comparison-{h}', comparison_model(p['coarse'][h]['contraction'])))
    motor = decisions[_named('centred')]
    jobs.append(Job(_named('centred')+'-admitted-hull-domain', hull_center_model()))
    for i, (b, allocated) in enumerate(zip(motor['admitted_center_bounds'], motor['allocated_extra_rounding'])):
        jobs.append(Job(_named('centred')+'-decision-conversion-'+str(i), conversion_model(b, allocated)))
    jobs += [Job('negative-wrong-input-epoch', protected_timing_model(3, 1, broken=True), 'counterexample', selected_property='prediction_uses_correct_applied_input_epoch'),
             Job('negative-insufficient-comparison', comparison_model('1/3', broken=True), 'counterexample', selected_property='comparison_forcing_uniformly_bounded'),
             Job('negative-zero-decision-rounding', conversion_model(motor['admitted_center_bounds'][0], 0, broken=True), 'counterexample', selected_property='admitted_conversion_within_allocated_margin')]
    from case_b_proof.preservation_models import table_loop_model
    for device in (_named('free-coordinate'), _named('centred')):
        jobs.append(Job(device+'-table-domain-induction', table_loop_model(profiles[device]['horizon'], tables[device]['safety_limit'])))
    # Buck: two safety quantities (current, voltage), each within its table
    # limits (inside the SysML limits, table_source_certificate).
    jobs.append(Job(_named('offset')+'-table-domain-induction', table_loop_model(profiles[_named('offset')]['horizon'], [tuple(v) for v in tables[_named('offset')]['table_limits']])))
    for i, c in enumerate(free):
        jobs.append(Job(_named('free-coordinate')+'-free-coordinate-'+str(i), free_coordinate_model(c), engine='induction'))
    for variant, prop in (('arithmetic', 'accepted_history_remains_feasible'), ('recovery', 'source_domain_preserved'), ('taylor', 'dispatched_hold_is_safe')):
        jobs.append(Job('negative-table-loop-'+variant, table_loop_model(3, tables[_named('free-coordinate')]['safety_limit'], broken=variant),
                        'counterexample', selected_property=prop))
    # A safety induction must have reachable holds; do not accept an
    # inconsistent component contract as a successful preservation proof.
    loop_jobs = [job for job in jobs if job.expected == 'proved'
                 and ('domain-induction' in job.name)]
    jobs += [Job('reachability-'+job.name,
                 job.source+'INVARSPEC NAME hold_reachable := !holding;\n',
                 'counterexample', selected_property='hold_reachable') for job in loop_jobs]
    contracts = {
        'source-updates': dict(evidence=['runtime-equations.json'],
            rule='Successful prediction, score, CUSUM and correction operations obey the source-bound equations and reject exceeded arithmetic budgets.'),
        'decision-domain': dict(evidence=['domain-certificates.json', 'runtime-equations.json'],
            source_hull_evidence='backend-equations.json',
            rule='Accepted motor vertices and the outward hull bound the decision center for conversion; pendulum identity coordinates need no final conversion allowance.'),
        'comparison': dict(evidence=['domain-certificates.json'],
            external_dependencies=['exact source comparison coefficients checked by the existing numerical verifier'],
            rule='The checked contraction and geometric forcing cap give a uniform bound at every possible window start.'),
        'linear-preservation': dict(evidence=['backend-equations.json', 'domain-certificates.json'],
            external_dependencies=['checked full-history envelope witnesses', 'checked conic banks or source-box convexity',
                                   'the converged start (Assumption A; discharged by the Case B episode certificate)', 'validated source-flow and rounding semantics'],
            rule='A feasible accepted history and the actual endpoint guard preserve the linear source domain for the next hold.'),
        'timing': dict(evidence=['runtime-equations.json'],
            rule='For the source-bound delay/epoch operations, contiguous observations use the matching applied input and termination prevents another hold.'),
    }
    for job in jobs:
        name = job.name
        if 'domain-induction' in name or 'conic-loop' in name or _named('centred')+'-loop' in name or 'free-coordinate' in name:
            contract = 'linear-preservation'
        elif 'conversion' in name or 'center-domain' in name or 'hull-domain' in name or 'decision-rounding' in name:
            contract = 'decision-domain'
        elif 'comparison' in name:
            contract = 'comparison'
        elif 'timing' in name or 'epoch' in name:
            contract = 'timing'
        else:
            contract = 'source-updates'
        job.dependencies = (contract,)
        job.statement = contracts[contract]['rule']
    write('component-contracts.json', contracts)
    with ThreadPoolExecutor(max_workers=__import__('clarity.workers', fromlist=['cap']).cap(2)) as pool:
        results = list(pool.map(lambda job: run_job(job, output, source/'tools/nuxmv/bin/nuXmv', timeout), jobs))
    summary = dict(status='passed' if all(r['passed'] for r in results) else 'failed',
                   source_equation_binding=equations['source_sha256'], numerical_domain_certificates=dict(decisions=decisions, conic=conic),
                   models=len(results), proved_invariants=sum(r['true'] for r in results if r['expected'] == 'proved'),
                   negative_controls=sum(r['passed'] for r in results if r['name'].startswith('negative-')),
                   reachable_hold_models=sum(r['passed'] for r in results if r['name'].startswith('reachability-')),
                   runtime_relations=len(equations['checked_relations']), backend_relations=len(backends['checked_relations']),
                   component_contracts=contracts,
                   step_preservation_under_checked_contracts=all(r['passed'] for r in results),
                   source_backend_application_complete=False,
                   remaining_boundary=['source-to-contract compiler correctness', 'validated interval semantics',
                                       'native prepared-backend mathematical/implementation correspondence', 'final proof dependency closure'],
                   results=results)
    write('summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--bundles', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=40)
    args = parser.parse_args()
    result = prove(args.source, args.bundles, args.output, args.timeout)
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
