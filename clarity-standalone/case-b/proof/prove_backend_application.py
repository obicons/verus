"""Source-bound native motor, recovery and arbitrary-radius hold checks, and the native protected
decision of the linear models (case_b_proof/native_application.py)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib
import json
from pathlib import Path
import sys


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def prove(source,bundles,output,timeout=30):
    source,bundles,output = [Path(p).resolve() for p in (source,bundles,output)]
    if output.is_relative_to(source):
        raise ValueError('backend proof output must be outside the read-only application source')
    for directory in (source,source/'rl',source/'sysml-models'):
        sys.path.insert(0,str(directory))
    from tools.prove_kf_shields import Job
    from case_b_proof.runner import run_job
    from case_b_proof.algebra import Poly,require
    from case_b_proof.table_shield import check_table
    from case_b_proof.hold_application import bind_native,bind_selector,rebuild_native,pendulum_lookup_layout
    from case_b_proof.native_application import check_native
    from case_b_proof.hold_models import (bernstein_weights_model,positive_factor_model,displacement_model,
                                        interval_subset_model,vertex_convexity_model)
    output.mkdir(parents=True,exist_ok=False)

    def write(name,value):
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

    M, P, B = _named('centred'), _named('free-coordinate'), _named('offset')
    paths = [f'inputs/{M}.json',f'inputs/{B}.json',f'payload/{M}.bin',f'payload/{P}.bin',f'payload/{B}.bin','lookup.cpp','motor_source.h','liblookup.so','manifest.json',
             '../native_step/core.h','../native_step/generate.py','../native_step/__init__.py']
    before = {relative:hashlib.sha256((source/'clarity/taylor_lookup'/relative).read_bytes()).hexdigest() for relative in paths}
    native_binding = bind_native(source)
    selector_binding = bind_selector(source)
    write('native-binding.json',native_binding)
    write('selector-binding.json',selector_binding)
    # The native protected decision (clarity/native_step): core.h, the generated gate, actuator
    # and constants, the dispatch (its control order: the native control-slice jobs).
    native_decision = check_native(source)
    write('native-decision.json',native_decision)
    rebuilt = rebuild_native(source,output)
    write('native-build.json',rebuilt)
    profiles = {device:json.loads((bundles/device/'synthesis/setup.json').read_text())['profile'] for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    native = check_table(_named('centred'),source,profiles[_named('centred')])
    write(_named('centred')+'-table-certificate.json',native)
    pendulum_layout = check_table(_named('free-coordinate'),source,profiles[_named('free-coordinate')])
    write(_named('free-coordinate')+'-lookup-layout.json',pendulum_layout)
    buck_table = check_table(_named('offset'),source,profiles[_named('offset')])
    write(_named('offset')+'-table-certificate.json',buck_table)
    # The prepared controls are Bernstein coefficients of the complete
    # quadratic boundary on each time segment, rather than time samples.
    c,b,a,l,r,t = [Poly.variable(name) for name in ('constant','slope','acceleration','left','right','unit_time')]
    q = lambda s:c+b*s+a*s*s*Q(1,2)
    middle = c+b*(l+r)*Q(1,2)+a*l*r*Q(1,2)
    require(q(l+(r-l)*t).equals((1-t)*(1-t)*q(l)+2*t*(1-t)*middle+t*t*q(r)),
            'whole-time Bernstein control identity failed')
    require(((1-t)*(1-t)+2*t*(1-t)+t*t).equals(Poly(1)), 'Bernstein weights do not sum to one')
    first,second,lower,upper = [Poly.variable(name) for name in ('first','second','lower','upper')]
    mixed = t*first+(1-t)*second
    require((mixed-lower).equals(t*(first-lower)+(1-t)*(second-lower))
            and (upper-mixed).equals(t*(upper-first)+(1-t)*(upper-second)), 'affine vertex safety gap identity failed')
    write('hold-rule-identities.json',dict(verified=True,bernstein_boundary_identity=True,bernstein_weights_identity=True,
          signed_affine_vertex_gap_identities=True,
          proof_rules=['certificate-square','certificate-positive-product','certificate-finite-sum']))
    recipe = json.loads((source/f'clarity/taylor_lookup/inputs/{_named("centred")}.json').read_text())
    buck_recipe = json.loads((source/f'clarity/taylor_lookup/inputs/{_named("offset")}.json').read_text())
    jobs = [Job('whole-time-bernstein-weights',bernstein_weights_model()),
            Job('positive-metric-factor',positive_factor_model()),
            Job(_named('centred')+'-source-displacement',displacement_model(recipe,native['derivative_certificate'])),
            Job(_named('offset')+'-source-displacement',displacement_model(buck_recipe,buck_table['derivative_certificate'])),
            Job(_named('centred')+'-bridge-interval-restriction',interval_subset_model()),
            Job('source-box-affine-vertex-safety',vertex_convexity_model()),
            Job('negative-zero-metric-factor',positive_factor_model(broken=True),'counterexample',selected_property='positive_factor_preserves_gap_sign'),
            Job(f'negative-{_named("centred")}-source-displacement',displacement_model(recipe,native['derivative_certificate'],broken=True),'counterexample',selected_property='source_displacement_0_covered'),
            Job('negative-expanded-bridge-interval',interval_subset_model(broken=True),'counterexample',selected_property='bridge_restriction_preserves_native_interval')]
    for job in jobs:
        job.dependencies = ('native-binding.json',_named('centred')+'-table-certificate.json',_named('offset')+'-table-certificate.json','selector-binding.json','native-decision.json')
        if job.name in ('whole-time-bernstein-weights','source-box-affine-vertex-safety'):
            job.dependencies += ('hold-rule-identities.json','../existing-components/certificate-square/result.json',
                                 '../existing-components/certificate-positive-product/result.json','../existing-components/certificate-finite-sum/result.json')
    with ThreadPoolExecutor(max_workers=__import__('clarity.workers', fromlist=['cap']).cap(2)) as pool:
        results = list(pool.map(lambda job:run_job(job,output,source/'tools/nuxmv/bin/nuXmv',timeout),jobs))
    require(all(hashlib.sha256((source/'clarity/taylor_lookup'/relative).read_bytes()).hexdigest()==expected for relative,expected in before.items()),
            'native backend inputs changed during verification')
    passed = all(row['passed'] for row in results)
    summary = dict(status='passed' if passed else 'failed',source_relations=len(native_binding['checked_relations'])+len(selector_binding['checked_relations']),
        native_methods_checked=native_binding['native_methods_checked'],native_build=rebuilt,
        native_decision=dict(functions=native_decision['core']['functions'],begin_events=native_decision['core']['begin_events'],
                             finish_events=native_decision['core']['finish_events'],gate_events=native_decision['gate']['events'],
                             actuators=native_decision['actuators']['devices'],derivations=len(native_decision['generator']['derivations']),
                             relations=sum(len(native_decision[k]['checked_relations']) for k in ('evidence','actuators','generator','selector_matrices','dispatch'))),
        native_motor_certificate=native,selector_binding=selector_binding['verified'],pendulum_lookup_layout=pendulum_layout,source_input_sha256=before,
        models=len(results),proved_invariants=sum(row['true'] for row in results if row['expected']=='proved'),
        negative_controls=sum(row['passed'] for row in results if row['name'].startswith('negative-')),
        backend_mathematical_applications_checked=passed,
        remaining_obligation='Final initialized/protected mutual induction and owned-dispatch composition.',
        certificate_complete=False,results=results)
    write('summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','bundles','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--timeout',type=int,default=30)
    args=parser.parse_args()
    return 0 if prove(args.source,args.bundles,args.output,args.timeout)['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
