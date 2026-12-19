"""Compose checked accepted-history, hold and source-dispatch contracts from the converged start."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def prove(source,bundles,evidence,output,timeout=30):
    source,bundles,evidence,output=map(lambda p:Path(p).resolve(),(source,bundles,evidence,output))
    if output.is_relative_to(source):raise ValueError('composition output must be outside application source')
    for directory in (source,source/'rl',source/'sysml-models'):sys.path.insert(0,str(directory))
    from tools.prove_kf_shields import Job
    from case_b_proof.algebra import require
    from case_b_proof.final_context import context,bind_composition,linear_domain_tube
    from case_b_proof.final_models import protected_model
    from case_b_proof.source_trace import trace_model,ORDER
    from case_b_proof.runner import run_job
    from case_b_proof.composition_closure import close_dependencies,start_interface
    output.mkdir(parents=True,exist_ok=False)
    def write(name,value):(output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    domains=json.loads((evidence/'step-preservation/domain-certificates.json').read_text())
    binding=bind_composition(source);write('source-binding.json',binding)
    contexts={device:context(device,bundles/device/'synthesis',domains) for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    tubes={device:linear_domain_tube(json.loads((bundles/device/'synthesis/setup.json').read_text())['profile']) for device in __import__('clarity.methods', fromlist=['linear_models']).linear_models()}
    write('contexts.json',contexts);write('linear-domain-tubes.json',tubes)
    source_text=(source/'clarity/verification/kf_checked_runtime.py').read_text()
    trace,trace_binding=trace_model(source_text)
    # The native decision's trace (NativeExecution.step through core.h) refines the same composition.
    native=((source/'clarity/native_step/__init__.py').read_text(),(source/'clarity/native_step/core.h').read_text())
    native_trace,native_binding=trace_model(source_text,native=native)
    require(native_binding['macro_order']==trace_binding['macro_order'],'native decision events differ from the composition order')
    trace_binding=dict(trace_binding,native=native_binding);write('source-trace-binding.json',trace_binding)
    jobs=[Job('source-trace-composition',trace,engine='induction'),
          Job('negative-source-trace-authorization',trace_model(source_text,broken=True)[0],
              'counterexample',engine='ic3-full',selected_property='source_call_trace_refines_composition'),
          Job('source-trace-advance-reachable',trace+'INVARSPEC NAME advance_reachable := !advancing;\n',
              'counterexample',engine='ic3-full',selected_property='advance_reachable'),
          Job('native-trace-composition',native_trace,engine='induction'),
          Job('negative-native-trace-authorization',trace_model(source_text,broken=True,native=native)[0],
              'counterexample',engine='ic3-full',selected_property='source_call_trace_refines_composition'),
          Job('native-trace-advance-reachable',native_trace+'INVARSPEC NAME advance_reachable := !advancing;\n',
              'counterexample',engine='ic3-full',selected_property='advance_reachable')]
    interfaces={}
    for device,c in contexts.items():
        for case in c['cases']:
            name=device+'-truthful-'+str(case['honest'])
            protected,imports=protected_model(c,case)
            require(imports['macro_order']==ORDER==trace_binding['macro_order'],'numeric/source event quotient differs')
            interfaces[name]=start_interface(c,case,imports)
            jobs += [Job(name+'-protected',protected,engine='induction')]
        # Nonvacuity of the first protected dispatch; no promise of universal
        # action availability. Numerical helpers may reject thereafter.
        jobs += [Job(device+'-protected-advance-reachable',protected+'INVARSPEC NAME advance_reachable := !advancing;\n',
                     'counterexample',engine='ic3-full',selected_property='advance_reachable')]
    for kind in ('history','radius','input'):
        c=contexts[_named('centred')];case=c['cases'][0]
        jobs.append(Job('negative-protected-'+kind,protected_model(c,case,broken=kind)[0],
                        'counterexample',engine='ic3-full',selected_property='chronological_protected_composition'))
    write('start-interfaces.json',interfaces)
    for job in jobs:job.dependencies=('contexts.json','source-binding.json','linear-domain-tubes.json','start-interfaces.json')
    with ThreadPoolExecutor(max_workers=__import__('clarity.workers', fromlist=['cap']).cap(2)) as pool:
        results=list(pool.map(lambda j:run_job(j,output,source/'tools/nuxmv/bin/nuXmv',timeout),jobs))
    write('results.json',results)
    require(all(row['passed'] for row in results),'a final composition invariant, mutation or reachability check failed')
    closure=close_dependencies(evidence,output,bundles,contexts,interfaces,results)
    write('closed-dependencies.json',closure)
    summary=dict(status='passed',models=len(results),
                 proved_invariants=sum(r['true'] for r in results if r['expected']=='proved'),
                 negative_controls=sum(r['passed'] for r in results if r['name'].startswith('negative-')),
                 source_trace=trace_binding,start_interfaces=interfaces,dependency_closure=closure,
                 certificate_scope='Pinned source/configurations; every protected hold until termination, from the converged start (its premises are discharged by the Case B episode certificate). No action-availability or hardware-deadline claim.',
                 results=results)
    write('summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','bundles','evidence','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--timeout',type=int,default=30)
    args=p.parse_args()
    prove(args.source,args.bundles,args.evidence,args.output,args.timeout)


if __name__=='__main__':main()
