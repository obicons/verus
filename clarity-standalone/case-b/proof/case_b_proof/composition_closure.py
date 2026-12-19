"""Fail-closed evidence registry for the final sequential composition.

This checks theorem instances and their quantitative/source identities. The
source-to-contract compiler and mathematical checker remain trusted; a JSON
status or artifact hash alone is never a theorem application.
"""
import hashlib
import json
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import require


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



IMPORTS={
 'R1-accepted-history':dict(premises=['initial-error','past-hold-domains','retained-cusum','fixed-truthful-channel','previous-candidate'],conclusion='raw-decision-support-and-next-candidate',
    evidence=['history-application/source-binding.json','history-application/actual-error-systems.json','history-application/summary.json','envelope-polynomial-proofs.json','existing-components/summary.json']),
 'R1-admitted-conversion':dict(premises=['facts-admitted'],conclusion='conversion-within-allocated-margin',
    evidence=['step-preservation/runtime-equations.json','step-preservation/domain-certificates.json','step-preservation/summary.json']),
 'R2-protected-hold':dict(premises=['facts-admitted','covered','same-input'],conclusion='whole-hold-safety-and-endpoint-domain',
    evidence=['backend-application/summary.json','backend-application/native-binding.json','backend-application/native-build.json','backend-application/native-decision.json',f'backend-application/{_named("centred")}-table-certificate.json',f'backend-application/{_named("offset")}-table-certificate.json','backend-application/hold-rule-identities.json','step-preservation/backend-equations.json','history-application/numerical-binding.json',f'backend-application/{_named("free-coordinate")}-lookup-layout.json','table-shield-proofs.json']),
 'R2-source-domain':dict(premises=['current-domain','whole-hold-safety','physical-hold-count'],conclusion='past-hold-domains',
    evidence=['step-preservation/domain-certificates.json','step-preservation/summary.json','history-application/summary.json']),
}


# The protected loop's INIT premises: the converged start (Assumption A, ASSUMPTIONS.md 4.9).
# This proof does not discharge them; the Case B episode certificate discharges each for every
# SysML start (case-b/certificate/episode_entry.py), and rejects any other INIT line.
START_PREMISES={
 'start-epoch':'the filter starts at the algebraic epoch -1; the first packet it consumes is the time-0 reading',
 'retained-cusum':'the CUSUM score starts at 0',
 'current-domain':'the state at the first decision is in the shield region',
 'initial-error':"the epoch -1 estimate error is within the bundle's initial error (from case_b.initial_error_bound)",
 'previous-input':'the held input is the SysML start input, within the actuator limits',
 'free-position':'the pendulum arm angle starts within the SysML start range',
}


def start_interface(context,case,imports):
    """The protected model's start premises are the converged start's, and its imports are checked."""
    require(set(imports['start_premises'])<=set(START_PREMISES),'unknown protected start premise')
    require({'start-epoch','retained-cusum','current-domain','initial-error','previous-input'}<=set(imports['start_premises']),'protected start premise missing')
    require(set(imports['contract_imports'])==set(IMPORTS),'unsupported or missing numeric import')
    require({'start','initial','history','core','cusum','clock','observation_clock','candidate'}<=set(imports['clauses']),'protected entry premises missing')
    require(context['start_epoch']==-1,'protected loop does not start at the converged start')
    return dict(checked=True,device=context['device'],honest=case['honest'],
        premises={k:START_PREMISES[k] for k in imports['start_premises']},
        interface=dict(initial_error=case['initial_error'],cusum=['0',context['threshold']],
                       source_region=context['region_limits'],start_epoch=context['start_epoch'],
                       startup_holds=context['delay'],protected_holds=0,protocol=dict(phase='idle',step=0,verified=True)),
        discharged_by='case-b/certificate/episode_entry.py (every SysML start)')


def close_dependencies(evidence,output,bundles,contexts,interfaces,results):
    from .application_links import bind_artifacts
    baseline=json.loads((evidence/'source-binding.json').read_text())
    require(all(r['passed'] for r in results),'failed composition result')
    for name in ('step-preservation','history-application','backend-application','existing-components'):
        summary=json.loads((evidence/name/'summary.json').read_text())
        require(summary['status']=='passed','failed prerequisite stage: '+name)
        require(summary.get('results') and all(r.get('passed') is True for r in summary['results']), 'prerequisite result set missing or failed: '+name)
        for r in summary['results']:
            path=evidence/name/r['name']/'model.smv'
            require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==r['smv_sha256'],'prerequisite model identity mismatch: '+str(path))
    # Bind numerical contexts to the very same checked input files recorded by
    # this combined invocation, rather than accepting a second set of radii.
    invocation=json.loads((evidence/'invocation.json').read_text())
    for device,c in contexts.items():
        for name in ('setup.json','envelope.json','certificates.jsonl'):
            path=(bundles/device/'synthesis'/name).resolve()
            from clarity.paths import shown   # the invocation records its inputs repository- or run-relative
            require(invocation['input_sha256'].get(shown(path))==hashlib.sha256(path.read_bytes()).hexdigest(),'composition input differs from prerequisite: '+str(path))
        require(len(c['cases'])==c['channels'] and {v['honest'] for v in c['cases']}==set(range(c['channels'])),'truthful case omitted')
        for case in c['cases']:
            key=device+'-truthful-'+str(case['honest'])
            require(key in interfaces and interfaces[key]['checked'],'missing start interface: '+key)
            require(any(r['name']==key+'-protected' and r['status']=='proved' for r in results),'missing final induction: '+key+'-protected')
    claims={key:dict(statement=record['conclusion'],evidence=record['evidence'],remaining_premises=[])
            for key,record in IMPORTS.items()}
    bound=bind_artifacts(evidence,claims,baseline)
    # Ensure all primitive theorem results used by the numerical applications
    # are present and successful, including the full-window coverage rules.
    names=['existing-components/certificate-square/result.json','existing-components/certificate-positive-product/result.json',
           'existing-components/certificate-finite-sum/result.json','step-preservation/bounded-product/result.json',
           f'history-application/{_named("free-coordinate")}-actual-window-coverage/result.json',f'history-application/{_named("centred")}-actual-window-coverage/result.json',f'history-application/{_named("offset")}-actual-window-coverage/result.json']
    primitives=bind_artifacts(evidence,{'primitives':dict(statement='Numeric and history proof rules',evidence=names,remaining_premises=[])},baseline)
    for r in results:
        require(hashlib.sha256((output/r['name']/'model.smv').read_bytes()).hexdigest()==r['smv_sha256'],'final model identity mismatch')
    local_records={}
    for relative in ('contexts.json','source-binding.json','linear-domain-tubes.json','source-trace-binding.json','start-interfaces.json','results.json'):
        path=output/relative
        local_records[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    binding=json.loads((output/'source-binding.json').read_text())
    require(binding['verified'] and all(baseline.get(p)==v for p,v in binding['source_sha256'].items()),'composition source identity mismatch')
    require(binding['table_shield_selector_bound'],'runtime table shield selector is not covered')
    return dict(checked=True,open_dependencies=[],imports={key:dict(**record,checked_evidence=bound['claims'][key]['evidence']) for key,record in IMPORTS.items()},
        primitive_evidence=primitives['claims']['primitives']['evidence'],composition_evidence_sha256=local_records,
        start_premises=START_PREMISES,
        induction_edges=[['converged start (Assumption A; discharged by the episode certificate)','protected INIT'],
                         ['previous completed holds','successful observation and raw decision support'],
                         ['facts admission','coordinate conversion bound'],['raw support plus conversion','true state covered'],
                         ['covered state plus same admitted input','whole-hold safety and endpoint/source domains'],
                         ['completed safe hold','next observation premises']],
        trusted_boundary=['source-to-contract compiler and explicit mathematical contract application',
                          'exact/interval checkers, Python/native/library semantics and nuXmv',
                          'source clock/actuator and non-mutating proposal/packet callbacks'],
        assertion='No certificate target is assumed as an unlinked premise. R1/R2 imports retain their checked chronological preconditions.')
