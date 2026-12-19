"""Bind checked application evidence without claiming final composition."""
import hashlib
import json
from .algebra import require


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def bind_artifacts(root, claims, baseline):
    def check(value, relative):
        if isinstance(value, list):
            for child in value:
                check(child, relative)
        if not isinstance(value, dict):
            return
        if 'status' in value:
            expected = value.get('expected')
            require((value['status'] == expected and value.get('passed') is True) if expected else
                    value['status'] in ('passed','proved'), 'rejected application evidence: '+relative)
        if 'verified' in value:
            require(value['verified'] is True, 'unverified application evidence: '+relative)
        if 'source_sha256' in value:
            identity = value['source_sha256']
            require((bool(identity) and all(baseline.get(p) == digest for p,digest in identity.items()))
                    if isinstance(identity,dict) else identity in baseline.values(),
                    'application evidence source identity mismatch: '+relative)
        for child in value.values():
            check(child, relative)

    result = {}
    for name, claim in claims.items():
        records = []
        for relative in claim['evidence']:
            path = root/relative
            require(path.resolve().is_relative_to(root.resolve()) and path.is_file(),
                    'missing or escaping application evidence: '+relative)
            value = json.loads(path.read_text())
            check(value, relative)
            records.append(dict(path=relative,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        result[name] = dict(statement=claim['statement'], evidence=records,
                            remaining_premises=claim['remaining_premises'])
    return dict(checked=True, claims=result, certificate_complete=False,
                scope='Checked per-step application records; their preceding-hold premises still require final composition.')


def application_links(root, baseline):
    return bind_artifacts(root, {
        'accepted-history-to-envelope': dict(
            statement='The actual filter/score equations from the converged start give the checked witness error system at every accepted prefix, conditional on the preceding source domains.',
            evidence=['history-application/source-binding.json','history-application/actual-error-systems.json',
                      'history-application/linear-start.json','history-application/summary.json',
                      'step-preservation/runtime-equations.json','step-preservation/domain-certificates.json',
                      'step-preservation/bounded-product/result.json','envelope-polynomial-proofs.json','backend-application/native-decision.json'],
            remaining_premises=['Join the preceding source-hold/domain premises with protected execution in the final mutual induction.']),
        'table-shield-acceptance': dict(
            statement='The table shield (first-order Taylor safety rows and Taylor recovery rows, checked independently per cell) admits a box only with voltages that keep every box state safe over the hold and end it inside the recovery region; its source and native evaluation are bound.',
            evidence=['history-application/numerical-binding.json','table-shield-proofs.json',
                      'step-preservation/domain-certificates.json','step-preservation/backend-equations.json',
                      'backend-application/native-binding.json',f'backend-application/{_named("centred")}-table-certificate.json',f'backend-application/{_named("offset")}-table-certificate.json',
                      f'backend-application/{_named("free-coordinate")}-lookup-layout.json','backend-application/native-decision.json'],
            remaining_premises=['Carry protected admission and actual dispatch through the final mutual induction.']),
        'whole-hold-backends':dict(
            statement='Source-bound pendulum, motor and buck table constraints and every pruned cell, and the per-cell Taylor recovery intervals supply the per-hold safety/domain applications.',
            evidence=['backend-application/summary.json','backend-application/native-binding.json',
                      'backend-application/native-build.json',f'backend-application/{_named("centred")}-table-certificate.json',f'backend-application/{_named("offset")}-table-certificate.json',
                      f'backend-application/{_named("free-coordinate")}-lookup-layout.json',
                      'backend-application/hold-rule-identities.json','step-preservation/backend-equations.json',
                      'step-preservation/domain-certificates.json','history-application/numerical-binding.json',
                      'existing-components/certificate-square/result.json',
                      'existing-components/certificate-positive-product/result.json',
                      'existing-components/certificate-finite-sum/result.json'],
            remaining_premises=['Join these per-hold applications with the error histories from the converged start and the owned dispatch protocol.']),
    }, baseline)
