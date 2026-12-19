"""The nuXmv proof of the EKF models' runtime code (clarity/verification/ekf_runtime.py), as the
combined proof does for the linear models' runtime (case-b/proof/verify_case_b.py): a model of
ProtectedExecution.step, ProtectedExecution._commit and SourceModelIO.commit, extracted from the
source text (case-b/proof/case_b_proof/runtime_order.py), must check the observation (the EKF
update and the CUSUM alarm), the gate's acceptance, the selector's facts, the gate's
certification, the execute authorization, the owner and the actuator's identity before the plant
advances; a copy without the authorization check must give a counterexample, and the advance must
be reachable. The native decision, the default path, is checked by ekf_native_proof.py (pins, constants,
dispatch and its own control-flow model), and both must pass."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import hashlib, tempfile
from pathlib import Path

SOURCE = casebpaths.REPO/'clarity/verification/ekf_runtime.py'


def prove(timeout=300, nuxmv=None):
    from case_b_proof.runtime_order import ControlSlice
    from case_b_proof.runner import run_job
    from tools.prove_kf_shields import Job
    nuxmv = nuxmv or casebpaths.REPO/'tools/nuxmv/bin/nuXmv'
    text = SOURCE.read_text(); control = ControlSlice(text)
    jobs = [Job('ekf-runtime-order', control.model(),
                statement='The EKF runtime checks observation, guard, authorization and actuator identity before the plant advances.'),
            Job('negative-ekf-missing-authorization', ControlSlice(text, mutation='omit_authorization_guard').model(), 'counterexample',
                selected_property='authorized_checked_before_physical_advance'),
            Job('ekf-advance-reachability', control.model()+'INVARSPEC NAME advance_reachable := !advancing;\n', 'counterexample',
                selected_property='advance_reachable')]
    with tempfile.TemporaryDirectory() as tmp:
        results = [run_job(job, Path(tmp), nuxmv, timeout) for job in jobs]
    # the native decision (clarity/native_step/ekf_*), the default path: ekf_native_proof.py
    import ekf_native_proof
    native = ekf_native_proof.prove(timeout, nuxmv)
    return dict(passed=all(r['passed'] for r in results) and native['passed'], native=native, source=str(SOURCE.relative_to(casebpaths.REPO)),
                source_sha256=hashlib.sha256(text.encode()).hexdigest(), binding=control.binding(),
                results=[{k: r[k] for k in ('name', 'expected', 'status', 'passed', 'invariants', 'smv_sha256', 'seconds')} for r in results])


if __name__ == '__main__':
    import json
    r = prove(); print(json.dumps(r, indent=1))
    if not r['passed']:
        raise SystemExit('the EKF runtime proof failed')
