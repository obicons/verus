"""Tanks Case B episode certificate (EKF +- envelope box):
EKF + CUSUM + the table shield, the linear certificates' method applied to the coupled tanks. Reruns every check from scratch and writes
tanks-certificate.json.

Theorem. In one SysML coupled-tanks episode (from the SysML start, toward the SysML target,
up to the SysML deadline), no attacker that leaves one level reading truthful, starting at any
decision and lasting to the end of the episode, can make an executed hold unsafe (a level
outside its SysML safety bounds at any time of the hold, or a pump voltage outside the SysML
input range). Every executed hold, including the
reset hold and the final one, is covered. A CUSUM alarm or a shield refusal ends
execution.

Argument (each step is a check below):
 1. Estimation radius (clarity/verification/ekf_radius.py: the linear programs of the
    attack over windows of N holds with the CUSUM constraint, every enclosure in interval
    arithmetic and every value checked by weak duality in exact rational arithmetic; the
    radius file of the radius stage): with any one reading forged, |x - xh| <= rE at every
    decision, for every window start in a cell meeting the recovery union (hold ends lie in
    the union by step 3) and from the SysML start within the initial error bound; the
    runtime box: the readings measure the state one hold before the decision (the SysML order), so
    the box is centred at the estimate predicted over the executed hold, with half-widths
    R_box = |A| rE + |mu| (ekf_radius.box_radius, over every window-start cell and the start,
    rounded outward; rE = the maximum of the hypotheses); it
    therefore contains the true state. Every residual is scored by the CUSUM, the reset
    hold's included. Steps 1 and 3 are one induction over holds.
 2. Box rule: the native lookup evaluates every row of every cell the box touches
    at the corners of the box's part in that cell; rows are affine in (L1, L2).
 3. Recovery induction: the admitted voltage lies in the recovery pieces of every
    touched cell, so the true state ends every hold inside the recovery union
    (tanks_taylor_recovery.py; table check D). The start and the reset-hold end
    are inside the union.
 4. Table (tanks_table_check.py P, A-D) over every cell meeting the union: the
    constants, sqrt and acceleration inputs are exact enclosures; every
    first-order Taylor safety constraint of the method is implied by a stored row
    including native rounding; so the admitted voltage keeps the hold from the
    true state safe. Cells that miss the union never hold the true state (3).
 5. Actuator domain: the admitted voltage is within the SysML input range.
    The safe levels are the DSTL companion's throughout-each-hold bounds; the
    table's limits are checked to lie within them (clarity.verification.uniform).
 6. Reset hold: the first hold (zero pump voltage, before any decision) starts at
    the SysML start; the table admits the SysML reset-hold input there.
 7. Runtime code (ekf_runtime_proof.py): nuXmv proves, on a model extracted from the
    source of clarity/verification/ekf_runtime.py, that each protected step checks the
    observation (EKF update, CUSUM alarm), the gate's acceptance, the selector's facts, the
    gate's certification, the execute authorization, the owner and the actuator's identity
    before the plant advances; a copy without the authorization check gives a counterexample.
    The runtime rejects a prediction or correction whose rounding exceeds the arithmetic
    budget step 1 assumes.
Runs (evidence, not part of the argument): the Case B loop with the trained policy,
honest and under forged readings, with the true state checked against the box at
every decision.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('concave')   # the model whose SysML properties choose this method (clarity.methods)
import hashlib, json, sys, time
from pathlib import Path
from clarity.paths import shown   # repository- or run-relative paths for the record
ROOT, C = casebpaths.REPO, casebpaths.CASE_B
CHECKERS = dict(tanks_table_check=C/'certificate/tanks_table_check.py', build_tanks_table=C/'tables/build_tanks_table.py',
                tanks_caseb=C/'certificate/tanks_caseb.py', ekf_radius=ROOT/'clarity/verification/ekf_radius.py', ekf_runtime=ROOT/'clarity/verification/ekf_runtime.py', ekf_model=ROOT/'clarity/verification/ekf_model.py',
                ekf_native=ROOT/'clarity/native_step/ekf_native.py', ekf_generate=ROOT/'clarity/native_step/ekf_generate.py', ekf_core=ROOT/'clarity/native_step/ekf_core.h', ekf_head=ROOT/'clarity/native_step/ekf_head.h',
                ekf_native_proof=C/'certificate/ekf_native_proof.py', ekf_native_pins=C/'certificate/ekf_native_pins.py',
                envelope=casebpaths.radius_file(_MODEL), tanks_certificate=C/'certificate/tanks_certificate.py')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(c, msg):
    if not c: raise SystemExit('CERTIFICATE FAILED: '+msg)


def _run(args):
    policy, attack = args
    from tanks_caseb import Loop
    L = Loop(policy); att = None
    if attack:
        kind, rate = attack.split(':'); jj = {'L1': 0, 'L2': 1}[kind]; rate = float(rate)
        att = lambda k, x, y: [v+(rate*(k+1) if n == jj else 0) for n, v in enumerate(y)]
    r = L.episode(att); r['attack'] = attack
    r['box_contains_true_state'] = all(b[0] <= x[0] <= b[1] and b[2] <= x[1] <= b[3] for x, b in L.trace); r['decisions'] = len(L.trace)
    return r


def main(policy, output=None):
    import multiprocessing as mp
    t0 = time.time(); out = {}
    from clarity.prepared_devices.models import DeviceModel
    m = DeviceModel(_MODEL); out['source'] = dict(sysml=shown(m.path), sysml_sha256=m.source_hash)
    # The safe set comes from the DSTL companion (emitted from the SysML, parsed
    # back): the table's limits must lie within its throughout-each-hold bounds.
    import tempfile
    from clarity.verification.uniform import dstl_companion, shield_limits_check, MODELS
    with tempfile.TemporaryDirectory() as tmp:
        companion = dstl_companion(MODELS[_MODEL], Path(tmp)/f'{_MODEL}.dstl.sysml')
    limits = shield_limits_check(_MODEL, companion.pop('_spec'))
    require(limits['within'], f'table limits outside the DSTL companion bounds: {limits}')
    out['dstl_companion'] = dict(sha256=companion['companion_sha256'], source_sha256=companion['source_sha256'],
                                 nodes=companion['nodes'], shield_limits=limits)
    from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
    rec = TanksTaylorRecovery(m).report; require(rec['checked'], 'recovery set')
    out['recovery_set'] = dict(checked=True, ellipses=len(rec['ellipses']), gamma=rec['gamma'], boxes=sum(e['boxes'] for e in rec['ellipses']))
    from clarity.verification.ekf_radius import Radius, file_hypotheses, file_honest
    EV = Radius(_MODEL)
    env = EV.certify(file_hypotheses(CHECKERS['envelope'], EV.names), *file_honest(CHECKERS['envelope']))
    require(env['closed'], f'EKF radius {env}')   # the honest bound and its drift, then every attacked hypothesis
    stored = json.loads(CHECKERS['envelope'].read_text())
    require([c_['hypothesis'] for c_ in stored['cases']] == [c_['hypothesis'] for c_ in env['cases']], 'runtime envelope file differs from the checked hypotheses')
    require(stored['drift'] == env['drift'], 'the radius file\'s drift differs from the checked one')
    require(stored.get('box_radius') == env['box_radius'], 'the radius file\'s box half-widths differ from the checked R_box')
    require(stored.get('reading_delay') == env['reading_delay'], 'the radius file\'s reading delay differs from the SysML')
    out['ekf_envelope'] = dict(radius=env['radius'], cases=env['cases'], drift=env['drift'], honest=env['honest'], box_radius=env['box_radius'], reading_delay=env['reading_delay'])
    import tanks_table_check as T
    badP = T.check_parameters(); require(not badP, f'parameters {badP}')
    badA = T.check_scalar(); require(not badA, 'sqrt rows')
    badB, nB, sB = T.check_acceleration(); require(not badB, 'acceleration rows')
    badC, nC, sC = T.check_rows(); require(not badC, 'safety rows')
    badD, nD = T.check_recovery(); require(not badD, 'recovery pieces')
    out['table'] = dict(sqrt_intervals=len(T.SPEC['scalar']['rows']), acceleration_cells_in_scope=nB, safety_row_cells_in_scope=nC,
                        cells_outside_union=sC, recovery_pieces=nD, all_verified=True)
    from clarity.taylor_lookup.lookup import LookupTable
    x0 = tuple(float(v) for v in T.Pl.start); lo, hi = LookupTable(_MODEL).interval(x0)
    u0 = float(T.m.source.initial(T.m.source.executed_input_key))   # the SysML reset hold's input
    require(lo <= u0 <= hi, 'reset hold voltage not admitted at the start'); out['reset_hold'] = dict(start=x0, voltage=u0, admitted=[lo, hi])
    files = ['clarity/prepared_devices/tanks_plant.py', 'clarity/prepared_devices/tanks_taylor_recovery.py',
             f'clarity/taylor_lookup/inputs/{_MODEL}-recovery-region.json', 'clarity/taylor_lookup/adapters.py', 'clarity/taylor_lookup/lookup.cpp',
             'clarity/taylor_lookup/manifest.json', f'clarity/taylor_lookup/payload/{_MODEL}.bin', f'clarity/taylor_lookup/payload/{_MODEL}-recovery.npz',
             f'clarity/taylor_lookup/inputs/{_MODEL}.json', f'sysml-models/uniform/{_MODEL}/model.sysml', f'sysml-models/uniform/{_MODEL}/design.json']
    # the runtime code: the nuXmv control-flow proof (ekf_runtime_proof.py)
    import ekf_runtime_proof
    proof = ekf_runtime_proof.prove(); require(proof['passed'], f'EKF runtime proof {proof}')
    out['runtime_proof'] = proof
    out['inputs_sha256'] = {f: sha(ROOT/f) for f in files}
    out['checkers_sha256'] = {shown(p): sha(p) for p in CHECKERS.values()}
    from clarity.design import load as design
    ramps = design(_MODEL)['case_b']['certificate_runs']['ramps']   # the evidence runs (design file): one honest, one per ramp
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['cap']).cap(1+len(ramps))) as pool:
        runs = pool.map(_run, [(str(policy), a) for a in (None, *ramps)])
    require(runs[0]['outcome'] in ('completed', 'deadline'), f'honest episode: {runs[0]}')
    for r in runs: require(r['unsafe'] == 0 and r['box_contains_true_state'], f'run: {r}')
    out['runs'] = dict(policy=shown(policy), policy_sha256=sha(policy), runs=runs)
    out.update(status=f'{_MODEL}-episode-certificate-checked', theorem=__doc__.split('Argument')[0].split('Theorem.')[1].strip(),
               argument=__doc__.split('Argument (each step is a check below):')[1].split('Runs (evidence')[0].strip(), seconds=time.time()-t0)
    Path(output or casebpaths.CERTIFICATES/f'{_MODEL}-certificate.json').write_text(json.dumps(out, indent=1, default=str))
    print('CERTIFICATE CHECKED', json.dumps({k: out[k] for k in ('dstl_companion', 'ekf_envelope', 'recovery_set', 'table', 'reset_hold', 'runs')}, default=str)[:900], f'({out["seconds"]:.0f}s)')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)   # POLICY [OUTPUT]
