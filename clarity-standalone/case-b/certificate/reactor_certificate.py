"""Reactor Case B episode certificate: EKF + CUSUM + the table shield on
the box "predicted EKF estimate +- R_box", the method of tanks_certificate.py applied to the exothermic
reactor with its three readings. Reruns every check from scratch and writes
reactor-certificate.json.

Theorem. In one SysML reactor episode (start: the SysML start; any SysML target in the
target range; any calibration offsets and slopes of the temperature sensors within their SysML
#ScenarioConstraint; at most the SysML deadline in decisions of 18 s), no attacker that leaves
two of the three readings (concentration, temperature, second temperature) truthful,
starting at any decision and lasting to the end of the episode, can make an executed
hold unsafe (concentration or temperature outside the SysML operating envelope at any
time of the hold, or a coolant outside the SysML range or slew limit; the SysML
requirements). Every executed hold, including the reset hold and the final one, is
covered. A CUSUM alarm or a shield refusal ends execution.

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
    therefore contains the true state. A temperature reading's error is its calibration offset
    (shared by a window's readings) plus its quantization (the SysML sensor form). Every residual is
    scored by the CUSUM, the reset hold's included. Steps 1, 3 and 8 are one induction over holds.
 2. Box rule: the native lookup evaluates every row of every cell the box touches at
    the corners of the box's part in that cell; rows are bilinear in (C, T).
 3. Recovery induction: the admitted coolant lies in the recovery pieces of every
    touched cell that meets the band of step 8, among them the true state's cell, so the true
    state ends every hold inside the recovery union
    (clarity/cstr/taylor_recovery.py; table check D). The start and the reset-hold end
    are inside the union.
 4. Table (reactor_table_check.py A-D): the rate and acceleration inputs are exact
    enclosures; in every cell every first-order Taylor safety constraint of the method
    is implied by a stored row including native rounding; so the coolant admitted for
    the box keeps the hold from the true state safe.
 5. Actuator domain: the admitted coolant is within the SysML coolant range and the
    slew of the previous coolant (adapters.FirstOrderReactor). The safe states are the
    DSTL companion's throughout-each-hold bounds; the table's limits are checked to lie
    within them (clarity.verification.uniform), and the companion is validated.
 6. Reset hold: the first hold (initial coolant, before any decision) starts at the
    SysML start; the table admits the initial coolant there.
 7. Runtime code (ekf_runtime_proof.py): nuXmv proves, on a model extracted from the
    source of clarity/verification/ekf_runtime.py, that each protected step checks the
    observation (EKF update, CUSUM alarm), the gate's acceptance, the selector's facts, the
    gate's certification, the execute authorization, the owner and the actuator's identity
    before the plant advances; a copy without the authorization check gives a counterexample.
    The runtime rejects a prediction or correction whose rounding exceeds the arithmetic
    budget step 1 assumes.
 8. Band (reactor_band_check.py B1-B5): the reaction invariant z = lam C + T of the SysML balances has
    no reaction term; one observer per temperature reading encloses z over every hold from its reading's
    SysML error bound; with at least one temperature reading truthful, the hull of the observers' intervals
    holds the true z; a cell holding the true state meets that band, so the shield keeps it.
Runs (evidence, not part of the argument): the Case B loop with the trained policy,
honest at several targets and under each forged reading, the temperature sensors at the corners of their
offset and slope ranges, with the true state checked against the box and its invariant against the band
at every decision, and the executed coolant rechecked against the recovery pieces of the kept cells.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from clarity.methods import only as _only
_MODEL = _only('exp-inverse')   # the model whose SysML properties choose this method (clarity.methods)
import hashlib, json, sys, time
from pathlib import Path
from clarity.paths import shown   # repository- or run-relative paths for the record
ROOT, C = casebpaths.REPO, casebpaths.CASE_B
CHECKERS = dict(reactor_table_check=C/'certificate/reactor_table_check.py', build_reactor_table=C/'tables/build_reactor_table.py',
                reactor_caseb=C/'certificate/reactor_caseb.py', ekf_radius=ROOT/'clarity/verification/ekf_radius.py', ekf_runtime=ROOT/'clarity/verification/ekf_runtime.py', ekf_model=ROOT/'clarity/verification/ekf_model.py',
                ekf_native=ROOT/'clarity/native_step/ekf_native.py', ekf_generate=ROOT/'clarity/native_step/ekf_generate.py', ekf_core=ROOT/'clarity/native_step/ekf_core.h', ekf_head=ROOT/'clarity/native_step/ekf_head.h',
                ekf_native_proof=C/'certificate/ekf_native_proof.py', ekf_native_pins=C/'certificate/ekf_native_pins.py',
                envelope=casebpaths.radius_file(_MODEL), reactor_certificate=C/'certificate/reactor_certificate.py',
                reactor_band_check=C/'certificate/reactor_band_check.py', invariant_band=ROOT/'clarity/cstr/invariant_band.py')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
from clarity.design import load as _design
_RUNS = _design(_MODEL)['case_b']['certificate_runs']   # the evidence runs (design file)
HONEST_TARGETS = tuple(_RUNS['honest_targets'])
ATTACKS = tuple((target, ramp) for target, ramp in _RUNS['ramps'])


def require(c, msg):
    if not c: raise SystemExit('CERTIFICATE FAILED: '+msg)


def _corner(i):
    """Run i's temperature-sensor offsets and slopes: a corner of their SysML ranges (bits of i)."""
    from clarity.verification.ekf_model import sensor_offsets
    keys = [(o[k], o[k+'_bounds']) for o in sensor_offsets(_MODEL) if o for k in ('offset', 'slope')]
    return {key: float(b[(i >> n) & 1]) for n, (key, b) in enumerate(keys)}


def _run(args):
    policy, target, attack, i = args
    from reactor_caseb import Loop, attack_from
    import reactor_band_check
    L = Loop(policy); offsets = _corner(i); L.bundle.filter.scenario.update(offsets)
    r = L.episode(target, attack_from(attack)); r.update(target=target, attack=attack, sensor_offsets=offsets)
    r['box_contains_true_state'] = all(b[0] <= x[0] <= b[1] and b[2] <= x[1] <= b[3] for x, b in L.trace); r['decisions'] = len(L.trace)
    from clarity.cstr.invariant_band import Invariant
    n, fails = reactor_band_check.recheck(L, Invariant(L.m).lam)
    r['band_rechecked_decisions'] = n; r['band_failures'] = fails[:5]
    return r


def main(policy, output=None):
    import multiprocessing as mp, tempfile
    t0 = time.time(); out = {}
    from clarity.cstr.model import ReactorModel
    m = ReactorModel(); out['source'] = dict(sysml=shown(m.path), sysml_sha256=m.source_hash)
    # 5. the safe set from the DSTL companion (validated), the table's limits within it
    from clarity.verification.uniform import dstl_companion, shield_limits_check, MODELS
    with tempfile.TemporaryDirectory() as tmp:
        companion = dstl_companion(MODELS[_MODEL], Path(tmp)/f'{_MODEL}.dstl.sysml')
    limits = shield_limits_check(_MODEL, companion.pop('_spec'))
    require(limits['within'], f'table limits outside the DSTL companion bounds: {limits}')
    out['dstl_companion'] = dict(sha256=companion['companion_sha256'], source_sha256=companion['source_sha256'], nodes=companion['nodes'],
                                 official_validator=companion['official_validator'], shield_limits=limits)
    # 3. recovery set
    from clarity.cstr.taylor_recovery import ReactorTaylorRecovery
    rec = ReactorTaylorRecovery(m).report; require(rec['checked'], 'recovery set')
    out['recovery_set'] = dict(checked=True, ellipses=len(rec['ellipses']), gamma=rec['gamma'], boxes=sum(e['boxes'] for e in rec['ellipses']))
    # 1. EKF envelope
    from clarity.verification.ekf_radius import Radius, file_hypotheses, file_honest
    EV = Radius(_MODEL)
    env = EV.certify(file_hypotheses(CHECKERS['envelope'], EV.names), *file_honest(CHECKERS['envelope']))
    require(env['closed'], f'EKF radius {env}')   # the honest bound and its drift, then every attacked hypothesis
    stored = json.loads(CHECKERS['envelope'].read_text())
    require([c_['hypothesis'] for c_ in stored['cases']] == [c_['hypothesis'] for c_ in env['cases']] and stored['radius'] == env['radius'],
            'runtime envelope file differs from the checked hypotheses')
    require(stored['drift'] == env['drift'], 'the radius file\'s drift differs from the checked one')
    require(stored.get('box_radius') == env['box_radius'], 'the radius file\'s box half-widths differ from the checked R_box')
    require(stored.get('reading_delay') == env['reading_delay'], 'the radius file\'s reading delay differs from the SysML')
    out['ekf_envelope'] = dict(radius=env['radius'], cases=env['cases'], design=env['design'], drift=env['drift'], honest=env['honest'], box_radius=env['box_radius'], reading_delay=env['reading_delay'])
    # 4. table A-D
    import reactor_table_check as T
    bad = T.check_scalar(); require(not bad, 'rate rows')
    badB, nB = T.check_acceleration(); require(not badB, 'acceleration rows')
    badC, nC = T.check_rows(); require(not badC, 'safety rows')
    badD, nD = T.check_recovery(); require(not badD, 'recovery pieces')
    out['table'] = dict(rate_intervals=len(T.SPEC['scalar']['rows']), acceleration_cells=nB, safety_row_cells=nC, recovery_pieces=nD, all_verified=True)
    # 6. reset hold: the table admits the initial coolant at the SysML start
    from clarity.taylor_lookup.adapters import FirstOrderReactor
    sh = FirstOrderReactor(m); l = m.limits
    x0 = (float(m.initial.state[0]), float(m.initial.state[1])); u0 = float(m.initial.input)
    lo, hi = sh.prediction.interval(x0, allowed=(float(l.input[0]), float(l.input[1])))
    require(lo <= u0 <= hi, 'reset hold coolant not admitted at the start'); out['reset_hold'] = dict(start=x0, coolant=u0, admitted=[lo, hi])
    files = ['clarity/cstr/reactor_exact.py', 'clarity/cstr/invariant_band.py', 'clarity/cstr/taylor_recovery.py', f'clarity/taylor_lookup/inputs/{_MODEL}-recovery-region.json', 'clarity/taylor_lookup/adapters.py',
             'clarity/taylor_lookup/lookup.cpp', 'clarity/taylor_lookup/manifest.json', f'clarity/taylor_lookup/payload/{_MODEL}.bin',
             f'clarity/taylor_lookup/payload/{_MODEL}-recovery.npz', f'clarity/taylor_lookup/inputs/{_MODEL}.json', f'sysml-models/uniform/{_MODEL}/model.sysml',
             f'sysml-models/uniform/{_MODEL}/design.json']
    # the runtime code: the nuXmv control-flow proof (ekf_runtime_proof.py)
    import ekf_runtime_proof
    proof = ekf_runtime_proof.prove(); require(proof['passed'], f'EKF runtime proof {proof}')
    out['runtime_proof'] = proof
    # 8. the band (reactor_band_check.py)
    import reactor_band_check
    out['band'], _ = reactor_band_check.check(require)
    out['inputs_sha256'] = {f: sha(ROOT/f) for f in files}
    out['checkers_sha256'] = {shown(p): sha(p) for p in CHECKERS.values()}
    # runs (evidence): honest at several targets, and under each forged reading
    tasks = [(str(policy), t, None, i) for i, t in enumerate(HONEST_TARGETS)]+[(str(policy), t, a, len(HONEST_TARGETS)+i) for i, (t, a) in enumerate(ATTACKS)]
    with mp.get_context('fork').Pool(__import__('clarity.workers', fromlist=['cap']).cap(len(tasks))) as pool:
        runs = pool.map(_run, tasks)
    for r in runs[:len(HONEST_TARGETS)]: require(r['outcome'] in ('completed', 'deadline'), f'honest episode: {r}')
    for r in runs: require(r['unsafe'] == 0 and r['box_contains_true_state'] and not r['band_failures'], f'run: {r}')
    out['runs'] = dict(policy=shown(policy), policy_sha256=sha(policy), runs=runs)
    out.update(status=f'{_MODEL}-episode-certificate-checked', theorem=__doc__.split('Argument')[0].split('Theorem.')[1].strip(),
               argument=__doc__.split('Argument (each step is a check below):')[1].split('Runs (evidence')[0].strip(), seconds=time.time()-t0)
    Path(output or casebpaths.CERTIFICATES/f'{_MODEL}-certificate.json').write_text(json.dumps(out, indent=1, default=str))
    print('CERTIFICATE CHECKED', json.dumps({k: out[k] for k in ('dstl_companion', 'recovery_set', 'table', 'reset_hold')}, default=str)[:900],
          '| runs:', [(r['target'], r['attack'], r['outcome'], r['holds']) for r in runs], f'({out["seconds"]:.0f}s)', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)   # POLICY [OUTPUT]
