"""Case B certificate for one SysML evaluation episode, for a linear KF device.

Theorem: in one episode from any SysML start, no attacker allowed by the
truthful-channel restriction can make the system execute an unsafe hold,
including the final hold before completion. Alarm or refusal ends execution.

Steps:
1. Check that the application is unchanged since the proof hashed it, and that the
   evidence is a fresh re-run of the combined proof pipeline on it.
2. Read the episode facts from SysML.
3. Recompute the support witnesses for the start error (Assumption A).
4. Recheck the device's numeric and source applications (table shield:
   every table cell and its source/domain certificate; decision and endpoint certificates).
5. Pendulum only: recompute the arm-domain certificate for this episode.
6. Prove the episode model in nuXmv, with negative controls and reachability.
7. Discharge every INIT premise from the SysML start or the input.
8. Run honest SysML episodes in the real runtime.
9. Write the closure: every obligation must be discharged, or the run fails.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import argparse, copy, hashlib, json, math, os, subprocess, sys, time
from fractions import Fraction
from pathlib import Path


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str)+'\n')


def models(root):
    return {str(p.relative_to(root)): sha(p) for p in root.rglob('model.smv')}


def outcomes(root):
    rows = {}
    for p in root.rglob('result.json'):
        r = json.loads(p.read_text())
        if 'status' in r:
            rows[str(p.relative_to(root))] = [r['status'], r.get('expected'), r.get('passed')]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=__import__('clarity.methods', fromlist=['linear_models']).linear_models(), required=True)
    for name in ('source', 'proof', 'evidence', 'parent', 'start-error', 'output', 'bundles'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--reference', type=Path, help='an earlier run of the same pipeline, to compare against')
    a = p.parse_args()
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve())
    if a.output.is_relative_to(a.source) or a.output.is_relative_to(a.parent):
        raise ValueError('output must be separate from the checked inputs')
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    here = Path(__file__).parent
    sys.path[:0] = [str(here), str(a.source), str(a.source/'rl'), str(a.source/'sysml-models'), str(a.proof)]
    implementation = {str(v): sha(v) for v in sorted(here.glob('*.py'))}
    design_file = a.source/'sysml-models/uniform'/a.device/'design.json'   # the evidence runs' seed (case_b.certificate_runs)
    inputs = {str(v): sha(v) for v in [a.start_error, *[a.parent/n for n in ('setup.json', 'envelope.json', 'certificates.jsonl')], design_file]}
    from clarity.paths import shown, shown_argv
    write(a.output/'invocation.json', dict(command=shown_argv(sys.argv), implementation_sha256={shown(k): v for k, v in implementation.items()},
                                           input_sha256={shown(k): v for k, v in inputs.items()}))
    from onset_closure import inherited
    from episode_source import facts, require, scenario_interval, draw_start
    device = a.device

    # 1. Pinned source, and a fresh re-run of the combined pipeline on it.
    parent = inherited(a.source, a.proof, a.evidence)
    write(a.output/'inherited-theorems.json', parent)
    fresh = json.loads((a.evidence/'invocation.json').read_text())
    from clarity.paths import located
    require(located(fresh['command'][fresh['command'].index('--output')+1]).resolve() == a.evidence, 'evidence was not produced at this location')
    same = None if a.reference is None else models(a.evidence) == models(a.reference) and outcomes(a.evidence) == outcomes(a.reference)
    rerun = dict(verified=same is not False, models=len(models(a.evidence)), results=len(outcomes(a.evidence)),
                 evidence=shown(a.evidence), reference=None if a.reference is None else shown(a.reference), matches_reference=same,
                 summary=json.loads((a.evidence/'summary.json').read_text())['status'])
    require(rerun['verified'] and rerun['summary'] == 'passed' and a.evidence != a.reference, 'fresh re-run failed or differs from the reference run')
    print('1. Pinned application unchanged; fresh re-run of the combined proof pipeline.', flush=True)

    # 2. Episode facts.
    fact = facts(device)
    write(a.output/'episode-facts.json', fact)
    print(f"2. SysML {device} episode: {fact['decisions']} decisions of {fact['period']} s, delay {fact['delay']}, "
          f"{len(fact['start_groups'])} start group(s).", flush=True)

    # 3. Support witnesses for the start error.
    from episode_envelope import load_input, construct
    from episode_error import derive
    parent_profile = json.loads((a.parent/'setup.json').read_text())['profile']
    user = load_input(a.start_error, parent_profile)
    derivation = derive(parent_profile, user['kf'])
    # One converged start (Assumption A): the bundle, its radius and its drift are proven from this start error.
    rule = json.loads((a.parent/'setup.json').read_text())['source_setup'].get('drift_rule', {})
    require([Fraction(v) for v in user['physical']] == [Fraction(v) for v in parent_profile['start_error']],
            'the start-error input differs from the bundle')
    require([Fraction(v) for v in derivation['epoch_minus_one_error']] == [Fraction(v) for v in parent_profile['initial']]
            == [Fraction(v) for v in rule.get('initial_error', [])], 'the bundle or its drift was not computed from this start error')
    write(a.output/'start-error-derivation.json', dict(user=user, **derivation))
    envelope = construct(a.parent, derivation['epoch_minus_one_error'], user, a.output/'envelope')
    write(a.output/'support.json', envelope)
    profile = json.loads((a.output/'envelope/setup.json').read_text())['profile']
    require(fact['decisions'] <= profile['horizon'], 'episode longer than the support attack length')
    print(f"3. Support witnesses recomputed and exactly rechecked; radius {envelope['radius']}.", flush=True)

    # 4. Device applications.
    from episode_bundle import checked_bundle, record_checked
    bundle = checked_bundle(a.output/'envelope', fact, parent=a.parent)
    record_checked(a.output/'envelope', a.parent)   # the checked files' hashes, for the later readers of this run
    from clarity.verification.kf_dispatch import canonical
    from case_b_proof.numerical_application import bind_numerical
    from case_b_proof.history_application import bind_history
    from case_b_proof.domain_closure import linear_decision_certificate, endpoint_coefficient_certificate, free_source_coordinate_certificate
    from case_b_proof.final_context import context, bind_composition, linear_domain_tube
    from case_b_proof.source_trace import trace_model
    from case_b_proof.history_models import window_coverage_model
    from case_b_proof.runner import run_job
    from tools.prove_kf_shields import Job
    domains = json.loads((a.evidence/'step-preservation/domain-certificates.json').read_text())
    checks = dict(support=envelope['independent_polynomial_check'], domain_tube=linear_domain_tube(profile),
                  decision=linear_decision_certificate(profile), endpoint=endpoint_coefficient_certificate(profile))
    require(checks['decision'] == domains['decisions'][device], 'decision conversion theorem changed')
    require(checks['endpoint'] == domains['endpoints'][device], 'endpoint coefficient theorem changed')
    # Table shield: both devices use clarity/verification/taylor_box.py.
    # Recheck the table (every cell: Taylor safety rows and recovery rows) and its
    # source/domain certificate against the combined proof.
    from clarity.verification.taylor_box import taylor_selector_factory
    from case_b_proof.table_shield import check_table
    from case_b_proof.domain_closure import table_source_certificate
    stored = json.loads((a.evidence/'table-shield-proofs.json').read_text())[device]
    table = check_table(device, a.source, profile)
    keys = ('verified', 'input_sha256', 'cells', 'recovery_cells_checked', 'refusing_cells')
    require({k: table[k] for k in keys} == {k: stored[k] for k in keys}, 'table shield check differs from the combined proof')
    checks.update(table=table, table_source=table_source_certificate(profile, device))
    require(checks['table_source'] == domains['tables'][device], 'table source certificate changed')
    selector_factory = taylor_selector_factory
    bindings = dict(composition=bind_composition(a.source), history=bind_history(a.source), numerical=bind_numerical(a.source))
    for binding in bindings.values():
        require(binding['verified'] and all(parent['source_sha256'].get(k) == v for k, v in binding['source_sha256'].items()), 'source application identity mismatch')
    checks['source_binding'] = dict(verified=True, bindings=bindings)
    checks['independent_rerun'] = rerun
    print('4. Numeric and source applications rechecked.', flush=True)

    # 5. Pendulum arm domain over this episode, from its largest SysML start.
    free = None
    if _method(device) == 'free-coordinate':
        episode_profile = copy.deepcopy(profile)
        episode_profile.update(horizon=fact['decisions'])
        arm = domains['free_coordinates'][0]['coordinate']
        lo, hi = map(Fraction, fact['start_box'][arm])
        episode_profile['construction']['model']['initial_state'][arm] = str(max(abs(lo), abs(hi)))
        free, = free_source_coordinate_certificate(episode_profile)
        inherited_free = domains['free_coordinates'][0]
        require({k: free[k] for k in ('coordinate', 'period', 'derivative_bound', 'allocated')} ==
                {k: inherited_free[k] for k in ('coordinate', 'period', 'derivative_bound', 'allocated')},
                'arm-domain coefficients differ from the checked source certificate')
        checks['episode_arm_domain'] = free
        print(f"5. Arm domain: start {float(Fraction(free['initial'])):.4f}, {free['total_holds']} holds need "
              f"{float(Fraction(free['required'])):.3f} rad of {float(Fraction(free['allocated'])):.3f}.", flush=True)

    # 6. nuXmv.
    from episode_models import episode_context, model, negative_controls
    c = episode_context(context(device, a.output/'envelope', domains), fact, free)
    text = (a.source/'clarity/verification/kf_checked_runtime.py').read_text()
    trace, trace_binding = trace_model(text)
    checks['source_trace'] = trace_binding
    jobs = [Job('source-trace', trace, engine='induction'),
            Job('negative-source-trace', trace_model(text, broken=True)[0], expected='counterexample', engine='ic3-full', selected_property='source_call_trace_refines_composition'),
            Job('source-trace-reachable', trace+'INVARSPEC NAME advance_reachable := !advancing;\n', expected='counterexample', engine='ic3-full', selected_property='advance_reachable'),
            Job('episode-window-coverage', window_coverage_model(fact['decisions'], profile['suffix'])),
            Job('negative-short-window', window_coverage_model(4, 2, broken=True), expected='counterexample', selected_property='every_actual_step_has_a_complete_window')]
    metadata, smvs = [], {}
    for case in c['cases']:
        smv, meta = model(c, case)
        metadata.append(meta)
        smvs[case['honest']] = smv
        jobs.append(Job('episode-truthful-'+str(case['honest']), smv, engine='induction'))
    for broken in negative_controls(c):
        jobs.append(Job('negative-'+broken, model(c, c['cases'][0], broken=broken)[0], expected='counterexample', engine='ic3-full', selected_property='episode_safety'))
    first = smvs[c['cases'][0]['honest']]
    jobs.append(Job('advance-reachable', first+'INVARSPEC NAME advance_reachable := !advancing;\n', expected='counterexample', engine='ic3-full', selected_property='advance_reachable'))
    jobs.append(Job('completion-after-hold-reachable', first+'INVARSPEC NAME completion_reachable := !(stage = m_stopped & reported_done & physical_holds >= 1);\n',
                    expected='counterexample', engine='ic3-full', selected_property='completion_reachable'))
    from clarity.design import load as _design
    timeout = int(_design(device)['case_b']['nuxmv_timeout_seconds'])   # each nuXmv proof's time (design file)
    results = [run_job(j, a.output, a.source/'tools/nuxmv/bin/nuXmv', timeout) for j in jobs]
    write(a.output/'results.json', results)
    require(all(r['passed'] for r in results), 'an episode proof, negative control or reachability check failed')
    print('6. nuXmv: episode inductions, negative controls and reachability passed.', flush=True)

    # 7-8. A real episode start, and honest SysML episodes in the runtime.
    import numpy as np
    import tools.evaluate_repaired_kf_shields as repaired
    from clarity.verification.kf_checked_runtime import SourceModelIO
    from episode_runtime import EpisodeExecution, EpisodeController, run_episode, prepare_actor
    from episode_entry import entry
    model_, state, actor, _, origin = repaired.controller(device, 0, a.bundles)
    key, = fact['controller_inputs']
    lo, hi = scenario_interval(fact)

    def inside(bound):
        f = float(bound)
        while not (lo <= Fraction(f) <= hi):
            f = math.nextafter(f, 0.)
        return str(Fraction(f))
    rng = np.random.default_rng(json.loads(design_file.read_text())['case_b']['certificate_runs']['seed'])
    default = fact['scenario_defaults'][key]
    scenarios = [(None, {key: default})]+[(draw_start(fact, rng), {key: t}) for t in (default, inside(lo), inside(hi))]
    import cvxpy as cp
    original_solve = cp.Problem.solve

    def forbid(*args, **kwargs):
        raise AssertionError('SDP called during runtime')
    honest_runs = []
    for index, (start, scenario) in enumerate(scenarios):
        io = SourceModelIO(device, model_, start)
        owner = EpisodeExecution(bundle, io, EpisodeController(prepare_actor(device, actor.fork(), io), fact, scenario), fact,
                                 user['kf'], selector_factory=selector_factory)
        cp.Problem.solve = forbid
        try:
            with repaired.admission_guard(owner):
                owner.initialize()
            if index == 1:
                begin = dict(start_error=owner.statistics['start_error'], start_estimate=owner.statistics['start_estimate'],
                             user_error=user['physical'], user_error_kf=user['kf'], startup_holds=owner.io.commits,
                             first_packet_epoch=owner.io.packet.epoch,
                             cusum=str(owner.cusum), alarm=owner.alarm, gate=dict(owner.gate.state))
                checks['entry'] = [entry(fact, c, case, profile, smvs[case['honest']], begin, domains) for case in c['cases']]
            run = run_episode(owner, guard=repaired.admission_guard)
        finally:
            cp.Problem.solve = original_solve
        require(run['outcome'] in ('completed', 'deadline'), 'honest SysML episode alarmed or refused: '+str(run['reason']))
        honest_runs.append(dict(start=start, scenario=scenario, outcome=run['outcome'], decisions=run['decisions'], statistics=run['statistics'], online_sdps=0))
    checks['runtime_episode'] = honest_runs
    print('7-8. Entry premises discharged; honest SysML episodes: '+', '.join(r['outcome']+'@'+str(r['decisions']) for r in honest_runs)+'.', flush=True)
    write(a.output/'contexts.json', c)
    write(a.output/'episode-interfaces.json', metadata)
    write(a.output/'application-checks.json', checks)

    testenv = dict(os.environ, EPISODE_RUN=str(a.output), PYTHONPATH=os.pathsep.join(sys.path))
    with (a.output/'tests.log').open('w') as log:
        test = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp='+str(a.output/'test-tmp'),
                               str(here/'test_episode.py')], env=testenv, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    require(test.returncode == 0, 'episode tests failed; see tests.log')
    from episode_closure import close
    closure = close(a.output, fact, profile, c, metadata, results, checks, parent)
    write(a.output/'closed-dependencies.json', closure)
    inherited(a.source, a.proof, a.evidence)
    require(all(sha(p) == h for p, h in inputs.items()), 'input changed during verification')
    require(all(sha(p) == h for p, h in implementation.items()), 'implementation changed during verification')
    summary = dict(status=closure['status'], device=device, certificate_complete=closure['certificate_complete'],
                   theorem=closure['theorem'], decisions=fact['decisions'], radius=envelope['radius'],
                   proved_invariants=sum(r['true'] for r in results if r['expected'] == 'proved'),
                   negative_controls=sum(r['passed'] for r in results if r['name'].startswith('negative-')),
                   open_obligations=closure['open_obligations'], closure_sha256=sha(a.output/'closed-dependencies.json'),
                   seconds=time.monotonic()-started)
    write(a.output/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
