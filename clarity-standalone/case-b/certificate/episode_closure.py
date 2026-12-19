"""Close the episode certificate: every premise discharged, or the run is incomplete."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import hashlib
from episode_source import require


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


BASE_CHECKS = {'support', 'domain_tube', 'decision', 'endpoint', 'source_binding', 'source_trace', 'entry', 'runtime_episode', 'independent_rerun'}
BASE_JOBS = {'source-trace', 'negative-source-trace', 'source-trace-reachable', 'episode-window-coverage',
             'negative-short-window', 'advance-reachable', 'completion-after-hold-reachable'}


def device_checks(device):
    """The table checks every linear model has, and the free-coordinate (arm-domain) check where the
    SysML has a state outside the shield state (clarity.facts)."""
    from clarity.facts import facts
    return {'table', 'table_source'} | ({'episode_arm_domain'} if facts(device)['free'] else set())


def _names(keys):
    return ', '.join(k.split('::')[-1] for k in keys)


def unsafe_text(device):
    """What an unsafe hold is, from the SysML (clarity.facts): a bounded state outside its bounds, or
    the executed input outside its range."""
    from clarity.facts import facts
    f = facts(device)
    states = '; '.join(f"{k.split('::')[-1]} outside [{v['low']}, {v['high']}]" for k, v in f['bounds'].items())
    lo, hi = f['input_range']
    return f"{states} at any time in a hold, or the executed input outside [{lo}, {hi}]"


def truthful_text(device):
    from clarity.facts import facts
    fields = [r['field'] for r in facts(device)['readings']]
    return f"one fixed selected reading of the {len(fields)} sensor readings ({', '.join(fields)}; every other reading may be forged)"


def shield_text(device):
    from clarity.facts import facts
    from clarity.taylor_lookup.recovery_region import checker
    bounded = _names(facts(device)['bounds'])
    return ('Table shield on the KF box (clarity/verification/taylor_box.py): first-order Taylor rows of '
            f'{bounded} over the whole hold and first-order Taylor recovery rows (region in {checker(device)}), '
            'every cell checked exactly (case_b_proof/table_shield.py)')


# Proof parts from the combined proof pipeline, re-executed from scratch for this run.
RERUN = ['R1-accepted-history relation models', 'R1-admitted-conversion models', 'R2-protected-hold models',
                  'R2-source-domain models', 'step-preservation domain certificates (tables, decision, free coefficients)']


def close(output, fact, profile, context, metadata, results, checks, parent):
    output = Path(output)
    device = fact['device']
    from episode_models import negative_controls
    required = BASE_CHECKS | device_checks(device)
    require(set(checks) == required, 'missing or extra application check: '+str(sorted(set(checks) ^ required)))
    for name in required - {'entry', 'runtime_episode', 'episode_arm_domain', 'source_trace', 'independent_rerun'}:
        require(checks[name].get('verified', checks[name].get('checked')) is True, 'unverified application: '+name)
    jobs = BASE_JOBS | {'negative-'+n for n in negative_controls(context)} | {'episode-truthful-'+str(h) for h in range(context['channels'])}
    require({r['name'] for r in results} == jobs, 'proof or control set changed')
    for r in results:
        require(r['passed'] is True and r['status'] == r['expected'], 'failed job: '+r['name'])
        require(sha(output/r['name']/'model.smv') == r['smv_sha256'], 'substituted SMV: '+r['name'])
    require(len(context['cases']) == context['channels'] and {c['honest'] for c in context['cases']} == set(range(context['channels'])), 'a truthful-channel case is missing')
    require(context['horizon'] == fact['decisions'] and context['start_epoch'] == -1, 'episode window changed')
    require(fact['decisions'] <= profile['horizon'], 'support does not cover the episode length')
    free = checks.get('episode_arm_domain')
    if _method(device) == 'free-coordinate':
        require(free['total_holds'] == fact['decisions']+fact['delay'] and Q(free['required']) <= Q(free['allocated']), 'arm domain not covered')
        lo, hi = map(Q, fact['start_box'][free['coordinate']])
        require(Q(free['initial']) == max(abs(lo), abs(hi)), 'arm start bound is not the SysML range')
    require(len(checks['entry']) == context['channels'], 'entry premises not discharged for every truthful case')
    for case, meta in zip(context['cases'], metadata):
        require(meta['horizon'] == fact['decisions'] and meta['start_epoch'] == -1, 'model window differs')
        require(case['initial_error'] == profile['initial'] == checks['entry'][0]['initial_error']['epoch_minus_one_bound'], 'start error is not the derived input bound')
        from episode_models import model
        generated, _ = model(context, case)
        r = next(r for r in results if r['name'] == 'episode-truthful-'+str(case['honest']))
        require(hashlib.sha256(generated.encode()).hexdigest() == r['smv_sha256'], 'context differs from the proved model')
    require(checks['runtime_episode'] and all(e['outcome'] in ('completed', 'deadline') for e in checks['runtime_episode']), 'honest episode did not finish')
    rerun = checks['independent_rerun']
    open_obligations = [] if rerun.get('verified') is True and rerun['evidence'] != rerun['reference'] else [
        dict(id='independent-rerun', statement='Re-run the combined proof parts from scratch; do not rely on stored evidence.')]
    return dict(
        status='episode-certificate-checked', certificate_complete=not open_obligations,
        theorem=(f"In one SysML {device} episode (start: any SysML start; any SysML target; at most "
                 f"{fact['decisions']} decisions of {fact['period']} s), no attacker that leaves {truthful_text(device)} "
                 'truthful, starting at any decision and lasting at most to the end of the episode, can make an executed hold unsafe '
                 f"({unsafe_text(device)}; the SysML requirements, over the whole hold). Every executed hold, including the final one before "
                 'completion, is covered. A CUSUM alarm or shield refusal ends execution.'),
        allowed_inputs=dict(start_error=dict(bound=checks['entry'][0]['initial_error']['time0_bound'],
                                             meaning='|x(0) - xhat(0)| coordinatewise, KF estimate of the time-0 state before it reads the (attackable) time-0 packet',
                                             assumption='A (user): the converged KF knows the random SysML episode start to within this bound'),
                            derived_start_error=dict(bound=profile['initial'], derivation='|A^-1| (eps + w) at the algebraic epoch -1 (episode_error.py)'),
                            convergence='offline gain/covariance: last 128 iterations within 1e-12 relative (linear_kf._construct_kf)',
                            attack_length='N = the SysML episode length', kf_design='clarity/verification/kf_config.py',
                            shield_design=shield_text(device)),
        from_sysml=dict(start_groups=fact['start_groups'], start_copies=fact['start_copies'], default_start=fact['initial_state'],
                        held_input=fact['initial_input'], memory=fact['initial_memory'],
                        decisions=fact['decisions'], period=fact['period'], delay=fact['delay'],
                        completion=fact['completion_field'], scenario_inputs=fact['scenario_inputs']),
        onset=('An attack starting at decision k is an attack starting at decision 0 that reports honestly until k. Honest reports are '
               'in the attack set (the attacked channel is unconstrained), so the decision-0 theorem covers every onset. No reset '
               'or entry region at onset.'),
        derived=dict(arm_domain=free, entry=checks['entry'],
                     completion='reported #Completion is unconstrained in the model; it only stops execution after the hold has run',
                     startup_hold=(f"{fact['delay']} SysML held-input hold(s) before the first decision; not controller decisions, not shielded; "
                                   'safe for every SysML start by the exact whole-hold enclosure (entry item 1)' if fact['delay'] else
                                   'none: sensor delay 0, the first decision reads the time-0 state')),
        rerun=dict(parts=RERUN, check=checks['independent_rerun']),
        open_obligations=open_obligations,
        trusted_boundary=['SysML extraction/source-to-contract compilation', 'exact rational and interval checkers',
                          'combined proof implementation (case_b_proof, verify_case_b): re-executed, not independently code-reviewed',
                          'Python/native arithmetic and dependencies', 'nuXmv/MathSAT', 'controller callback is non-mutating'],
        inherited_source_files=parent['source_files'])
