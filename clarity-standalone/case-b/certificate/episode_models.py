"""nuXmv model of one adversarial episode, from the SysML start to its end.

This is the combined proof's checked protected-loop model with the episode's own window.

What changes:
- The KF arrives converged (the runtime's converged start) and its error is
  bounded by the designated initial error bound. Start epoch -1 means the first packet the
  protected loop consumes is the attackable SysML time-0 reading.
- The horizon is the SysML deadline, in decisions.
- After a hold has executed, the SysML #Completion can end the episode
  (the reported value is arbitrary, since the attacker may fake it).

What does not change:
- No onset counter and no entry region. An attack that starts at decision k
  is an attack from decision 0 that is honest until k, and the model's
  reports are unconstrained from decision 0 onward.
- The arm-domain clause is still proved by induction, from the SysML start
  arm angle and the elapsed holds.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import copy
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from case_b_proof.final_models import protected_model, conjunction
from case_b_proof.preservation_models import number


def require(value, message):
    if not value:
        raise ValueError(message)


def negative_controls(context):
    """Each must give a counterexample: broken radius, actuator input, history,
    no start region, and (pendulum) no SysML arm start."""
    return ['radius', 'input', 'history', 'start-region']+(['start-arm'] if context.get('free_coordinate') else [])


def episode_context(context, fact, free):
    c = copy.deepcopy(context)
    require(c['device'] == fact['device'] and c['delay'] == fact['delay'], 'episode/context device or delay mismatch')
    require((free is None) == ('free_coordinate' not in c), 'free coordinate presence differs from the device context')
    if free is not None:
        lo, hi = map(Q, fact['start_box'][free['coordinate']])
        require(Q(free['period']) == Q(fact['period']) and Q(free['initial']) == max(abs(lo), abs(hi)),
                'free-coordinate certificate does not use the SysML start range and period')
    # Start epoch -1: the first packet the protected loop consumes is the
    # SysML time-0 reading; no packet is consumed before the first decision.
    require(c['start_epoch'] == -1, 'protected loop does not start at the converged start')
    c.update(horizon=fact['decisions'])
    if free is not None:
        c['free_coordinate'] = free
    return c


def model(context, case, *, broken=None):
    inherited = broken if broken in ('radius', 'input', 'history') else None
    c = copy.deepcopy(context)
    source, metadata = protected_model(c, case, broken=inherited)
    require(source.count('VAR physical_holds : integer;\n') == 1, 'protected model changed: holds counter')
    source = source.replace('VAR physical_holds : integer;\n', 'VAR physical_holds : integer;\nVAR reported_done : boolean;\n', 1)
    post = '    stage = m_post : m_ready;'
    require(source.count(post) == 1, 'protected model changed: post-hold transition')
    # The source publishes completion only after the decision's hold has run.
    source = source.replace(post, '    stage = m_post & reported_done : m_stopped;\n'+post, 1)
    if broken == 'start-region':
        # Drop the start-region premise. The induction must then fail.
        require(source.count('INIT current_domain\n') == 1, 'protected model changed: region INIT')
        source = source.replace('INIT current_domain\n', '', 1)
    if broken == 'start-arm':
        # Drop the SysML start arm angle: allow any value in the source domain.
        # The induction must then fail.
        free = c['free_coordinate']
        lines = [l for l in source.splitlines() if l.startswith('INIT free_position')]
        require(len(lines) == 1, 'protected model changed: free INIT')
        a = number(Q(free['allocated']))
        source = source.replace(lines[0], 'INIT free_position >= -'+a+' & free_position <= '+a)
    episode_clauses = [
        'start_epoch = -1',
        'physical_holds <= '+str(c['horizon']),
        'stage = m_stopped -> !advancing',
    ]
    head = 'INVARSPEC NAME chronological_protected_composition := '
    start = source.index(head)
    formula = source[start+len(head):].strip().removesuffix(';')
    source = source[:start]+'INVARSPEC NAME episode_safety := '+conjunction([formula, *episode_clauses])+';\n'
    return source, dict(
        macro_order=metadata['macro_order'], horizon=c['horizon'], start_epoch=-1,
        user_error_bound=case['initial_error'], onset='any decision; covered as an honest prefix of a decision-0 attack',
        completion='after the decision hold has executed; reported value unconstrained',
        free_arm=(dict(initial=c['free_coordinate']['initial'], allocated=c['free_coordinate']['allocated']) if c.get('free_coordinate') else None),
        retained_cusum=['0', c['threshold']])
