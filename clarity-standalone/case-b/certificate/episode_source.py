"""Episode facts for the adversarial evaluation stage, read only from SysML.

Every value here comes from the uniform SysML model through the existing
extraction. Nothing is a Python constant:
- the start state, sensor memory and held input;
- the hold period and the episode deadline;
- the target range (#ScenarioConstraint);
- the #Completion predicate.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib


def require(value, message):
    if not value:
        raise ValueError(message)


def facts(device):
    from clarity.uniform_model import load, model_path
    from clarity.verification.linear_spec import extract_linear
    from clarity.verification.linear_contract import extract_contract
    path = model_path(device)
    u = load(path)
    spec = extract_linear(path, linear=True)
    contract = extract_contract(path, spec)
    policy = contract['policy']
    period = Q(spec['period'])
    require(period == u.value('plant::stepDurationSeconds', exact_value=True), 'extracted hold period differs from the plant step')
    deadline = u.value('controller::episodeDeadlineSeconds', exact_value=True) / period
    require(deadline.denominator == 1 and deadline > 0, 'episode deadline is not a whole number of holds')
    dwell = u.value('controller::requiredHoldSeconds', exact_value=True)
    # The completion input is the Neural action's in-parameter carrying
    # #Completion. Its expression is the extracted source binding.
    neural = [a for p in u.parser.part_defs.values() for a in p.action_defs if 'Neural' in a.metadata]
    require(len(neural) == 1, 'exactly one Neural action required')
    completion = [p.name for p in neural[0].in_params if 'Completion' in p.metadata]
    require(len(completion) == 1 and completion[0] in policy['bindings'], 'exactly one bound #Completion input required')
    # At the declared start, the held input leaves the state unchanged:
    # F x0 + G u0 + offset = 0 exactly.
    x0 = list(map(Q, spec['initial_state']))
    u0 = list(map(Q, spec['initial_input']))
    rates = [sum(Q(a)*x for a, x in zip(row, x0)) + sum(Q(b)*v for b, v in zip(g, u0)) + Q(c)
             for row, g, c in zip(spec['F'], spec['G'], spec['offset'])]
    inputs = list(policy['scenario_defaults'])
    constraints = policy['scenario_constraints']
    # The start set: each plant state is a #ScenarioInput with a range.
    state_keys = list(spec['state_keys'])
    # Plant start values that are #ScenarioInput are drawn from the source
    # start constraint; the others are fixed at their declared value.
    scenario_state = [k for k in state_keys if k in inputs]
    fixed = {k: Q(v) for k, v in zip(state_keys, spec['initial_state']) if k not in inputs}
    # The start set is a union of boxes, one per alternative of the source
    # start constraint (for the pendulum: the start groups, both tilt signs).
    partial = start_groups(constraints, scenario_state) if scenario_state else [[]]
    groups = [[g[scenario_state.index(k)] if k in scenario_state else (fixed[k], fixed[k]) for k in state_keys] for g in partial]
    require(any(all(lo <= Q(v) <= hi for (lo, hi), v in zip(g, spec['initial_state'])) for g in groups), 'SysML default start outside its groups')
    box = [(min(g[i][0] for g in groups), max(g[i][1] for g in groups)) for i in range(len(state_keys))]
    copies = equalities(constraints)
    targets = [k for k in inputs if k in policy['context']]
    return dict(device=device, model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_sha256=spec['source_sha256'], period=str(period), decisions=int(deadline),
                required_hold_seconds=str(dwell), state_fields=list(spec['state_fields']),
                initial_state=list(map(str, x0)), initial_input=list(map(str, u0)),
                initial_memory=list(contract['initial_memory']), delay=int(contract['sample_delay']),
                start_is_equilibrium=all(r == 0 for r in rates), start_rates=list(map(str, rates)),
                scenario_inputs=inputs, controller_inputs=targets, scenario_defaults=dict(policy['scenario_defaults']),
                scenario_constraints=constraints, state_keys=state_keys, memory_keys=list(spec['memory_keys']),
                start_box=[[str(lo), str(hi)] for lo, hi in box], start_copies=copies, completion_field=completion[0],
                scenario_state=scenario_state, fixed_state={k: str(v) for k, v in fixed.items()},
                start_groups=[[[str(lo), str(hi)] for lo, hi in g] for g in groups],
                completion=policy['bindings'][completion[0]])


def interval(constraints, key):
    """[lo, hi] for one scenario input, from the source #ScenarioConstraint."""
    from clarity.verification.linear_contract import evaluate
    lo, hi = [], []

    def walk(node):
        if node[0] == 'and':
            walk(node[1]); walk(node[2])
        elif node[0] in ('>=', '<=') and node[1] == ['ref', 'scenario:'+key]:
            (lo if node[0] == '>=' else hi).append(evaluate(node[2], {}, Q))
    for node in constraints:
        walk(node)
    require(len(lo) == 1 and len(hi) == 1, 'scenario input is not a single interval: '+key)
    return lo[0], hi[0]


def _atom(node):
    """(key, op, value) for 'scenario ref  op  literal', else None."""
    from clarity.verification.linear_contract import evaluate
    if node[0] in ('>=', '<=', '==') and node[1][0] == 'ref' and node[1][1].startswith('scenario:'):
        try:
            return node[1][1][9:], node[0], evaluate(node[2], {}, Q)
        except ValueError:
            return None
    return None


def _members(node):
    if node[0] == 'or':
        return _members(node[1])+_members(node[2])
    return [node]


def expand(node):
    """Every alternative of a constraint, as a list of its atoms."""
    if node[0] == 'and':
        return [a+b for a in expand(node[1]) for b in expand(node[2])]
    if node[0] == 'or':
        return [a for m in _members(node) for a in expand(m)]
    atom = _atom(node)
    return [[atom]] if atom else [[]]


def choose(node, rng):
    """The atoms of one alternative, chosen with equal chance at each 'or' chain."""
    if node[0] == 'and':
        return choose(node[1], rng)+choose(node[2], rng)
    if node[0] == 'or':
        members = _members(node)
        return choose(members[int(rng.integers(len(members)))], rng)
    atom = _atom(node)
    return [atom] if atom else []


def _box(atoms, keys):
    bounds = {}
    for key, op, value in atoms:
        if key not in keys:
            continue
        lo, hi = bounds.get(key, (None, None))
        if op in ('==', '>='):
            lo = value if lo is None else max(lo, value)
        if op in ('==', '<='):
            hi = value if hi is None else min(hi, value)
        bounds[key] = (lo, hi)
    require(set(bounds) == set(keys) and all(lo is not None and hi is not None and lo <= hi for lo, hi in bounds.values()),
            'a start alternative does not bound every plant start value')
    return [bounds[k] for k in keys]


def start_groups(constraints, keys):
    groups = []
    for node in constraints:
        for atoms in expand(node):
            if any(a[0] in keys for a in atoms):
                box = _box(atoms, keys)
                if box not in groups:
                    groups.append(box)
    require(groups, 'no SysML start groups')
    return groups


def equalities(constraints):
    """[(a, b)] for each source constraint 'a == b' between two scenario inputs."""
    out = []

    def walk(node):
        if node[0] == 'and':
            walk(node[1]); walk(node[2])
        elif node[0] == '==' and node[1][0] == node[2][0] == 'ref' and all(n[1].startswith('scenario:') for n in node[1:]):
            out.append([node[1][1][9:], node[2][1][9:]])
    for node in constraints:
        walk(node)
    return out


def scenario_allowed(fact, values):
    """Whether these scenario values (others at their defaults, equalities
    applied) satisfy every source #ScenarioConstraint."""
    from clarity.verification.linear_contract import evaluate
    require(set(values) <= set(fact['scenario_inputs']), 'unknown scenario input')
    scenario = {k: Q(v) for k, v in fact['scenario_defaults'].items()}
    scenario.update({k: Q(v) for k, v in values.items()})
    for a, b in fact['start_copies']:
        scenario[a] = scenario[b]
    environment = {'scenario:'+k: v for k, v in scenario.items()}
    return all(evaluate(node, environment, Q) for node in fact['scenario_constraints'])


def scenario_interval(fact, key=None):
    """[lo, hi] for the controller's scenario input (the target), or for key."""
    if key is None:
        key, = fact['controller_inputs']
    return interval(fact['scenario_constraints'], key)


def draw_start(fact, rng):
    """A start drawn as the SysML sampler does: one alternative of the start
    constraint (equal chance at each 'or'), then uniformly within it."""
    import math
    keys, scenario = fact['state_keys'], fact['scenario_state']
    atoms = [a for node in fact['scenario_constraints'] for a in choose(node, rng) if a[0] in scenario]
    drawn = dict(zip(scenario, _box(atoms, scenario))) if scenario else {}
    out = []
    for lo, hi in [drawn[k] if k in drawn else (Q(fact['fixed_state'][k]),)*2 for k in keys]:
        f = float(lo+(hi-lo)*Q(float(rng.random())))
        while not lo <= Q(f) <= hi:
            f = math.nextafter(f, 0. if f else 1.)
        out.append(f)
    return out


def reported_done(program, values, context, fact):
    """The source #Completion value for the reported packet the decision uses."""
    inputs = program.controller_inputs(values, context)
    done = inputs[fact['completion_field']]
    require(type(done) is bool, 'source completion is not Boolean')
    return done
