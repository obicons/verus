"""Compile the source controller call and its persistent-state dependency cone.

The controller is the uniform model's part that owns the #Neural action. Its
step is compiled in source order: the reading it accepts from the sensor
becomes the raw packet ('raw:<field>'), the #Neural call's arguments become the
policy bindings, and the controller attributes those bindings read become its
persistent context ('context:<key>'), with their updates in the same step
('command:<output>' for the policy's result). #ScenarioInput attributes and the
#ScenarioConstraint constraints define the scenario the context starts from.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


def references(node):
    if not isinstance(node,list):return set()
    if node[0]=='ref':return {node[1]}
    if node[0] in ('number','integer'):return set()
    return set().union(*(references(part) for part in node[1:] if isinstance(part,list)))


def _writers(u, key):
    """(context, where) of every assignment to `key` or a part of it."""
    from sysml_parser import AssignStmt, IfStmt
    found = []

    def walk(statements, context, where):
        for stmt in statements:
            if isinstance(stmt, IfStmt):
                walk(stmt.body, context, where); walk(stmt.else_body, context, where)
            elif isinstance(stmt, AssignStmt):
                target = u.origin(f"{context}::" + "::".join(stmt.target))
                if target == key or target.startswith(key+'::') or key.startswith(target+'::'):
                    found.append((context, where))
    for context, body in u.parser.step_action_bodies:
        walk(body, context, 'step')
    for context, machine in u.parser.instance_state_machines.items():
        for t in machine.transitions:
            walk(t.do_action or [], context, 'transition')
    return found


def compile_policy(u, spec):
    from sysml_parser import (AcceptStmt, AssignStmt, ItemDeclStmt, SendStmt, InParamStmt,
                              SubactionCallStmt, InputBindingStmt)
    from clarity.uniform_model import exact
    from .linear_contract import Expression, evaluate
    from .linear_spec import controller_step, policy_call, sensor_step, scenario_inputs
    _, owner, body = controller_step(u)
    call, action, outputs = policy_call(u, body, owner)
    output = outputs[0].name
    _, _, _, _, kind, _ = sensor_step(u)
    fields = list(spec['full_reading_fields'])
    readings = {s.var_name for s in body if isinstance(s, AcceptStmt) and s.type_name == kind}
    if len(readings) != 1:
        raise ValueError('the controller must accept one sensor reading')
    scenario = set(scenario_inputs(u))
    items, updates = {}, {}
    called = False

    def lookup(key, p):
        if key is None:
            if p[0] in readings and len(p) == 2:
                if p[1] not in fields:
                    raise ValueError('unreported source reading field '+p[1])
                return Expression.variable('raw:'+p[1])
            if p[0] == call.name and len(p) == 2:
                if not called or p[1] != output:
                    raise ValueError('the policy output is read before the call')
                return Expression.variable('command:'+p[1])
            if p[0] in items and len(p) == 2:
                return items[p[0]].get(p[1])
            return None
        if key in updates:
            return updates[key]
        if key in u.state_keys:
            raise ValueError('source controller input reads unreported physical state')
        if u.is_mutable(key) or key in scenario:
            return Expression.variable('context:'+key)
        return None
    bindings = None
    for stmt in body:
        if isinstance(stmt, (InParamStmt, AcceptStmt, SendStmt)):
            continue
        if isinstance(stmt, ItemDeclStmt):
            items[stmt.name] = {}
        elif isinstance(stmt, SubactionCallStmt) and stmt is call:
            bindings = {}
            for b in stmt.bindings:
                if not isinstance(b, InputBindingStmt):
                    raise ValueError('unsupported source controller argument')
                bindings[b.name] = Expression(u.evaluate(b.expr, owner, Expression, lookup)).node
            called = True
        elif isinstance(stmt, AssignStmt):
            value = u.evaluate(stmt.expr, owner, Expression, lookup)
            if stmt.target[0] in items:
                if len(stmt.target) != 2:
                    raise ValueError('unsupported source controller item assignment')
                items[stmt.target[0]][stmt.target[1]] = value
            else:
                updates[u.origin(f"{owner}::" + "::".join(stmt.target))] = value
        else:
            raise ValueError('unsupported source controller-state statement: '+type(stmt).__name__)
    if bindings is None:
        raise ValueError('source controller call was not compiled')
    interface = {p.name: p.type_name for p in action.in_params}
    if set(bindings) != set(interface):
        raise ValueError('source controller interface/binding mismatch')
    # The context the policy reads, closed under the updates that feed it.
    needed = {r[len('context:'):] for n in bindings.values() for r in references(n) if r.startswith('context:')}
    while True:
        expanded = set(needed)
        for key in needed:
            if key in updates:
                expanded |= {r[len('context:'):] for r in references(Expression(updates[key]).node)
                             if r.startswith('context:')}
        if expanded == needed:
            break
        needed = expanded
    for key in needed:
        if any(w != (owner, 'step') for w in _writers(u, key)):
            raise ValueError('controller state is written outside the compiled owning action: '+key)
    context_updates = {}
    for key in sorted(needed):
        node = Expression(updates[key]).node if key in updates else ['ref', 'context:'+key]
        if any(not r.startswith(('context:', 'raw:', 'command:')) for r in references(node)):
            raise ValueError('controller state depends on an unsupported source input')
        context_updates[key] = node
    # Initial context: scenario inputs are symbolic; other state starts at its source literal.
    part = lambda key: u.parser.part_defs[u.parser.part_instances[key.rsplit('::', 1)[0]].part_type]
    types, programs, defaults = {}, {}, {}
    scenario_values = {key: u.initial(key) for key in sorted(scenario)}
    environment = {'scenario:'+k: v for k, v in scenario_values.items()}
    for key in sorted(needed):
        declared = part(key).attributes.get(key.rsplit('::', 1)[1])
        types[key] = declared if declared in ('Boolean', 'Integer') else 'Real'
        if key in scenario:
            programs[key] = ['ref', 'scenario:'+key]
        else:
            value = u.initial(key)
            programs[key] = ['number', value] if type(value) is bool else ['number', str(value)]
        value = evaluate(programs[key], environment, Q)
        defaults[key] = bool(value) if types[key] == 'Boolean' else int(value) if types[key] == 'Integer' else float(value)
    constraints = []
    for c in u.parser.parsed_constraints:
        if 'ScenarioConstraint' in c.metadata:
            constraints.append(Expression(u.evaluate(
                c.expression, c.context, Expression,
                lambda k, p: Expression.variable('scenario:'+k) if k in scenario else None)).node)
    return dict(definition=action.name, owner=owner, action='step', call=call.name, fields=list(interface),
                types=interface, bindings=bindings, context=sorted(needed), context_defaults=defaults,
                context_program=programs, context_types=types, context_updates=context_updates,
                scenario_defaults={k: str(v) for k, v in scenario_values.items()},
                scenario_constraints=constraints, output=output)
