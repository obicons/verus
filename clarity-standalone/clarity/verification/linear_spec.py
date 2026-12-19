"""Compile a uniform SysML model's linear equations and estimator design into exact data.

Every model fact is read from the model's uniform SysML file through
UniformModel: the plant's #ContinuousHold rates, the sensor part's step (its
reported readings and the sensor memory they read), the hold period, the
execution order that fixes the measurement timing, the controller's command
and the actuator's guarded transitions. Expressions are evaluated in an
injected exact arithmetic, so the same source can be read as polynomials,
interval bounds or generated expressions. The estimator design (selected
measurements, coordinates, covariance weights, initialization, stabilization
settings) is per-model Python configuration in clarity.verification.kf_config;
it is not part of the SysML models.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from functools import lru_cache
from pathlib import Path
import hashlib

from calculations import Record
from clarity.uniform_model import load



class Polynomial:
    """Sparse rational polynomials. A monomial is a sorted tuple of symbols."""
    def __init__(self, value=0, *, terms=None):
        if isinstance(value, Polynomial):
            self.terms = value.terms.copy()
        elif terms is not None:
            self.terms = {tuple(k): Q(v) for k, v in terms.items() if v}
        else:
            if isinstance(value, float):
                raise ValueError('a source number must not pass through binary64')
            self.terms = {(): Q(value)} if Q(value) else {}

    @classmethod
    def variable(cls, name): return cls(terms={(name,): Q(1)})
    def __add__(self, other):
        other = Polynomial(other)
        out = self.terms.copy()
        for key, value in other.terms.items(): out[key] = out.get(key, Q(0)) + value
        return Polynomial(terms=out)
    __radd__ = __add__
    def __neg__(self): return Polynomial(terms={k: -v for k, v in self.terms.items()})
    def __sub__(self, other): return self + -Polynomial(other)
    def __rsub__(self, other): return Polynomial(other) + -self
    def __mul__(self, other):
        other = Polynomial(other)
        out = {}
        for a, av in self.terms.items():
            for b, bv in other.terms.items():
                key = tuple(sorted(a + b))
                out[key] = out.get(key, Q(0)) + av * bv
        return Polynomial(terms=out)
    __rmul__ = __mul__
    def __truediv__(self, other):
        other = Polynomial(other)
        if any(key for key in other.terms):
            raise ValueError('source division depends on state or input')
        denominator = other.terms.get((), Q(0))
        if not denominator: raise ValueError('zero source denominator')
        return Polynomial(terms={key: value / denominator for key, value in self.terms.items()})
    def __rtruediv__(self, other): return Polynomial(other) / self
    def __pow__(self, exponent):
        exponent = Polynomial(exponent).constant()
        if exponent.denominator != 1 or exponent < 0: raise ValueError('unsupported source power')
        out = Polynomial(1)
        for _ in range(int(exponent)): out = out * self
        return out
    def constant(self):
        if any(key for key in self.terms): raise ValueError('source condition depends on an unknown value')
        return self.terms.get((), Q(0))
    def __lt__(self, other): return (self - other).constant() < 0
    def __le__(self, other): return (self - other).constant() <= 0
    def __gt__(self, other): return (self - other).constant() > 0
    def __ge__(self, other): return (self - other).constant() >= 0
    def __eq__(self, other): return (self - other).constant() == 0
    def __ne__(self, other): return (self - other).constant() != 0
    def __bool__(self): return bool(self.constant())
    def affine(self, symbols):
        if any(len(key) > 1 for key in self.terms): raise ValueError('source expression is not linear/affine')
        unknown = {key[0] for key in self.terms if key} - set(symbols)
        if unknown: raise ValueError('unresolved source symbols: ' + repr(sorted(unknown)))
        return [self.terms.get((name,), Q(0)) for name in symbols], self.terms.get((), Q(0))




def solve_initial_input(rows, rhs, count):
    equations=[list(map(Q,row))+[Q(value)] for row,value in zip(rows,rhs)]
    pivots=[];cursor=0
    for col in range(count):
        found=next((i for i in range(cursor,len(equations)) if equations[i][col]),None)
        if found is None:raise ValueError('the source reset does not determine executed input')
        equations[cursor],equations[found]=equations[found],equations[cursor]
        value=equations[cursor][col];equations[cursor]=[v/value for v in equations[cursor]]
        for i in range(len(equations)):
            if i!=cursor:
                value=equations[i][col]
                equations[i]=[a-value*b for a,b in zip(equations[i],equations[cursor])]
        pivots.append(cursor);cursor+=1
    if any(not any(row[:count]) and row[-1] for row in equations):raise ValueError('inconsistent source reset observations')
    return [equations[pivots[i]][-1] for i in range(count)]


def model_name(path):
    """The model a SysML file defines: the model folder under sysml-models/uniform whose SysML
    declares the same package (a "Temporary" suffix marks a model still being written in the
    uniform style), so a copy anywhere (for example a test's edited source) gets the same KF design."""
    from clarity.verification.uniform import MODELS
    package = (load(path).parser.package_name or '').removesuffix('Temporary')
    found = [m for m, p in MODELS.items() if (load(p).parser.package_name or '').removesuffix('Temporary') == package]
    if len(found) != 1:
        raise ValueError(f'no linear KF design for package {package}')
    return found[0]


# -- the parts of the closed loop -------------------------------------------------
def _steps(u):
    return [(context, body) for context, body in u.parser.step_action_bodies]


def sensor_step(u):
    """(index, context, statements, item, kind, port) of the sensor: the one
    part whose step reads the plant state and sends an item."""
    from sysml_parser import SendStmt, ItemDeclStmt, RefExpr
    plant = set(u.state_keys)
    found = []
    for index, (context, body) in enumerate(_steps(u)):
        if context == u.plant_context:
            continue
        sends = [s for s in body if isinstance(s, SendStmt)]
        items = {s.name: s.type_name for s in body if isinstance(s, ItemDeclStmt)}
        reads = set()

        def walk(e):
            if isinstance(e, RefExpr) and e.path[0] not in items:
                try:
                    reads.add(u.ref_key(e.path, context))
                except ValueError:
                    pass
            for name in ("left", "right", "operand"):
                child = getattr(e, name, None)
                if child is not None:
                    walk(child)
            for child in getattr(e, "args", None) or ():
                walk(child)  # arguments of a declared function call
        for stmt in body:
            if hasattr(stmt, "expr") and getattr(stmt, "target", None) is not None:
                walk(stmt.expr)
        if sends and reads & plant:
            if len(sends) != 1 or sends[0].item_name not in items:
                raise ValueError(f"{context}: the sensor must send one declared reading item")
            found.append((index, context, body, sends[0].item_name, items[sends[0].item_name], sends[0].port))
    if len(found) != 1:
        raise ValueError(f"{u.path.name}: expected one sensor step that reads the plant state")
    return found[0]


def controller_step(u):
    """(index, context, statements) of the controller: the part that owns the
    #Neural action."""
    context = u.parser.controller_part
    for index, (c, body) in enumerate(_steps(u)):
        if c == context:
            return index, c, body
    raise ValueError(f"{u.path.name}: the controller has no step")


def actuator_machine(u):
    """(context, machine) of the actuator: the part whose state machine
    writes the attribute the plant's held input comes from."""
    from sysml_parser import AssignStmt
    executed = u.executed_input_key
    found = []
    for context, machine in u.parser.instance_state_machines.items():
        for t in machine.transitions:
            if any(isinstance(s, AssignStmt) and u.origin(f"{context}::" + "::".join(s.target)) == executed
                   for s in t.do_action or []):
                found.append((context, machine))
                break
    if len(found) != 1:
        raise ValueError(f"{u.path.name}: expected one actuator state machine writing {executed}")
    return found[0]


def _connected(u, sender, port, receiver, receiver_port):
    a = f"{sender.rsplit('::', 1)[1]}.{port}" if sender != u.system else port
    b = f"{receiver.rsplit('::', 1)[1]}.{receiver_port}" if receiver != u.system else receiver_port
    return (a, b) in u.parser.connects or (b, a) in u.parser.connects


def measurement_delay(u):
    """Holds between the state a reading measures and the state from which the
    command decided on that reading is held, under the simulator's execution
    semantics (SimulationEngine.step): each tick first fires the state
    machines, then propagates flows (so a value received through a flow is
    the sender's value at the start of the tick), then runs the part steps in
    order; a sent item is delivered at once, and an item reaching a state
    machine fires it at once."""
    from sysml_parser import AcceptStmt, SendStmt, AssignStmt, RefExpr
    plant = next(i for i, (c, _) in enumerate(_steps(u)) if c == u.plant_context)
    s_index, s_context, s_body, item, kind, s_port = sensor_step(u)
    c_index, c_context, c_body = controller_step(u)
    accepts = [s for s in c_body if isinstance(s, AcceptStmt) and s.type_name == kind]
    if len(accepts) != 1 or not _connected(u, s_context, s_port, c_context, accepts[0].port.split('.')[0]):
        raise ValueError(f"{u.path.name}: the controller must accept the sensor's reading directly")
    a_context, machine = actuator_machine(u)
    ports = {t.trigger_port for t in machine.transitions}
    sends = [s for s in c_body if isinstance(s, SendStmt)]
    if len(ports) != 1 or len(sends) != 1 or not _connected(u, c_context, sends[0].port, a_context, ports.pop()):
        raise ValueError(f"{u.path.name}: the controller must send its command to the actuator directly")
    # How the sensor reads the plant state: all through flows, or all directly.
    plant_keys, flows = set(u.state_keys), set()

    def walk(e):
        if isinstance(e, RefExpr) and e.path[0] != item:
            try:
                key = u.ref_key(e.path, s_context)
            except ValueError:
                return
            if key in plant_keys:
                flows.add(u.received_through_flow(e.path, s_context))
        for name in ("left", "right", "operand"):
            child = getattr(e, name, None)
            if child is not None:
                walk(child)
        for child in getattr(e, "args", None) or ():
            walk(child)  # arguments of a declared function call
    for stmt in s_body:
        if isinstance(stmt, AssignStmt):
            walk(stmt.expr)
    if len(flows) != 1:
        raise ValueError(f"{u.path.name}: the sensor must read the plant state one way")
    # Tick k starts at state x_k. The reading measures x_k when it is received
    # through a flow, or when the sensor step precedes the plant step; else
    # x_(k+1). The controller decides in tick k if its step follows the
    # sensor's, else in tick k+1. The command fires the actuator at once and is
    # held from the next plant step that reads it: in the deciding tick if the
    # plant step follows the controller's and reads the actuator directly, else
    # in the following tick (a flow delivers the actuator's value at the start
    # of the tick, before any part step).
    measured = 0 if flows.pop() or s_index < plant else 1
    decided = 0 if c_index > s_index else 1
    name = lambda context: context.rsplit('::', 1)[-1]
    drive_flow = any(f.from_port.split('.')[0] == name(a_context) and f.to_port.split('.')[0] == name(u.plant_context)
                     for f in u.parser.flows)
    held = decided + (0 if plant > c_index and not drive_flow else 1)
    return held - measured


def policy_call(u, body, context):
    """(call name, output name) of the controller's #Neural action call."""
    from sysml_parser import SubactionCallStmt
    calls = [s for s in body if isinstance(s, SubactionCallStmt)
             and (d := u.parser.part_defs[u.parser.part_instances[context].part_type]) is not None
             and any(a.name == s.type_name and 'Neural' in a.metadata for a in d.action_defs)]
    if len(calls) != 1:
        raise ValueError(f"{context}: expected one #Neural action call")
    d = u.parser.part_defs[u.parser.part_instances[context].part_type]
    action = next(a for a in d.action_defs if a.name == calls[0].type_name)
    if len(action.out_params) != 1:
        raise ValueError(f"{context}: the #Neural action must have one output")
    return calls[0], action, action.out_params


def command_request(u, proposed, scalar):
    """The command item the controller sends for a policy output `proposed`,
    as {field: value}: the controller's own assignments between its #Neural
    call and the send, evaluated in the given arithmetic."""
    from sysml_parser import AssignStmt, SendStmt, ItemDeclStmt
    _, context, body = controller_step(u)
    call, action, _ = policy_call(u, body, context)
    send = next(s for s in body if isinstance(s, SendStmt))
    item = send.item_name
    position = {id(s): i for i, s in enumerate(body)}
    start, stop = position[id(call)], position[id(send)]
    fields = list(u.parser.item_def_attrs[next(s.type_name for s in body
                                               if isinstance(s, ItemDeclStmt) and s.name == item)])
    request = {}

    def lookup(key, path):
        if key is None:
            if path[0] == call.name:
                return proposed
            if path[0] == item and len(path) == 2:
                return request.get(path[1])
        return None
    for stmt in body[start+1:stop]:
        if isinstance(stmt, AssignStmt) and stmt.target[0] == item:
            if len(stmt.target) != 2:
                raise ValueError(f"{context}: unsupported command assignment")
            request[stmt.target[1]] = u.evaluate(stmt.expr, context, scalar, lookup)
    if set(request) != set(fields):
        raise ValueError(f"{context}: the command must assign every field of its item")
    return Record({f: request[f] for f in fields})


# -- the record ------------------------------------------------------------------
def compile_source(path, scalar=Polynomial, variable=Polynomial.variable):
    """Symbolic plant, sensor and estimator-design equations in the requested
    exact arithmetic."""
    from sysml_parser import AssignStmt
    from .kf_config import design, SETTINGS
    u = load(path)
    name = model_name(path)
    period = u.value('plant::stepDurationSeconds', exact_value=True)
    if period <= 0:
        raise ValueError('the plant hold period must be positive')
    system_period = f"{u.system}::stepDurationSeconds"
    if system_period not in u.engine.state or exact_initial(u, system_period) != period:
        raise ValueError('the system period and the plant hold period differ')
    check_scenario_constraints(u)
    states = [k.rsplit('::', 1)[1] for k in u.state_keys]
    state_symbols = ['x:'+f for f in states]
    executed = u.executed_input_key
    input_symbols = ['u:'+executed]
    known = {k: variable(s) for k, s in zip(u.state_keys, state_symbols)}
    known[executed] = variable(input_symbols[0])

    # The plant's rates, with the values its step assigns before the holds.
    local = {}
    rates = {}
    for sa in u.parser.step_actions:
        if sa.context != u.plant_context:
            continue
        if sa.condition is not None:
            raise ValueError('conditional assignment in the plant step')

        def plant_lookup(key, p):
            if key is None:
                k = u._canonical(u.engine.state, f"{u.plant_context}::" + "::".join(p))
                return local.get(k)
            return known.get(key)
        value = u.evaluate(sa.expression, u.plant_context, scalar, plant_lookup)
        target = u._canonical(u.engine.state, sa.target_key)
        if "ContinuousHold" in sa.metadata:
            rates[target] = value
        elif rates:
            raise ValueError('unsupported plant step: an assignment follows its holds')
        else:
            if target in known:
                raise ValueError('unsupported plant step: discrete overwrite of a state')
            local[target] = value
    if list(rates) != list(u.state_keys):
        raise ValueError('unsupported plant step: the holds must cover every plant state, in order')

    # The sensor step: its reported readings and the memory they read.
    _, sensor, body, item, kind, _ = sensor_step(u)
    assigned = {u.origin(f"{sensor}::" + "::".join(s.target)) for s in body
                if isinstance(s, AssignStmt) and s.target[0] != item}
    observed, reading, memory_keys = {}, {}, []

    def sensor_lookup(key, p):
        if key is None:
            return reading.get(p[1]) if p[0] == item and len(p) == 2 else None
        if key in observed:
            return observed[key]
        if key in known:
            return known[key]
        if key in assigned:
            if key not in memory_keys:
                memory_keys.append(key)
            return variable('m:'+key)
        return None
    quantized = {}

    def sensor_call(name, args):
        # The one function a sensor may call: quantize(x, step), a reading of x
        # to the nearest multiple of the constant step. Exact symbolic forms
        # read it as x; floating enclosures add the quantization error step/2
        # (plus the rounding of step*floor(x/step + 1/2)) to the reading error.
        if name != 'quantize' or len(args) != 2:
            raise ValueError(f'unsupported sensor function {name}(...)')
        x, step = args
        if hasattr(x, 'error'):
            from .linear_bounds import UNIT, TINY
            if step.lo != step.hi or step.lo <= 0:
                raise ValueError('quantization step must be a positive constant')
            q = step.hi
            return type(x)(lo=x.lo, hi=x.hi, error=x.error+q/2+3*UNIT*(x.magnitude+x.error+q)+TINY)
        if hasattr(step, 'terms') and any(k != () for k in step.terms):
            raise ValueError('quantization step must be a constant')
        if hasattr(x, 'terms'):
            monomials = [k for k, v in x.terms.items() if v]
            if len(monomials) != 1 or len(monomials[0]) != 1 or x.terms[monomials[0]] != 1:
                raise ValueError('quantize() must read one plant state directly')
            quantized[monomials[0][0]] = step.constant() if hasattr(step, 'constant') else step
        elif hasattr(x, 'coefficients'):
            # The independent linear-contribution arithmetic (linear_check).
            symbols = [k for k, v in x.coefficients.items() if v]
            if len(symbols) != 1 or x.coefficients[symbols[0]] != 1 or x.value or any(v for v in step.coefficients.values()):
                raise ValueError('quantize() must read one plant state directly')
            quantized[symbols[0]] = step.value
        return x
    for stmt in body:
        if hasattr(stmt, 'else_body'):
            raise ValueError('conditional assignments in the sensor step are not supported')
        if isinstance(stmt, AssignStmt):
            value = u.evaluate(stmt.expr, sensor, scalar, sensor_lookup, sensor_call)
            if stmt.target[0] == item:
                if len(stmt.target) != 2:
                    raise ValueError('unsupported reading assignment')
                reading[stmt.target[1]] = value
            else:
                observed[u.origin(f"{sensor}::" + "::".join(stmt.target))] = value
    fields = list(u.parser.item_def_attrs[kind])
    if set(reading) != set(fields):
        raise ValueError('the sensor must assign every reading field')
    full_reading = Record({f: reading[f] for f in fields})
    memory_symbols = ['m:'+k for k in memory_keys]
    memory_next = [observed[k] for k in memory_keys]
    validate_effects(u, memory_keys)

    # The estimator design (Python configuration, not SysML).
    plan = design(name, u, period)
    selection = [(m, {f: Q(1)} if isinstance(f, str) else {k: Q(c) for k, c in f.items()})
                 for m, f in plan['measurements']]
    measurements = [m for m, _ in selection]
    for _, terms in selection:
        for field in terms:
            if field not in full_reading:
                raise ValueError(f'the KF design selects an unreported reading {field}')

    def combine(terms, values):
        total = None
        for field, c in terms.items():
            if not c:
                continue
            term = values[field] if c == 1 else scalar(c)*values[field]
            total = term if total is None else total + term
        return scalar(0) if total is None else total
    readings = [combine(terms, full_reading) for _, terms in selection]
    x = dict(zip(states, (known[k] for k in u.state_keys)))
    if plan['coordinates'] is not None and (len(plan['coordinates']) != len(states) or
                                            any(len(row) != len(states) for row in plan['coordinates'])):
        raise ValueError('KF design coordinates must be one row over the state per state')
    coordinates = [x[f] for f in states] if plan['coordinates'] is None else \
        [combine(dict(zip(states, map(Q, row))), x) for row in plan['coordinates']]

    def linear(terms, prefix):
        total = scalar(0)
        for symbol, coefficient in terms.items():
            total = total + scalar(coefficient)*variable(prefix+symbol)
        return total
    roles = ('KalmanProcessNoise', 'KalmanMeasurementNoise', 'KalmanInitialNoise')
    for role in roles:
        if role not in plan['noise']:
            raise ValueError(f'the KF design is missing {role}')
    if set(plan['noise']) != set(roles):
        raise ValueError('the KF design has unknown noise maps')
    noise_maps = {}
    for role in roles:
        units, maps = plan['noise'][role]
        outputs = measurements if role == 'KalmanMeasurementNoise' else states
        if len(maps) != len(outputs):
            raise ValueError(f'KF design {role} output fields mismatch')
        noise_maps[role] = ([linear(terms, role+':') for terms in maps], [role+':'+v for v in units])

    def initial(keys):
        return [exact_initial(u, k) for k in keys]
    settings = dict(SETTINGS, measurementDelaySteps=Q(measurement_delay(u)))
    return dict(document=u, states=states, state_keys=list(u.state_keys), state_symbols=state_symbols,
                input_symbols=input_symbols, rates=[rates[k] for k in u.state_keys], measurements=measurements,
                readings=readings, full_readings=full_reading, coordinates=coordinates,
                memory_symbols=memory_symbols, memory_keys=memory_keys, memory_next=memory_next,
                initial_state=initial(u.state_keys), memory_initial=initial(memory_keys), period=period,
                settings=settings, noise_maps=noise_maps, initial_input=initial([executed]),
                initial_observation=None, quantization=quantized,
                measurement_selection=[{f: str(c) for f, c in terms.items()} for _, terms in selection],
                equation_origin=dict(context=u.plant_context, sensor=sensor, reading_item=kind,
                                     execution=execution_contract(u)))


def exact_initial(u, key):
    return u.initial(key)


def execution_contract(u):
    """The controller-to-actuator wiring and timing, as data."""
    _, context, body = controller_step(u)
    call, action, _ = policy_call(u, body, context)
    proposal = Polynomial.variable('proposal')
    request = command_request(u, proposal, Polynomial)
    affine = {}
    for field, value in request.items():
        row, offset = Polynomial(value).affine(['proposal'])
        affine[field] = dict(coefficient=str(row[0]), offset=str(offset))
    a_context, _ = actuator_machine(u)
    return dict(actuator=a_context, owner=context, policy=call.name, policy_action=action.name,
                executed_input=u.executed_input_key, request_affine=affine,
                delay_steps=measurement_delay(u))


def rational_rows(expressions, symbols):
    rows=[]; offsets=[]
    for value in expressions:
        row,constant=Polynomial(value).affine(symbols)
        rows.append(list(map(str,row)));offsets.append(str(constant))
    return rows,offsets


def source_contract(u):
    """The model's safety requirements and actuator, named for the record."""
    requirements = [dict(name=r.name, context=r.context) for r in u.prohibitions()]
    if not requirements:
        raise ValueError('source safety requirements are missing')
    a_context, machine = actuator_machine(u)
    static = [dict(name=c.name, context=c.context) for c in u.parser.parsed_constraints
              if 'ScenarioConstraint' in c.metadata]
    return dict(requirements=requirements, static_constraints=static,
                actuator=dict(kind='event-transitions', context=a_context,
                              transitions=[t.name for t in machine.transitions],
                              executed_input=u.executed_input_key))


def extract_linear(path, *, linear):
    if linear is not True:raise ValueError('this construction requires the supplied linear classification')
    s=compile_source(path)
    x,u,m=s['state_symbols'],s['input_symbols'],s['memory_symbols']
    f,offset=rational_rows(s['rates'],x+u)
    observation,obs_offset=rational_rows(s['readings'],x+u+m)
    full_names=list(s['full_readings'])
    full,full_offset=rational_rows(list(s['full_readings'].values()),x+u+m)
    coordinates,coordinates_offset=rational_rows(s['coordinates'],x)
    memory,memory_offset=rational_rows(s['memory_next'],x+u+m)
    noise={}
    for role,(expressions,symbols) in s['noise_maps'].items():
        factor,constant=rational_rows(expressions,symbols)
        if any(map(Q,constant)):raise ValueError('source covariance noise maps must be centered')
        noise[role]=dict(factor=factor,symbols=symbols)
    n=len(x)
    record=dict(schema='clarity.extracted-linear.v1',source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        state_keys=s['state_keys'],state_fields=s['states'],input_symbols=u,measurement_fields=s['measurements'],
        F=[row[:n] for row in f],G=[row[n:] for row in f],offset=offset,period=str(s['period']),
        observation=observation,observation_offset=obs_offset,full_reading_fields=full_names,
        full_observation=full,full_observation_offset=full_offset,memory_keys=s['memory_keys'],memory_update=memory,
        memory_offset=memory_offset,initial_state=list(map(str,s['initial_state'])),initial_memory=list(map(str,s['memory_initial'])),
        initial_input=list(map(str,s['initial_input'])),
        coordinates=coordinates,coordinate_offset=coordinates_offset,
        quantization={k[2:]:str(v) for k,v in s.get('quantization',{}).items()},measurement_selection=s['measurement_selection'],settings={key:str(value) for key,value in s['settings'].items()},noise=noise,
        origins=s['equation_origin'],source_contract=source_contract(s['document']))
    return record


# -- prepared actuator program -------------------------------------------------------
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def _actuator_program(path, digest):
    """The controller's command map and the actuator's guarded transitions as
    prepared expression nodes over 'proposal' and the 'request:<field>'s.
    Built once per source; live commands only evaluate the nodes."""
    from sysml_parser import AssignStmt
    from .linear_contract import Expression
    u = load(path)
    request = command_request(u, Expression.variable('proposal'), Expression)
    context, machine = actuator_machine(u)
    executed = u.executed_input_key
    transitions = []
    for t in machine.transitions:
        def lookup(key, p, local):
            if key is None:
                return Expression.variable('request:'+p[1]) if p[0] == t.trigger_var and len(p) == 2 else None
            return local.get(key)
        if t.guard is None:
            raise ValueError(f'{context}: actuator transition {t.name} must be guarded')
        guard = u.evaluate(t.guard, context, Expression, lambda k, p: lookup(k, p, {}))
        local = {}
        for stmt in t.do_action or []:
            if isinstance(stmt, AssignStmt):
                local[u.origin(f"{context}::" + "::".join(stmt.target))] = \
                    u.evaluate(stmt.expr, context, Expression, lambda k, p: lookup(k, p, local))
        if executed not in local:
            raise ValueError(f'{context}: transition {t.name} does not set {executed}')
        transitions.append((t.name, Expression(guard).node, Expression(local[executed]).node))
    return dict(request=tuple((f, Expression(v).node) for f, v in request.items()),
                transitions=tuple(transitions), executed=executed, context=context)


_BOUND = {}


def actuator_program(path):
    """The source's prepared actuator program, bound once per source path: the source is hashed when it is
    first bound and the program is reused while the run lasts (a source changed during a run is not supported)."""
    key = str(path)
    hit = _BOUND.get(key)
    if hit is None:
        resolved = Path(path).resolve()
        hit = _BOUND[key] = _actuator_program(str(resolved), _sha(resolved))
    return hit


def execute_bound_actuator(path, proposed, *, scalar=Q):
    """The executed input for a policy output, in the given arithmetic: the
    controller's command, then the actuator's one enabled guarded transition,
    in source operation order."""
    from .linear_contract import evaluate
    program = actuator_program(path)
    values = {'proposal': proposed if isinstance(proposed, scalar) else scalar(proposed)}
    request = {'request:'+f: evaluate(node, values, scalar) for f, node in program['request']}
    selected = [effect for _, guard, effect in program['transitions'] if evaluate(guard, request, scalar) is True]
    if len(selected) != 1:
        raise ValueError(f"{program['context']}: exactly one actuator transition must be enabled")
    return (evaluate(selected[0], request, scalar),)


def execute_actuator(path, proposed):
    return execute_bound_actuator(path, Q(proposed), scalar=Q)


# -- requirements, command domain and scenario inputs -----------------------------
def scenario_inputs(u):
    """The #ScenarioInput attributes, by key."""
    return sorted(u.origin(p.qualified_name) for p in u.parser.parameters if 'ScenarioInput' in p.metadata)


def conjuncts(expr):
    """The inequalities of a conjunction, as (left, op, right)."""
    from sysml_parser import BinaryExpr
    if isinstance(expr, BinaryExpr) and expr.op == 'and':
        return conjuncts(expr.left) + conjuncts(expr.right)
    if isinstance(expr, BinaryExpr) and expr.op in ('<=', '>=', '<', '>'):
        return [(expr.left, expr.op, expr.right)]
    raise ValueError('a conjunction of inequalities is required')


def requirement_rows(u, spec, symbols=None):
    """Each #Prohibition conjunct as an affine row over the plant state and
    executed input: (name, coefficients, offset, op) meaning
    coefficients·(x, u) + offset op 0, with op '<=' or '<'."""
    n, m = len(spec['state_keys']), len(spec['input_symbols'])
    symbols = symbols or ['state:'+str(i) for i in range(n)] + ['input:'+str(i) for i in range(m)]
    known = {k: Polynomial.variable(symbols[i]) for i, k in enumerate(spec['state_keys'])}
    known.update({s[2:]: Polynomial.variable(symbols[n+i]) for i, s in enumerate(spec['input_symbols'])})
    rows = []
    for r in u.prohibitions():
        for left, op, right in conjuncts(r.expression):
            a = u.evaluate(left, r.context, Polynomial, lambda k, p: known.get(k) if k else None)
            b = u.evaluate(right, r.context, Polynomial, lambda k, p: known.get(k) if k else None)
            value = Polynomial(a) - Polynomial(b) if op in ('<=', '<') else Polynomial(b) - Polynomial(a)
            coefficients, offset = value.affine(symbols)
            rows.append((r.name, coefficients, offset, '<=' if op in ('<=', '>=') else '<'))
    if not rows:
        raise ValueError('source safety requirements are missing')
    return rows


def requirement_keys(u):
    """The origin keys every #Prohibition reads."""
    from sysml_parser import RefExpr
    keys = set()
    for r in u.prohibitions():
        def walk(e):
            if isinstance(e, RefExpr):
                keys.add(u.ref_key(e.path, r.context))
            for name in ('left', 'right', 'operand', 'condition', 'true_expr', 'false_expr'):
                child = getattr(e, name, None)
                if child is not None:
                    walk(child)
            for child in getattr(e, 'args', ()):
                walk(child)
        walk(r.expression)
    return keys


def command_domain_bounds(u):
    """The controller command domain the controller's #NeuralRequirement
    declares: its conjuncts that constrain the policy output alone. (Conjuncts
    over the plant, such as the hold guarantee, are the shield's obligation,
    not the domain.) Returns (low, low_open, high, high_open)."""
    from sysml_parser import ExpressionParser, RefExpr
    _, owner, body = controller_step(u)
    call, action, outputs = policy_call(u, body, owner)
    output = outputs[0].name
    part = u.parser.part_defs[u.parser.part_instances[owner].part_type]
    low = high = None
    low_open = high_open = False
    for name, subject, kind, text, metadata in part.requirements:
        if 'NeuralRequirement' not in metadata or kind != action.name:
            continue
        expr = ExpressionParser(text).parse()
        for left, op, right in conjuncts(expr):
            reads = []

            def walk(e):
                if isinstance(e, RefExpr):
                    reads.append(e.path)
                for c in ('left', 'right', 'operand'):
                    if getattr(e, c, None) is not None:
                        walk(getattr(e, c))
                for c in getattr(e, 'args', ()):
                    walk(c)
            calls = []

            def has_call(e):
                if getattr(e, 'args', None) is not None and getattr(e, 'name', None):
                    calls.append(e.name)
                for c in ('left', 'right', 'operand'):
                    if getattr(e, c, None) is not None:
                        has_call(getattr(e, c))
            walk(left); walk(right); has_call(left); has_call(right)
            subject_reads = [p for p in reads if p[0] == subject]
            if calls or not subject_reads:
                continue
            if any(p != [subject, output] for p in subject_reads):
                raise ValueError('unsupported controller command-domain reference')
            lookup = lambda k, p: Polynomial.variable('proposal') if k is None and p == [subject, output] else None
            row, offset = (Polynomial(u.evaluate(left, owner, Polynomial, lookup)) -
                           Polynomial(u.evaluate(right, owner, Polynomial, lookup))).affine(['proposal'])
            coefficient = row[0]
            if not coefficient:
                raise ValueError('constant source command-domain inequality')
            value = -offset/coefficient
            upper = (op in ('<=', '<')) == (coefficient > 0)
            strict = op in ('<', '>')
            if upper:
                if high is None or value < high:
                    high, high_open = value, strict
                elif value == high:
                    high_open |= strict
            else:
                if low is None or value > low:
                    low, low_open = value, strict
                elif value == low:
                    low_open |= strict
    if low is None or high is None or low > high:
        raise ValueError('finite source-declared controller command domain required')
    return low, low_open, high, high_open


def validate_effects(u, memory_keys):
    """Only the plant's holds write the plant state, and only the sensor's
    step writes its memory."""
    from sysml_parser import AssignStmt, IfStmt
    _, sensor, _, _, _, _ = sensor_step(u)
    protected = set(u.state_keys) | set(memory_keys)

    def walk(statements, context, where):
        for stmt in statements:
            if isinstance(stmt, IfStmt):
                walk(stmt.body, context, where); walk(stmt.else_body, context, where)
            elif isinstance(stmt, AssignStmt):
                key = u.origin(f"{context}::" + "::".join(stmt.target))
                if any(key == k or key.startswith(k+'::') or k.startswith(key+'::') for k in protected):
                    allowed = (where == 'step' and context == sensor and key in memory_keys) or \
                              (where == 'step' and context == u.plant_context and key in u.state_keys
                               and 'ContinuousHold' in stmt.metadata)
                    if not allowed:
                        raise ValueError(f'{context}: unsupported write of physical state or sensor memory {key}')
    for context, body in u.parser.step_action_bodies:
        walk(body, context, 'step')
    for context, machine in u.parser.instance_state_machines.items():
        for t in machine.transitions:
            walk(t.do_action or [], context, 'transition')


def sensor_operations(u):
    """Arithmetic operations in the sensor step, for rounding bounds."""
    from sysml_parser import AssignStmt, BinaryExpr, UnaryExpr
    _, _, body, _, _, _ = sensor_step(u)
    count = 0

    def walk(e):
        nonlocal count
        if isinstance(e, BinaryExpr) and e.op in ('+', '-', '*', '/'):
            count += 1
        if isinstance(e, UnaryExpr) and e.op == '-':
            count += 1
        for c in ('left', 'right', 'operand'):
            if getattr(e, c, None) is not None:
                walk(getattr(e, c))
    for stmt in body:
        if isinstance(stmt, AssignStmt):
            walk(stmt.expr)
    return count


def check_scenario_constraints(u):
    """Every #ScenarioConstraint holds for the source's own values, in exact
    arithmetic (for example, each part's period equals the system's)."""
    for c in u.parser.parsed_constraints:
        if 'ScenarioConstraint' in c.metadata:
            # Values the run may later change are taken at their source values.
            if u.evaluate(c.expression, c.context, Q, lambda k, p: exact_initial(u, k) if k is not None and u.is_mutable(k) else None) is not True:
                raise ValueError(f'static source scenario constraint {c.name} is false')
