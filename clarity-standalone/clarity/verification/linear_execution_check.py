"""Independently check the extracted execution against the SysML simulator.

The record's timing, sensor and memory maps and the prepared actuator are
extracted from the model's statements (linear_spec). This check does not use
that extraction: it runs the model's own SysML simulator (SimulationEngine)
for a few closed-loop ticks with fixed policy outputs that reach every
actuator transition, and requires
  - each reading the controller receives to equal the record's full sensor
    map applied to the state it measured and the sensor memory before the
    tick (binary64, to rounding);
  - each memory update to equal the record's memory map;
  - each executed input to equal the prepared actuator's output for that
    policy output; and
  - the number of holds between the measured state and the state from which
    the resulting command is held to equal the record's measurement delay.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import math


def _close(a, b):
    return all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12) for x, y in zip(a, b)) and len(a) == len(b)


def _apply(rows, offsets, values):
    return [sum(float(Q(c))*v for c, v in zip(row, values)) + float(Q(o)) for row, o in zip(rows, offsets)]


def check_execution(path, record):
    # With declared quantization, a small test state may not move a reading by
    # more than its tolerance in one hold, so the measured tick is ambiguous:
    # retry with larger test states (0.5, 5, 50) until it is unambiguous.
    if not record.get('quantization'):
        return _check_execution(path, record, 1e-3)
    failure = None
    for scale in (0.5, 5.0, 50.0):
        try:
            return _check_execution(path, record, scale)
        except _Ambiguous as exc:
            failure = exc
    raise ValueError('independent source observation timing or sensor map differs from the record: mismatch') from failure


class _Ambiguous(ValueError):
    pass


def _check_execution(path, record, scale):
    from sysml_parser import SysMLParser, AcceptStmt
    from simulator import SimulationEngine
    from .linear_spec import execute_bound_actuator
    from .linear_binding import extract_command_domain
    parser = SysMLParser(str(path)); parser.parse()
    # The hold the record uses must be the source's: the system's period and
    # every part's declared step period, read here from the parsed literals.
    periods = {p.qualified_name: Q(p.text) for p in parser.parameters
               if p.name == 'stepDurationSeconds' and p.text is not None}
    if not periods or any(v != Q(record['period']) for v in periods.values()):
        raise ValueError('independent source hold duration differs from the record: mismatch')
    engine = SimulationEngine(parser); engine.initialize()
    state = engine.state
    keys = record['state_keys']; memory_keys = record['memory_keys']
    executed_key = record['input_symbols'][0][2:]
    dt = float(Q(record['period']))
    controller = parser.controller_part
    accepts = [s for c, body in parser.step_action_bodies if c == controller for s in body if isinstance(s, AcceptStmt)]
    if len(accepts) != 1:
        raise ValueError('independent check: one accepted controller reading required')
    reading_prefix = f"{controller}::{accepts[0].var_name}::"
    part = parser.part_defs[parser.part_instances[controller].part_type]
    neural = [a for a in part.action_defs if 'Neural' in a.metadata]
    if len(neural) != 1 or len(neural[0].out_params) != 1:
        raise ValueError('independent check: one #Neural action with one output required')
    output = neural[0].out_params[0].name
    domain = extract_command_domain(path)
    top = float(Q(domain['binary64_upper'])); bottom = float(Q(domain['binary64_lower']))
    proposals = [top/4, top*2, bottom*2, bottom/2, top/8]
    # Test states: large enough that every hold moves a quantized reading by
    # several steps, so the measured tick stays unambiguous.
    for i, key in enumerate(keys):
        state[key] = (i+1)*scale
    calls = []
    engine.model = lambda inputs: (calls.append(dict(inputs)), {output: proposals[len(calls)-1]})[1]
    # The actuator's accepted command item, as the simulator exposes it.
    execution = record['origins']['execution']
    machine = parser.instance_state_machines[execution['actuator']]
    trigger = next(iter({t.trigger_var for t in machine.transitions}))
    command_prefix = f"{execution['actuator']}::{trigger}::"
    # The record's plant map over one hold: x' = x + Psi (F x + G u + offset).
    from clarity.continuous_hold import float_held_input_matrices
    _, psi = float_held_input_matrices(tuple(tuple(map(float, map(Q, row))) for row in record['F']), Q(record['period']))
    def hold(x, u):
        rate = _apply([row+g for row, g in zip(record['F'], record['G'])], record['offset'], x+[u])
        return [a+sum(float(p)*r for p, r in zip(prow, rate)) for a, prow in zip(x, psi)]
    states, executed, readings, memories, commands = [], [], [], [], []
    for _ in proposals:
        states.append([float(state[k]) for k in keys])
        memories.append([float(state[k]) for k in memory_keys])
        inputs_before = float(state[executed_key])
        engine.step(dt)
        executed.append((inputs_before, float(state[executed_key])))
        readings.append([float(state[reading_prefix+f]) for f in record['full_reading_fields']])
        commands.append({f: float(state[command_prefix+f]) for f in execution['request_affine']})
    states.append([float(state[k]) for k in keys])
    delays = set()
    # A declared encoder quantization (record['quantization'], step per plant
    # state) lets each reading differ from the map by its coefficients on the
    # quantized states times step/2.
    steps = record.get('quantization', {})
    fields = [k.rsplit('::', 1)[1] for k in keys]
    tolerance = [sum(abs(float(Q(row[j])))*float(Q(steps[f]))/2 for j, f in enumerate(fields) if f in steps)
                 for row in record['full_observation']]
    def within(reading, expected):
        return len(reading) == len(expected) and all(
            abs(x-y) <= t*(1+1e-9)+1e-12+1e-12*abs(y) for x, y, t in zip(reading, expected, tolerance))
    for k, (reading, memory) in enumerate(zip(readings, memories)):
        held_before = executed[k][0]
        measured = [j for j in (k, k+1) if within(reading, _apply(record['full_observation'], record['full_observation_offset'],
                                                                  states[j] + [held_before] + memory))]
        if len(measured) > 1 and record.get('quantization'):
            raise _Ambiguous('measured tick ambiguous at this test-state scale')
        if len(measured) != 1:
            raise ValueError('independent source observation timing or sensor map differs from the record: mismatch')
        for field, affine in execution['request_affine'].items():
            if not _close([commands[k][field]], [float(Q(affine['coefficient']))*proposals[k] + float(Q(affine['offset']))]):
                raise ValueError('independent source command map differs from the record: mismatch')
        expected = float(execute_bound_actuator(path, proposals[k], scalar=float)[0])
        if executed[k][1] != expected:
            raise ValueError('independent check: the simulator executed a different input than the prepared actuator: mismatch')
        # Which input this tick's hold used: the one in effect before the tick,
        # or the command decided in it (if the actuator fired before the plant).
        used = [u for u in (held_before, executed[k][1]) if _close(states[k+1], hold(states[k], u))]
        if not used:
            raise ValueError('independent source plant hold or state effects differ from the record: mismatch')
        held_from = k if used[0] == executed[k][1] and held_before != executed[k][1] else k+1
        delays.add(held_from - measured[0])
        if memory_keys and k+1 < len(memories):
            following = _apply(record['memory_update'], record['memory_offset'],
                               states[measured[0]] + [held_before] + memory)
            memory_tolerance = [sum(abs(float(Q(row[j])))*float(Q(steps[f]))/2 for j, f in enumerate(fields) if f in steps)
                                for row in record['memory_update']]
            if not (len(following) == len(memories[k+1]) and all(
                    abs(x-y) <= t*(1+1e-9)+1e-12+1e-12*abs(y) for x, y, t in zip(memories[k+1], following, memory_tolerance))):
                raise ValueError('independent check: sensor memory update differs from the record: mismatch')
    if delays != {int(Q(record['settings']['measurementDelaySteps']))}:
        raise ValueError(f'independent source observation timing: simulated delay {sorted(delays)} differs from the record: mismatch')
    return dict(verified=True, ticks=len(proposals), delay=delays.pop(),
                method='closed-loop SysML simulator replay, independent of the statement extraction')
