"""A model's uniform SysML file: the one source that drives its simulation.

Model code reads from here the values set on `part system`, the plant's
#ContinuousHold step (advanced by the SysML simulator) and the #Prohibition
requirements. Nothing here restates a model's equations or numbers; values
are read by their SysML names. Training-only settings (rewards, observation
scaling, PPO settings) are not part of the SysML models and stay in the
training code of each model.
"""
from __future__ import annotations

from fractions import Fraction
import math
import hashlib
from pathlib import Path
import sys

from clarity.paths import ROOT

sys.path[:0] = [str(ROOT / "sysml-models")]
UNIFORM = ROOT / "sysml-models" / "uniform"
_MODELS: dict[tuple, "UniformModel"] = {}


def model_path(name: str) -> Path:
    return UNIFORM / name / "model.sysml"


def load(path) -> "UniformModel":
    """A uniform model by file path (or model name), loaded once per process
    and file content."""
    path = model_path(path) if isinstance(path, str) and "/" not in path else Path(path)
    key = (str(Path(path).resolve()), hashlib.sha256(Path(path).read_bytes()).hexdigest())
    if key not in _MODELS:
        _MODELS[key] = UniformModel(path)
    return _MODELS[key]


def readings(model):
    """The sensor readings: the fields of the reading item the controller (the part with the
    #Neural action) accepts from its sensor port."""
    from sysml_parser import AcceptStmt
    parser = load(model).parser   # a model name or a SysML file path
    controllers = [d for d in parser.part_defs.values() if any('Neural' in a.metadata for a in d.action_defs)]
    types = set()

    def walk(stmts):
        for st in stmts:
            if isinstance(st, AcceptStmt) and st.type_name in parser.item_def_attrs and 'sensor' in st.port.lower():
                types.add(st.type_name)
            for child in ('body', 'else_body'):
                walk(getattr(st, child, None) or [])
    for d in controllers:
        for action in d.actions:
            walk(action.body)
    if len(types) != 1:
        raise ValueError(f'{model}: expected one sensor reading item accepted by the controller, found {sorted(types)}')
    return list(parser.item_def_attrs[types.pop()])


def exact(value, text=None):
    """A SysML value as an exact rational: the decimal literal it was written
    as (`text`). A real without its source literal has no exact reading."""
    if type(value) is bool:
        return value
    if type(value) is int:
        return Fraction(value)
    if text is None:
        raise ValueError(f"{value!r} is not a SysML source literal")
    q = Fraction(text)
    if float(q) != float(value):
        raise ValueError(f"source literal {text} does not match its value {value!r}")
    return q


# Exact symbolic forms. A form is a Laurent polynomial {monomial: coefficient}
# with exact rational coefficients; a monomial is a tuple of (atom, power)
# with nonzero integer powers, in a fixed order. An atom is ("var", key) for a
# variable state key, ("call", name, argument form) for a function call, or
# ("const", "pi") for the irrational constant pi.
def _canon(monomial):
    return tuple(sorted(monomial, key=repr))


def _freeze(form):
    return tuple(sorted(form.items(), key=repr))


def _add(p, q, sign=1):
    out = dict(p)
    for m, c in q.items():
        out[m] = out.get(m, 0) + sign*c
        if out[m] == 0:
            del out[m]
    return out


def _mul(p, q):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            powers = dict(m1)
            for atom, k in m2:
                powers[atom] = powers.get(atom, 0) + k
            m = _canon((a, k) for a, k in powers.items() if k)
            out[m] = out.get(m, 0) + c1*c2
            if out[m] == 0:
                del out[m]
    return out


def var_monomial(key):
    return ((("var", key), 1),)


def degree(monomial):
    return sum(k for _, k in monomial)


def _children(expr):
    for name in ("left", "right", "operand", "condition", "true_expr", "false_expr"):
        child = getattr(expr, name, None)
        if child is not None:
            yield child
    yield from getattr(expr, "args", ())


class UniformModel:
    """Values, plant step and requirements of one uniform SysML model."""

    def __init__(self, path: Path):
        from calculations import Record
        from simulator import SimulationEngine, ExpressionEvaluator, canonical_key
        from sysml_parser import SysMLParser, RefExpr
        self._Record, self._Evaluator, self._canonical = Record, ExpressionEvaluator, canonical_key
        self.path = Path(path).resolve()
        self.source_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.parser = SysMLParser(str(self.path))
        self.parser.parse()
        self.engine = SimulationEngine(self.parser)
        self.engine.initialize()
        self.system = self.parser.system_part
        self.values = {p.qualified_name: p.value for p in self.parser.parameters}
        self.texts = {p.qualified_name: p.text for p in self.parser.parameters}
        # The plant: the one part whose step has #ContinuousHold assignments.
        holds = [sa for sa in self.parser.step_actions if "ContinuousHold" in sa.metadata]
        contexts = {sa.context for sa in holds}
        if len(contexts) != 1:
            raise ValueError(f"{path}: expected one plant part with #ContinuousHold steps")
        self.plant_context = contexts.pop()
        state = self.engine.state
        self.state_keys = [canonical_key(state, sa.target_key) for sa in holds]
        self.dt = float(self.values[f"{self.plant_context}::stepDurationSeconds"])
        # The held input: the plant port its hold rates read.
        part = self.parser.part_defs[self.parser.part_instances[self.plant_context].part_type]
        ports = set(self.parser.part_def_ports.get(part.name, {}))
        refs = set()

        def walk(e):
            if isinstance(e, RefExpr) and e.path[0] in ports:
                refs.add(self.plant_context + "::" + "::".join(e.path))
            for child in _children(e):
                walk(child)
        for sa in self.parser.step_actions:
            if sa.context == self.plant_context:
                walk(sa.expression)
        if len(refs) != 1:
            raise ValueError(f"{path}: expected the plant to read one held input, found {sorted(refs)}")
        self.input_key = canonical_key(state, refs.pop())

    # -- values -------------------------------------------------------------
    def value(self, relative: str, *, exact_value: bool = False):
        """The value set for system::<relative>, e.g. value('plant::volumeCubicMeters')."""
        v = self.values[f"{self.system}::{relative}"]
        if v is None:
            raise ValueError(f"{self.path.name}: no value for {relative}")
        return exact(v, self.texts.get(f"{self.system}::{relative}")) if exact_value else \
            (v if type(v) is bool else float(v))

    def part(self, name: str, *, exact_value: bool = False):
        """Every attribute value set directly on system::<name>, as a Record."""
        prefix = f"{self.system}::{name}::"
        record = self._Record()
        for key, v in self.values.items():
            if key.startswith(prefix) and "::" not in key[len(prefix):] and v is not None:
                record[key[len(prefix):]] = exact(v, self.texts.get(key)) if exact_value else \
                    (v if type(v) is bool else float(v))
        if not record:
            raise ValueError(f"{self.path.name}: no attribute values on {name}")
        return record

    # -- plant ----------------------------------------------------------------
    def step(self, state, held_input) -> tuple:
        """The plant's state after one hold with the input held: its own
        #ContinuousHold step, advanced by the SysML simulator."""
        engine = self.engine
        for key, v in zip(self.state_keys, state):
            engine.state[key] = float(v)
        engine.state[self.input_key] = float(held_input)
        engine.execute_part_step(self.plant_context, self.dt)
        return tuple(float(engine.state[key]) for key in self.state_keys)

    def sensor_reading(self, state, part: str = "sensor") -> dict:
        """The reading item a sensor part sends at the plant state: the part's own SysML step,
        run by the SysML simulator (fields by name, as the item declares them)."""
        engine = self.engine
        values = dict(zip(self.state_keys, map(float, state)))
        for key in list(engine.state):   # the state and every copy of it a flow delivers (a port's value)
            if key in values:
                engine.state[key] = values[key]
            elif isinstance(engine.state[key], (int, float)) and not isinstance(engine.state[key], bool):
                try:
                    origin = self.origin(key)
                except (ValueError, KeyError):
                    continue
                if origin in values:
                    engine.state[key] = values[origin]
        sent = []
        original = engine._send_item
        def capture(type_name, attrs, *args, **kwargs):
            sent.append(dict(attrs))
            return original(type_name, attrs, *args, **kwargs)
        engine._send_item = capture
        try:
            engine.execute_part_step(f"{self.system}::{part}", self.dt)
        finally:
            del engine._send_item
        if len(sent) != 1:
            raise ValueError(f"{self.path.name}: the {part} step sent {len(sent)} items, not one reading")
        return sent[0]

    def rates(self, state, held_input) -> tuple:
        """The plant's #ContinuousHold rates (time derivatives) at a state."""
        trial = dict(self.engine.state)
        trial.update(zip(self.state_keys, map(float, state)))
        trial[self.input_key] = float(held_input)
        evaluator = self._Evaluator(trial, self.plant_context, self.parser.ref_bindings, self.system,
                                    strict=True, functions=self.engine.functions)
        holds = [sa for sa in self.parser.step_actions
                 if sa.context == self.plant_context and "ContinuousHold" in sa.metadata]
        return tuple(float(evaluator.evaluate(sa.expression)) for sa in holds)

    # -- wiring ---------------------------------------------------------------
    def origin(self, key: str) -> str:
        """The attribute a value comes from: binds followed to their canonical
        key, and a port value received through a flow traced to its sender."""
        seen = set()
        while key not in seen:
            seen.add(key)
            key = self._canonical(self.engine.state, key)
            # A reference part bound to a part (bind sensor.plant = plant).
            alias = next((a for a in self.parser.ref_bindings
                          if key.startswith(a + "::") and self.parser.ref_bindings[a] in self.parser.part_instances), None)
            if alias is not None:
                key = self.parser.ref_bindings[alias] + key[len(alias):]
                continue
            for flow in self.parser.flows:
                to_prefix = f"{self.system}::{flow.to_port.replace('.', '::')}::"
                if key.startswith(to_prefix):
                    key = f"{self.system}::{flow.from_port.replace('.', '::')}::" + key[len(to_prefix):]
                    break
            else:
                return key
        raise ValueError(f"{self.path.name}: cyclic wiring at {key}")

    def ref_key(self, path, context: str):
        """The origin key of a reference read in `context`."""
        resolver = self._Evaluator(self.engine.state, context, self.parser.ref_bindings,
                                   self.system, strict=True)
        key = resolver._resolve_key(path)
        if key is None:
            raise ValueError(f"{context}: unresolved " + ".".join(path))
        return self.origin(key)

    def received_through_flow(self, path, context: str) -> bool:
        """Whether a reference reads a port value delivered by a flow. The
        simulator propagates flows while solving, at the start of each tick
        before any part step runs, so such a value is the sender's value at the
        start of the tick."""
        resolver = self._Evaluator(self.engine.state, context, self.parser.ref_bindings,
                                   self.system, strict=True)
        key = self._canonical(self.engine.state, resolver._resolve_key(path))
        return any(key.startswith(f"{self.system}::{flow.to_port.replace('.', '::')}::")
                   for flow in self.parser.flows)

    @property
    def executed_input_key(self) -> str:
        """The actuator attribute the plant's held input comes from."""
        return self.origin(self.input_key)

    def assignments(self, statements, context):
        """(target key, statement) for a step or effect body's top-level
        assignments, in order; conditional or nested assignments are rejected."""
        from sysml_parser import AssignStmt, IfStmt
        rows = []
        for stmt in statements:
            if isinstance(stmt, IfStmt):
                raise ValueError(f"{context}: conditional assignments are not supported here")
            if isinstance(stmt, AssignStmt):
                rows.append((self.origin(f"{context}::" + "::".join(stmt.target)), stmt))
        return rows

    @property
    def mutable_keys(self) -> frozenset:
        """Every key a step, a transition effect or an accepted item writes."""
        cached = self.__dict__.get("_mutable")
        if cached is None:
            from sysml_parser import AssignStmt, IfStmt, AcceptStmt
            keys = set()

            def walk(statements, context):
                for stmt in statements:
                    if isinstance(stmt, AssignStmt):
                        keys.add(self.origin(f"{context}::" + "::".join(stmt.target)))
                    elif isinstance(stmt, IfStmt):
                        walk(stmt.body, context)
                        walk(stmt.else_body, context)
                    elif isinstance(stmt, AcceptStmt) and stmt.var_name:
                        keys.add(f"{context}::{stmt.var_name}")
            for context, body in self.parser.step_action_bodies:
                walk(body, context)
            for context, machine in self.parser.instance_state_machines.items():
                for t in machine.transitions:
                    walk(t.do_action or [], context)
            cached = self._mutable = frozenset(keys)
        return cached

    def is_mutable(self, key: str) -> bool:
        return any(key == k or key.startswith(k + "::") or k.startswith(key + "::")
                   for k in self.mutable_keys)

    def evaluate(self, expr, context: str, scalar, lookup, call=None):
        """A SysML expression in an injected exact arithmetic. `lookup(key, path)`
        gives the value of a dynamic reference (or None); every other reference
        must be a parameter, read as scalar(its source literal), and literals
        are scalar(the literal as written). Comparisons and Boolean operators
        are applied as the arithmetic defines them."""
        from sysml_parser import LiteralExpr, RefExpr, BinaryExpr, UnaryExpr, TernaryExpr, CallExpr
        state = self.engine.state

        def ev(e):
            if isinstance(e, CallExpr) and call is not None:
                # A declared function the caller interprets (sensor quantization).
                return call(e.name, [ev(a) for a in e.args])
            if isinstance(e, LiteralExpr):
                return e.value if type(e.value) is bool else scalar(exact(e.value, e.text))
            if isinstance(e, RefExpr):
                value = lookup(None, e.path)
                if value is not None:
                    return value
                key = self.ref_key(e.path, context)
                value = lookup(key, e.path)
                if value is not None:
                    return value
                if self.is_mutable(key):
                    raise ValueError(f"{context}: unresolved dynamic reference {key}")
                v = state[key]
                if hasattr(v, "expression") and hasattr(v, "context"):
                    # A derived attribute: its defining expression, in its own context.
                    return self.evaluate(v.expression, v.context, scalar, lookup, call)
                return v if type(v) is bool else scalar(exact(v, self.key_text(key)))
            if isinstance(e, UnaryExpr) and e.op == "-":
                return -ev(e.operand)
            if isinstance(e, TernaryExpr):
                # The condition must be decided by the arithmetic (a symbolic
                # one raises rather than silently choosing a branch).
                return ev(e.true_expr) if bool(ev(e.condition)) else ev(e.false_expr)
            if isinstance(e, UnaryExpr) and e.op == "not":
                value = ev(e.operand)
                return (not value) if type(value) is bool else value.negation()
            if isinstance(e, BinaryExpr):
                a, b = ev(e.left), ev(e.right)
                if e.op in ("and", "or"):
                    # Booleans combine directly; symbolic arithmetics build
                    # the connective (both operands are always evaluated).
                    if type(a) is bool and type(b) is bool:
                        return (a and b) if e.op == "and" else (a or b)
                    return (a & b) if e.op == "and" else (a | b)
                ops = {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b,
                       "<": lambda: a < b, "<=": lambda: a <= b, ">": lambda: a > b, ">=": lambda: a >= b,
                       "==": lambda: a == b, "!=": lambda: a != b}
                if e.op in ops:
                    return ops[e.op]()
            raise ValueError(f"{context}: expression outside injected exact arithmetic")
        return ev(expr)

    # -- exact symbolic forms -------------------------------------------------
    def initial(self, key):
        """A key's source value, exactly: its literal as declared, not its live
        simulation value (the shared engine's state moves when the plant is
        stepped). A derived attribute is its defining expression."""
        table = self.__dict__.get("_initial")
        if table is None:
            table = self._initial = {self._canonical(self.engine.state, qn): (v, self.texts.get(qn))
                                     for qn, v in self.values.items() if v is not None}
        if key in table:
            value, text = table[key]
            return value if type(value) is bool else exact(value, text)
        value = self.engine.state.get(key)
        if hasattr(value, "expression") and hasattr(value, "context"):
            return self.evaluate(value.expression, value.context, Fraction, lambda k, p: None)
        raise ValueError(f"{self.path.name}: {key} has no declared source value")

    def key_text(self, key):
        """The source literal of the parameter stored at a canonical state key."""
        table = self.__dict__.get("_key_texts")
        if table is None:
            table = self._key_texts = {self._canonical(self.engine.state, qn): text
                                       for qn, text in self.texts.items() if text is not None}
        return table.get(key)

    def form(self, expr, context: str, variables, earlier=None) -> dict:
        """The exact symbolic form of a SysML expression (see _canon): literals
        as written, parameters as their source literals, the keys in
        `variables` as variables, and keys in `earlier` replaced by their
        forms. Division is only by a single term. Anything else (comparison,
        conditional, division by a sum) is rejected, never approximated."""
        from sysml_parser import LiteralExpr, RefExpr, BinaryExpr, UnaryExpr, CallExpr
        state = self.engine.state
        resolver = self._Evaluator(state, context, self.parser.ref_bindings, self.system, strict=True)
        earlier = earlier or {}

        def f(e):
            if isinstance(e, LiteralExpr):
                if type(e.value) is bool:
                    raise ValueError(f"{context}: boolean in an arithmetic expression")
                return {(): exact(e.value, e.text)} if e.value != 0 else {}
            if isinstance(e, RefExpr):
                # A value the step assigned earlier, such as an item field.
                local = self._canonical(state, f"{context}::" + "::".join(e.path))
                if local in earlier:
                    return earlier[local]
                key = resolver._resolve_key(e.path)
                if key is None and tuple(e.path) == ("pi",):
                    return {((("const", "pi"), 1),): Fraction(1)}   # the SysML constant pi, kept symbolic
                if key is None:
                    raise ValueError(f"{context}: unresolved " + ".".join(e.path))
                key = self._canonical(state, key)
                if key in earlier:
                    return earlier[key]
                if key in variables:
                    return {var_monomial(key): Fraction(1)}
                value = exact(state[key], self.key_text(key))
                return {(): value} if value != 0 else {}
            if isinstance(e, UnaryExpr) and e.op == "-":
                return {m: -c for m, c in f(e.operand).items()}
            if isinstance(e, BinaryExpr) and e.op in ("+", "-"):
                return _add(f(e.left), f(e.right), 1 if e.op == "+" else -1)
            if isinstance(e, BinaryExpr) and e.op == "*":
                return _mul(f(e.left), f(e.right))
            if isinstance(e, BinaryExpr) and e.op == "/":
                divisor = f(e.right)
                if len(divisor) != 1:
                    raise ValueError(f"{context}: division by a sum or by zero")
                (m, c), = divisor.items()
                return _mul(f(e.left), {tuple((a, -k) for a, k in m): 1/c})
            if isinstance(e, CallExpr) and len(e.args) == 1:
                return {((("call", e.name, _freeze(f(e.args[0]))), 1),): Fraction(1)}
            raise ValueError(f"{context}: expression outside exact symbolic arithmetic")
        return f(expr)

    def hold_forms(self) -> tuple:
        """Each #ContinuousHold rate as an exact form in the plant state and
        held input, with the values its step assigns before the holds (such as
        a derivative item) substituted, as the simulator evaluates them."""
        variables = set(self.state_keys) | {self.input_key}
        earlier, forms = {}, []
        for sa in self.parser.step_actions:
            if sa.context != self.plant_context:
                continue
            hold = "ContinuousHold" in sa.metadata
            if sa.condition is not None and (hold or not forms):
                raise ValueError(f"{self.path.name}: conditional assignment in the plant step")
            if hold:
                forms.append(self.form(sa.expression, self.plant_context, variables, earlier))
            elif not forms:
                earlier[self._canonical(self.engine.state, sa.target_key)] = \
                    self.form(sa.expression, self.plant_context, variables, earlier)
        return tuple(forms)

    def affine_hold(self):
        """(offset, A, B): exact rationals with rates = offset + A x + B u,
        read symbolically from the plant's #ContinuousHold expressions. Any
        term that is not constant or first degree in one variable is
        rejected."""
        keys = [*self.state_keys, self.input_key]
        allowed = {()} | {var_monomial(k) for k in keys}
        forms = self.hold_forms()
        for form in forms:
            if not set(form) <= allowed:
                raise ValueError(f"{self.path.name}: #ContinuousHold rates are not affine")
        zero = Fraction(0)
        offset = tuple(form.get((), zero) for form in forms)
        A = tuple(tuple(form.get(var_monomial(k), zero) for k in self.state_keys) for form in forms)
        B = tuple(form.get(var_monomial(self.input_key), zero) for form in forms)
        return offset, A, B

    # -- compiled expressions ---------------------------------------------------
    def expression_source(self, expr, context: str, variables: dict, trigger=None) -> str:
        """Python source for a SysML expression, keeping its operation order.
        References to the state keys in `variables` become those variable
        names; trigger=(item, name) maps item.<field> to `name`; every other
        reference is the model's own value, written as a binary64 literal."""
        from sysml_parser import LiteralExpr, RefExpr, BinaryExpr, UnaryExpr
        resolver = self._Evaluator(self.engine.state, context, self.parser.ref_bindings,
                                   self.system, strict=True)

        def emit(e):
            if isinstance(e, LiteralExpr):
                return repr(e.value) if type(e.value) is bool else repr(float(e.value))
            if isinstance(e, RefExpr):
                if trigger is not None and e.path[0] == trigger[0]:
                    if len(e.path) != 2:
                        raise ValueError(f"{context}: unsupported trigger reference")
                    return trigger[1]
                key = resolver._resolve_key(e.path)
                if key is None:
                    raise ValueError(f"{context}: unresolved " + ".".join(e.path))
                key = self._canonical(self.engine.state, key)
                if key in variables:
                    return variables[key]
                value = self.engine.state[key]
                if type(value) not in (int, float):
                    raise ValueError(f"{key} has no numeric value")
                return repr(float(value))
            if isinstance(e, UnaryExpr) and e.op == "-":
                return f"(-{emit(e.operand)})"
            if isinstance(e, BinaryExpr):
                op = {"and": "&", "or": "|"}.get(e.op, e.op)
                if op not in ("+", "-", "*", "/", "<", ">", "<=", ">=", "==", "&", "|"):
                    raise ValueError(f"{context}: unsupported operator {e.op}")
                return f"({emit(e.left)}{op}{emit(e.right)})"
            raise ValueError(f"{context}: unsupported expression")
        return emit(expr)

    def transition_source(self, part: str, output: str, variable: str) -> str:
        """Python source for the value a part's state machine assigns to
        `output` when it accepts its trigger item: a conditional over its
        transitions' guards, in declaration order, with the trigger item's
        field as the variable `variable`."""
        from sysml_parser import AssignStmt
        context = f"{self.system}::{part}"
        machine = self.parser.instance_state_machines[context]
        machine = machine[0] if isinstance(machine, (list, tuple)) else machine
        triggers = {t.trigger_var for t in machine.transitions}
        if len(triggers) != 1:
            raise ValueError(f"{context}: expected one trigger item")
        trigger = (triggers.pop(), variable)
        branches = []
        for t in machine.transitions:
            values = [s.expr for s in t.do_action if isinstance(s, AssignStmt) and s.target == [output]]
            if len(values) != 1 or t.guard is None:
                raise ValueError(f"{context}: transition {t.name} must be guarded and assign {output} once")
            branches.append((self.expression_source(t.guard, context, {}, trigger),
                             self.expression_source(values[0], context, {}, trigger)))
        source = branches[-1][1]
        for guard, value in reversed(branches[:-1]):
            source = f"({value} if {guard} else {source})"
        # The guards must select exactly one transition for every finite value.
        guards = [eval(compile(f"lambda {variable}: {g}", context, "eval"), {"__builtins__": {}})
                  for g, _ in branches]
        for x in (-1e300, -2.0, -1.0000000000000002, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0000000000000002, 2.0, 1e300):
            if sum(bool(g(x)) for g in guards) != 1:
                raise ValueError(f"{context}: guards must select one transition at {x}")
        return source

    def requirements_check(self, requirements, keys):
        """A function of the given state keys' values that is True when every
        requirement holds; all other values are the model's own."""
        names = {k: f"x{i}" for i, k in enumerate(keys)}
        body = " & ".join(f"({self.expression_source(r.expression, r.context, names)})"
                          for r in requirements) or "True"
        return eval(compile(f"lambda {', '.join(names.values())}: bool({body})", str(self.path), "eval"),
                    {"__builtins__": {"bool": bool}})

    # -- requirements ---------------------------------------------------------
    def prohibitions(self):
        """The #Prohibition requirements on a single state. A temporal one (STL
        operators) is not a state predicate: nuXmv proves it and the DSTL
        monitor evaluates it."""
        from sysml_parser import is_temporal
        return [r for r in self.parser.parsed_requirements
                if "Prohibition" in r.metadata and not is_temporal(r.expression)]

    def _reads(self, requirement) -> set:
        from sysml_parser import RefExpr
        evaluator = self._Evaluator(self.engine.state, requirement.context, self.parser.ref_bindings,
                                    self.system, strict=True, functions=self.engine.functions)
        keys = set()

        def walk(e):
            if isinstance(e, RefExpr):
                key = evaluator._resolve_key(e.path)
                if key is not None:
                    keys.add(self._canonical(self.engine.state, key))
            for child in _children(e):
                walk(child)
        walk(requirement.expression)
        return keys

    def prohibitions_reading(self, keys) -> list:
        """The #Prohibition requirements that read any of the given state keys."""
        keys = set(keys)
        return [r for r in self.prohibitions() if self._reads(r) & keys]

    def holds(self, requirement, assignment: dict) -> bool:
        """Evaluate a requirement with the given state keys set; every other
        value is the model's own."""
        trial = dict(self.engine.state)
        trial.update(assignment)
        value = self._Evaluator(trial, requirement.context, self.parser.ref_bindings, self.system,
                                strict=True, functions=self.engine.functions).evaluate(requirement.expression)
        if type(value) is not bool:
            raise ValueError(f"requirement {requirement.name} is not Boolean")
        return value


def neural_interface(parser):
    """(input names, input types, output name, output type, required inputs: every input but the
    #Completion one) of the SysML #Neural action."""
    neural = [a for d in parser.part_defs.values() for a in d.action_defs if 'Neural' in a.metadata]
    if len(neural) != 1 or len(neural[0].out_params) != 1:
        raise ValueError('expected one #Neural action with one output')
    a = neural[0]
    return (tuple(p.name for p in a.in_params), tuple(p.type_name for p in a.in_params),
            a.out_params[0].name, a.out_params[0].type_name,
            tuple(p.name for p in a.in_params if 'Completion' not in p.metadata))


def start_groups(path, keys, initial=None):
    """The plant-state boxes of the SysML #ScenarioConstraint alternatives.
    Each 'or' chain is a choice of members, each 'and' a product; a comparison
    of a state with a literal bounds it. Returns None when no constraint bounds
    the given states."""
    from sysml_parser import SysMLParser, BinaryExpr, RefExpr
    from env import _numeric_literal
    parser = SysMLParser(str(path)); parser.parse()
    keys = [parser.system_part + "::" + k for k in keys]
    def boxes(expr):
        if isinstance(expr, BinaryExpr) and expr.op == "and":
            return [{**a, **{k: (max(a.get(k, v)[0], v[0]), min(a.get(k, v)[1], v[1])) for k, v in b.items()}}
                    for a in boxes(expr.left) for b in boxes(expr.right)]
        if isinstance(expr, BinaryExpr) and expr.op == "or":
            return boxes(expr.left) + boxes(expr.right)
        if isinstance(expr, BinaryExpr) and expr.op in (">=", "<=", "=="):
            op, ref, lit = expr.op, expr.left, _numeric_literal(expr.right)
            if not isinstance(ref, RefExpr) or lit is None:
                op, ref, lit = {">=": "<=", "<=": ">=", "==": "=="}[expr.op], expr.right, _numeric_literal(expr.left)
            if isinstance(ref, RefExpr) and lit is not None:
                key = parser.system_part + "::" + "::".join(ref.path)
                if key in keys:
                    return [{key: (lit if op != "<=" else -math.inf, lit if op != ">=" else math.inf)}]
        return [{}]
    groups = []
    for constraint in parser.parsed_constraints:
        if "ScenarioConstraint" not in getattr(constraint, "metadata", []):
            continue
        found = [b for b in boxes(constraint.expression) if any(k in b for k in keys)]
        if found:
            if groups:
                raise ValueError("start groups split over several constraints")
            groups = found
    if not groups:
        return None
    result = []
    for b in groups:
        # a state the constraint leaves free starts at its declared value (initial: {key: value})
        box = tuple(b.get(k, (initial[k], initial[k]) if initial and k in initial else (-math.inf, math.inf)) for k in keys)
        if not all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in box):
            raise ValueError("a start group has no finite range: %r" % (box,))
        result.append(box)
    return tuple(result)
