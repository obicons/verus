"""Generic binding: every fact read from the SysML model through the shared parser.

The formula is G[0,T] S and G[0,T] O and F[0,T-D] G[0,D] B (F[0,T] B when D
is zero), where S is the conjunction of the model's #Prohibition requirements
and of the #NeuralRequirement hold bounds, O that of its #Obligation
requirements, B is the controller's #Completion input, T is
episodeDeadlineSeconds and D is requiredHoldSeconds. A model that states no
episodeDeadlineSeconds has no completion goal and unbounded invariants: G S and
G O (Globally); one that states no system stepDurationSeconds takes the step
the caller gives (the extractor's time step). Units are those written on the
model's values; an attribute declared plain Real carries none and is
dimensionless ("1"). A Boolean attribute is a Prop (an atomic proposition).
A requirement written with the STL library's operators (STL::always,
STL::eventually, STL::'until'; tools/dstl/sysml/STL.sysml), of either kind,
goes into its own conjunct G[0,T] R (TEMPORAL): each call becomes an Always,
Eventually or Until node over [lower, upper] seconds, the bounds constants (a
literal, read as seconds, or a model value in s); the conditions may not use
the operators themselves.
A #Completion requirement is the task, stated in those operators: it replaces
the template F[0,T-D] G[0,D] B as the goal, a conjunct judged from the run's
start (no outer Always), and may nest them two deep (an eventually over an
always over a state condition, say). It needs episodeDeadlineSeconds; every
window must close by it, and it may not use until or be an always from 0 over
a state condition (a safety requirement, which the monitor and the SMV
translation would treat as one). A model without one keeps the template.
An attribute some action assigns, or one defined by an expression, is a
Signal; one with only a value is a Parameter.
Signal roles follow the model's structure: a #ScenarioInput is a target, the
part with the #ContinuousHold step is physical, the part feeding the
controller's sensor port is reported, and anything else is a command.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys

from ..contracts import OBLIGATIONS, SAFETY, TEMPORAL, FormulaSpec, ModelFacts, Node, SourceBinding

_REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_REPO / "sysml-models"))
from sysml_parser import (  # noqa: E402
    AssignStmt, BinaryExpr, CallExpr, IfStmt, InputBindingStmt, LiteralExpr, RefExpr,
    SubactionCallStmt, SysMLParser, TemporalExpr, UnaryExpr, is_temporal,
)

_COMPARISONS = {">=": "Ge", "<=": "Le", ">": "Gt", "<": "Lt"}
_ARITHMETIC = {"+": "Add", "-": "Sub", "*": "Mul", "/": "Div"}


def _decimal(value) -> str:
    text = format(Decimal(repr(float(value))).normalize(), "f")
    return text if text != "-0" else "0"


class _Model:
    """What the generic binding needs from one parsed SysML model."""

    def __init__(self, path: Path):
        self.path = path
        self.parser = SysMLParser(str(path))
        self.parser.parse()
        p = self.parser
        self.system = p.system_part
        self.values = {q.qualified_name: q for q in p.parameters}
        self.literals = {d.qualified_name: d.expression for d in p.derived_attributes
                         if isinstance(d.expression, LiteralExpr)}
        self.stepped = {sa.target_key for sa in p.step_actions}
        for fqn, sm in p.instance_state_machines.items():
            for transition in sm.transitions:
                for stmt in transition.do_action or []:
                    if isinstance(stmt, AssignStmt):
                        self.stepped.add(fqn + "::" + "::".join(stmt.target))
        # Attributes the parts' actions assign (at any nesting) vary as well.
        for fqn in [self.system, *p.part_instances]:
            part = self.part_def(fqn)
            for action in getattr(part, "actions", ()) if part else ():
                for stmt in _statements(action.body):
                    if isinstance(stmt, AssignStmt):
                        self.stepped.add(fqn + "::" + "::".join(stmt.target))
        # An attribute defined by an expression is computed from the state.
        self.derived = {d.qualified_name for d in p.derived_attributes
                        if not isinstance(d.expression, LiteralExpr)}
        self.scenario = {q.qualified_name for q in p.parameters if "ScenarioInput" in q.metadata}
        self.physical_parts = {sa.context for sa in p.step_actions if "ContinuousHold" in sa.metadata}
        self.controller = p.controller_part
        self.reported_parts = set()
        self.reading_sources = {}
        self._wire_sensor_reading()

    # -- structure -------------------------------------------------------
    def part_def(self, fqn: str):
        if fqn == self.system:
            return self.parser.part_defs.get(self.parser.system_type)
        inst = self.parser.part_instances.get(fqn)
        return self.parser.part_defs.get(inst.part_type) if inst else None

    def _wire_sensor_reading(self) -> None:
        """reading.X in the controller -> the attribute its sender assigns to reading.X."""
        ctrl = self.part_def(self.controller)
        local = self.controller.split("::")[-1]
        for action in ctrl.actions:
            for stmt in action.body:
                if type(stmt).__name__ != "AcceptStmt" or not stmt.var_name:
                    continue
                port = stmt.port.split(".")[0]
                peers = [a if b == f"{local}.{port}" else b for a, b in self.parser.connects
                         if f"{local}.{port}" in (a, b)]
                if len(peers) != 1:
                    raise ValueError(f"controller port {port} must connect to exactly one part")
                sender = f"{self.system}::{peers[0].split('.')[0]}"
                self.reported_parts.add(sender)
                for sender_action in self.part_def(sender).actions:
                    for assign in sender_action.body:
                        if isinstance(assign, AssignStmt) and len(assign.target) == 2:
                            if not isinstance(assign.expr, RefExpr):
                                raise ValueError(f"reading field {assign.target[1]} is not a plain attribute")
                            self.reading_sources[(stmt.var_name, assign.target[1])] = (
                                sender + "::" + "::".join(assign.expr.path))

    # -- names, values and units -----------------------------------------
    def key(self, path: list[str], context: str, subject: str | None = None) -> str:
        if subject and path[0] == subject:
            return "::".join([self.system, *path[1:]])
        if len(path) == 2 and (path[0], path[1]) in self.reading_sources:
            return self.reading_sources[(path[0], path[1])]
        return "::".join([context, *path])

    def canonical(self, key: str) -> str:
        """key itself if the model knows it; otherwise the attribute it names through
        a reference part bound to another part."""
        known = lambda k: k in self.values or k in self.literals or k in self.stepped or k in self.scenario
        if known(key):
            return key
        for alias, target in sorted(self.parser.ref_bindings.items(), key=lambda a: -len(a[0])):
            if key.startswith(alias + "::") and known(target + key[len(alias):]):
                return target + key[len(alias):]
        return key

    def attribute_type(self, key: str) -> str | None:
        owner, name = key.rsplit("::", 1)
        part = self.part_def(owner)
        return part.attributes.get(name) if part is not None else None

    def is_boolean(self, key: str) -> bool:
        return self.attribute_type(key) == "Boolean"

    def varies(self, key: str) -> bool:
        return key in self.stepped or key in self.scenario or key in self.derived

    def value(self, key: str):
        if key in self.values:
            return self.values[key].value
        if key in self.literals:
            return self.literals[key].value
        raise ValueError(f"no value in the model for {key}")

    def unit(self, key: str) -> str:
        if key in self.parser.parameter_units:
            return self.parser.parameter_units[key]
        owner, name = key.rsplit("::", 1)
        part = self.part_def(owner)
        if part is not None and name in part.default_units:
            return part.default_units[name]
        if part is not None and name in part.quantity_types:
            raise ValueError(f"{key} is declared {part.quantity_types[name]} but its value has no unit")
        return "1"

    def role(self, key: str) -> str:
        owner = key.rsplit("::", 1)[0]
        if key in self.scenario:
            return "target"
        if owner in self.physical_parts:
            return "physical"
        if owner in self.reported_parts:
            return "reported"
        return "command"

    def dotted(self, key: str) -> str:
        return key.replace("::", ".")

    # -- the controller's #Completion input ------------------------------
    def completion(self):
        ctrl = self.part_def(self.controller)
        policy = [a for a in ctrl.action_defs if "Neural" in a.metadata]
        if len(policy) != 1:
            raise ValueError("the controller must own exactly one #Neural action def")
        names = [q.name for q in policy[0].in_params if "Completion" in q.metadata]
        if len(names) != 1:
            raise ValueError("the #Neural policy must have exactly one #Completion input")
        for action in ctrl.actions:
            for stmt in action.body:
                if isinstance(stmt, SubactionCallStmt) and stmt.type_name == policy[0].name:
                    for binding in stmt.bindings:
                        if isinstance(binding, InputBindingStmt) and binding.name == names[0]:
                            return names[0], binding.expr
        raise ValueError("the policy call does not bind its #Completion input")

    def task_seconds(self, name: str) -> Decimal:
        matches = [k for k in self.values if k.endswith("::" + name)]
        if len(matches) != 1:
            raise ValueError(f"the model must give exactly one {name}")
        if self.unit(matches[0]) != "s":
            raise ValueError(f"{name} must be in seconds")
        return Decimal(_decimal(self.value(matches[0])))

    def has_task_seconds(self, name: str) -> bool:
        return any(k.endswith("::" + name) for k in self.values)

    def step_seconds(self, default: str | None = None) -> str:
        key = f"{self.system}::stepDurationSeconds"
        if key not in self.values and default is not None:
            return _decimal(default)
        if self.unit(key) != "s":
            raise ValueError("the system stepDurationSeconds must be in seconds")
        return _decimal(self.value(key))


class _Builder:
    def __init__(self, model: _Model):
        self.m = model
        self.nodes: dict[str, Node] = {}
        self.units: dict[str, str] = {}
        self.count = 0

    def add(self, node: Node, unit: str = "1") -> str:
        if node.id not in self.nodes:
            self.nodes[node.id] = node
            self.units[node.id] = unit
        return node.id

    def unit_literal(self, ident: str, unit: str) -> str:
        """A bare (dimensionless) literal compared with, added to or subtracted
        from a quantity takes that quantity's unit."""
        n = self.nodes[ident]
        if n.kind != "Literal" or self.units[ident] != "1" or unit == "1":
            return ident
        slug = re.sub(r"[^A-Za-z0-9]", "_", unit)
        return self.add(Node(f"{ident}_{slug}", "Literal", value=n.value, unit=unit), unit)

    def matched(self, left, lu, right, ru):
        """Operands with a bare literal given the other side's unit."""
        if lu != ru and lu == "1" and self.nodes[left].kind == "Literal":
            return self.unit_literal(left, ru), ru, right, ru
        if lu != ru and ru == "1" and self.nodes[right].kind == "Literal":
            return left, lu, self.unit_literal(right, lu), lu
        return left, lu, right, ru

    def fresh(self, stem: str) -> str:
        self.count += 1
        return f"{stem}_{self.count}"

    def expression(self, e, context: str, subject: str | None):
        """Arithmetic expression -> (node id, unit)."""
        if isinstance(e, LiteralExpr):
            if isinstance(e.value, bool):
                raise ValueError("a Boolean literal is not an arithmetic value")
            value = _decimal(e.value)
            return self.add(Node(f"literal_{value.replace('-', 'minus_').replace('.', '_')}", "Literal", value=value)), "1"
        if isinstance(e, RefExpr):
            key = self.m.canonical(self.m.key(e.path, context, subject))
            if self.m.is_boolean(key):
                raise ValueError(f"the Boolean {self.m.dotted(key)} is not an arithmetic value")
            unit, path = self.m.unit(key), self.m.dotted(key)
            ident = path.split(".", 1)[1].replace(".", "_")
            if self.m.varies(key):
                return self.add(Node(ident, "Signal", unit=unit, source_path=path, role=self.m.role(key)), unit), unit
            return self.add(Node(ident, "Parameter", value=_decimal(self.m.value(key)), unit=unit,
                                 source_path=path), unit), unit
        if isinstance(e, UnaryExpr) and e.op == "-":
            operand, unit = self.expression(e.operand, context, subject)
            zero = self.add(Node(f"zero_{re.sub(r'[^A-Za-z0-9]', '_', unit)}", "Literal", value="0", unit=unit), unit)
            return self.add(Node(self.fresh("negated"), "Sub", (zero, operand), unit=unit), unit), unit
        if isinstance(e, BinaryExpr) and e.op in _ARITHMETIC:
            (left, lu), (right, ru) = (self.expression(e.left, context, subject),
                                       self.expression(e.right, context, subject))
            kind = _ARITHMETIC[e.op]
            if kind in ("Add", "Sub"):
                left, lu, right, ru = self.matched(left, lu, right, ru)
                if lu != ru:
                    raise ValueError(f"cannot {kind.lower()} {lu} and {ru}")
                unit = lu
            elif kind == "Mul":
                if "1" not in (lu, ru):
                    raise ValueError(f"DSTL multiplies only by a dimensionless value, not {lu} * {ru}")
                unit = ru if lu == "1" else lu
            else:
                if ru != "1" and lu != ru:
                    raise ValueError(f"DSTL divides only by a dimensionless or same-unit value, not {lu} / {ru}")
                unit = lu if ru == "1" else "1"
            return self.add(Node(self.fresh(kind.lower()), kind, (left, right), unit=unit), unit), unit
        if isinstance(e, CallExpr) and e.name in ("holdMin", "holdMax") and len(e.args) == 1 \
                and isinstance(e.args[0], RefExpr):
            # The lowest/highest value of a stepped state over the hold the
            # decision's command starts: a Signal the simulator reports per hold.
            key = self.m.key(e.args[0].path, context, subject)
            for alias, target in sorted(self.m.parser.ref_bindings.items(), key=lambda a: -len(a[0])):
                if key.startswith(alias + "::"):      # a reference part bound to the plant
                    key = target + key[len(alias):]
                    break
            if key not in self.m.stepped:
                raise ValueError(f"{e.name}({key}) needs a stepped plant state")
            unit, path = self.m.unit(key), self.m.dotted(key)
            ident = path.split(".", 1)[1].replace(".", "_") + "_" + e.name
            return self.add(Node(ident, "Signal", unit=unit, source_path=f"{path}@{e.name}",
                                 role="physical"), unit), unit
        if isinstance(e, CallExpr):
            raise ValueError(f"function call {e.name}(...) has no DSTL expression")
        raise ValueError(f"unsupported expression {e!r}")

    def constant(self, e, context, subject) -> float:
        """The expression's value with every signal taken as zero (for normalization)."""
        if isinstance(e, CallExpr) and e.name in ("holdMin", "holdMax"):
            return 0.0
        if isinstance(e, LiteralExpr):
            return float(e.value)
        if isinstance(e, RefExpr):
            key = self.m.canonical(self.m.key(e.path, context, subject))
            return 0.0 if self.m.varies(key) else float(self.m.value(key))
        if isinstance(e, UnaryExpr) and e.op == "-":
            return -self.constant(e.operand, context, subject)
        if isinstance(e, BinaryExpr) and e.op in _ARITHMETIC:
            a, b = self.constant(e.left, context, subject), self.constant(e.right, context, subject)
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0.0}[e.op]
        return 0.0

    def boolean(self, e, context, subject) -> bool:
        return isinstance(e, RefExpr) and self.m.is_boolean(self.m.canonical(self.m.key(e.path, context, subject)))

    def seconds(self, e, context, subject, requirement) -> str:
        """A temporal bound: a constant in seconds (a bare literal is seconds)."""
        _, unit = self.expression(e, context, subject)
        if unit not in ("s", "1") or (unit == "1" and not isinstance(e, LiteralExpr)):
            raise ValueError(f"{requirement}: a temporal bound must be in seconds, not {unit}")
        if is_temporal(e) or any(n.kind == "Signal" for n in self._nodes_of(e, context, subject)):
            raise ValueError(f"{requirement}: a temporal bound must be a constant")
        return _decimal(self.constant(e, context, subject))

    def _nodes_of(self, e, context, subject):
        ident, _ = self.expression(e, context, subject)
        out, stack = [], [ident]
        while stack:
            n = self.nodes[stack.pop()]
            out.append(n)
            stack.extend(n.operands)
        return out

    def formula(self, e, context, subject, requirement, comparisons, levels=1):
        """The IR node of the Boolean expression e; at most `levels` temporal
        operators nest along any path (one in a requirement, two in a task)."""
        if isinstance(e, TemporalExpr):
            if any(is_temporal(c) for c in e.conditions) and levels < 2:
                raise ValueError(f"{requirement}: nested temporal operators are not supported")
            lower, upper = (self.seconds(x, context, subject, requirement) for x in (e.lower, e.upper))
            operands = tuple(self.formula(c, context, subject, requirement, comparisons, levels - 1)
                             for c in e.conditions)
            kind = {"always": "Always", "eventually": "Eventually", "until": "Until"}[e.op]
            return self.add(Node(self.fresh(e.op), kind, operands, lower=lower, upper=upper))
        if isinstance(e, RefExpr) and self.boolean(e, context, subject):
            key = self.m.canonical(self.m.key(e.path, context, subject))
            path = self.m.dotted(key)
            return self.add(Node(self.fresh(path.split(".", 1)[1].replace(".", "_")), "Prop", source_path=path,
                                 role=self.m.role(key), source_requirement=requirement))
        if isinstance(e, BinaryExpr) and e.op in ("and", "or"):
            left = self.formula(e.left, context, subject, requirement, comparisons, levels)
            right = self.formula(e.right, context, subject, requirement, comparisons, levels)
            return self.add(Node(self.fresh(e.op), "And" if e.op == "and" else "Or", (left, right)))
        if isinstance(e, BinaryExpr) and e.op == "implies":
            left = self.formula(UnaryExpr("not", e.left), context, subject, requirement, comparisons, levels)
            right = self.formula(e.right, context, subject, requirement, comparisons, levels)
            return self.add(Node(self.fresh("implies"), "Or", (left, right)))
        if isinstance(e, UnaryExpr) and e.op == "not":
            operand = self.formula(e.operand, context, subject, requirement, comparisons, levels)
            return self.add(Node(self.fresh("not"), "Not", (operand,)))
        if isinstance(e, BinaryExpr) and e.op == "==" and (self.boolean(e.left, context, subject)
                                                           or self.boolean(e.right, context, subject)):
            # Boolean equality: (a and b) or (not a and not b).
            return self.formula(BinaryExpr("or", BinaryExpr("and", e.left, e.right),
                                           BinaryExpr("and", UnaryExpr("not", e.left), UnaryExpr("not", e.right))),
                                context, subject, requirement, comparisons, levels)
        if isinstance(e, BinaryExpr) and e.op == "==":
            return self.formula(BinaryExpr("and", BinaryExpr("<=", e.left, e.right),
                                           BinaryExpr(">=", e.left, e.right)),
                                context, subject, requirement, comparisons, levels)
        if isinstance(e, BinaryExpr) and e.op in _COMPARISONS:
            (left, lu), (right, ru) = (self.expression(e.left, context, subject),
                                       self.expression(e.right, context, subject))
            left, lu, right, ru = self.matched(left, lu, right, ru)
            if lu != ru:
                raise ValueError(f"{requirement}: compares {lu} with {ru}")
            magnitude = max(abs(self.constant(e.left, context, subject)),
                            abs(self.constant(e.right, context, subject)))
            ident = self.fresh("compare")
            comparisons.append((ident, magnitude))
            return self.add(Node(ident, _COMPARISONS[e.op], (left, right), source_requirement=requirement))
        raise ValueError(f"{requirement}: unsupported formula {e!r}")

    def scaled(self, comparisons):
        """Normalize each comparison by the size of its constant bound; a zero
        bound takes the largest bound of the same requirement, else 1."""
        fallback = max((m for _, m in comparisons), default=0.0)
        for ident, magnitude in comparisons:
            scale = magnitude or fallback or 1.0
            node = self.nodes[ident]
            self.nodes[ident] = Node(**{**node.__dict__, "scale": _decimal(scale)})

    def conjunction(self, ids, stem):
        result = ids[0]
        for other in ids[1:]:
            result = self.add(Node(self.fresh(stem), "And", (result, other)))
        return result


def extract_model(model_path: str | Path, horizon_seconds: str | None = None) -> ModelFacts:
    path = Path(model_path).resolve()
    if not path.is_file():
        raise ValueError(f"model source does not exist: {path}")
    m = _Model(path)
    spec = build_spec_from_model(m)
    nodes = spec.nodes
    signals = {n.source_path: SourceBinding(n.source_path, n.unit, n.role) for n in nodes if n.kind in ("Signal", "Prop")}
    parameters = {n.source_path: n.value for n in nodes if n.kind == "Parameter"}
    task = {"model_kind": "sysml", **{"unit:" + n.source_path: n.unit for n in nodes if n.kind == "Parameter"}}
    requirements = {r.name: r.name for r in m.parser.parsed_requirements if "Prohibition" in r.metadata}
    horizon = _decimal(m.task_seconds("episodeDeadlineSeconds"))
    if horizon_seconds is not None and Decimal(horizon_seconds) != Decimal(horizon):
        raise ValueError("the horizon is the model's episodeDeadlineSeconds; it cannot be overridden")
    return ModelFacts(model_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      step_duration_seconds=m.step_seconds(), parameters=parameters, signals=signals,
                      properties=requirements, task=task, horizon_seconds=horizon)


def build_spec(facts: ModelFacts) -> FormulaSpec:
    return build_spec_from_model(_Model(Path(facts.model_path)))


def build_spec_from_model(m: _Model, step_seconds: str | None = None) -> FormulaSpec:
    """The model's IR. step_seconds is used only when the model states no system
    stepDurationSeconds."""
    b = _Builder(m)
    safety, obligations, temporal, tasks = [], [], [], []
    for requirement in m.parser.parsed_requirements:
        if "Completion" in requirement.metadata:
            # The task: a goal on the run from its start, in place of the template.
            if {"Prohibition", "Obligation"} & set(requirement.metadata):
                raise ValueError(f"{requirement.name}: a #Completion requirement is neither #Prohibition nor #Obligation")
            tasks.append(requirement)
            continue
        kinds = [k for k in ("Prohibition", "Obligation") if k in requirement.metadata]
        if len(kinds) != 1:
            raise ValueError(f"{requirement.name}: a requirement must be exactly one of #Prohibition and #Obligation")
        comparisons = []
        group = temporal if is_temporal(requirement.expression) else safety if kinds[0] == "Prohibition" else obligations
        group.append(b.formula(requirement.expression, m.system, requirement.subject_var, requirement.name, comparisons))
        b.scaled(comparisons)
    if not safety:
        raise ValueError("the model has no #Prohibition requirements")
    # The shield contract's bounds over each whole hold (#NeuralRequirement
    # conjuncts with holdMin/holdMax). Conjuncts about the policy's own output
    # are the shield's admission rule, not a plant safety property: left out.
    def conjuncts(e):
        if isinstance(e, BinaryExpr) and e.op == "and":
            return conjuncts(e.left) + conjuncts(e.right)
        return [e]

    def calls(e):
        if isinstance(e, CallExpr):
            return e.name in ("holdMin", "holdMax") or any(calls(a) for a in e.args)
        return any(calls(getattr(e, k)) for k in ("left", "right", "operand") if hasattr(e, k))

    def mentions(e, name):
        if isinstance(e, RefExpr):
            return bool(e.path) and e.path[0] == name
        if isinstance(e, CallExpr):
            return any(mentions(a, name) for a in e.args)
        return any(mentions(getattr(e, k), name) for k in ("left", "right", "operand") if hasattr(e, k))
    from sysml_parser import ExpressionParser
    controller_def = m.part_def(m.controller)
    for req_name, subject_var, _type, text, metadata in getattr(controller_def, "requirements", ()):
        if "NeuralRequirement" not in metadata:
            continue
        held = [c for c in conjuncts(ExpressionParser(text).parse()) if calls(c)]
        if any(subject_var and mentions(c, subject_var) for c in held):
            raise ValueError(f"{req_name}: a hold bound mixes in the policy output")
        for c in held:
            comparisons = []
            safety.append(b.formula(c, m.controller, subject_var,
                                    f"{req_name} (throughout each hold)", comparisons))
            b.scaled(comparisons)
    def invariant(ident, conjuncts, stem):
        operand = (b.conjunction(conjuncts, stem),)
        if deadline is None:
            return b.add(Node(ident, "Globally", operand))
        return b.add(Node(ident, "Always", operand, lower="0", upper=_decimal(deadline)))

    deadline = m.task_seconds("episodeDeadlineSeconds") if m.has_task_seconds("episodeDeadlineSeconds") else None
    goals = []
    if tasks:
        if deadline is None:
            raise ValueError("a #Completion requirement needs the model's episodeDeadlineSeconds")
        for task in tasks:
            comparisons = []
            goals.append(b.formula(task.expression, m.system, task.subject_var, task.name, comparisons, levels=2))
            b.scaled(comparisons)
            _check_task(b.nodes, goals[-1], task.name, deadline)
    elif deadline is not None:
        name, expression = m.completion()
        comparisons = []
        complete = b.formula(expression, m.controller, None, f"#Completion {name}", comparisons)
        b.scaled(comparisons)
    parts = [invariant(SAFETY, safety, "safety")]
    if obligations:
        parts.append(invariant(OBLIGATIONS, obligations, "obligation"))
    if temporal:
        parts.append(invariant(TEMPORAL, temporal, "temporal"))
    parts += goals
    if deadline is not None and not tasks:
        hold = m.task_seconds("requiredHoldSeconds")
        if hold < 0 or hold > deadline:
            raise ValueError("requiredHoldSeconds must lie within episodeDeadlineSeconds")
        if hold == 0:
            done = b.add(Node("complete_by_deadline", "Eventually", (complete,), lower="0", upper=_decimal(deadline)))
        else:
            held = b.add(Node("complete_held", "Always", (complete,), lower="0", upper=_decimal(hold)))
            done = b.add(Node("complete_by_deadline", "Eventually", (held,), lower="0",
                              upper=_decimal(deadline - hold)))
        parts.append(done)
    root = parts[0]
    for part in parts[1:]:
        last = part == parts[-1]
        root = b.add(Node(("safe_and_complete" if deadline is not None else "contract") if last
                          else b.fresh("contract"), "And", (root, part)))
    used = set()

    def visit(i):
        if i not in used:
            used.add(i)
            for o in b.nodes[i].operands:
                visit(o)
    visit(root)
    b.nodes = {i: n for i, n in b.nodes.items() if i in used}
    nodes = tuple(Node(**{**n.__dict__, "unit": b.units[n.id]}) if n.kind in ("Signal", "Parameter", "Literal",
                  "Add", "Sub", "Mul", "Div") else n for n in b.nodes.values())
    name = re.sub(r"\W", "_", m.parser.package_name or "model") + "_contract"
    return FormulaSpec(name, m.path.name, hashlib.sha256(m.path.read_bytes()).hexdigest(),
                       m.step_seconds(step_seconds), nodes, root)


def _check_task(nodes, root, name, deadline):
    """A #Completion requirement's formula is a goal the run monitor and the
    template's consumers can evaluate: no Until, at most two temporal levels
    (the binding's own limit), every window closing within the episode, and no
    conjunct shaped like an invariant (Always from 0 over a state condition),
    which the monitor and the SMV translation would take for a safety property."""
    temporal = ("Always", "Eventually", "Until", "Globally")

    def atemporal(i):
        n = nodes[i]
        return n.kind not in temporal and all(atemporal(o) for o in n.operands)

    def horizon(i):
        n = nodes[i]
        inner = max((horizon(o) for o in n.operands), default=Decimal(0))
        if n.kind == "Until":
            raise ValueError(f"{name}: a #Completion requirement may not use STL::'until'")
        return inner + Decimal(n.upper) if n.kind in temporal else inner

    if horizon(root) > deadline:
        raise ValueError(f"{name}: its windows reach {horizon(root)} s, past episodeDeadlineSeconds ({deadline} s)")
    stack = [root]
    while stack:
        n = nodes[stack.pop()]
        if n.kind == "And":
            stack.extend(n.operands)
        elif n.kind == "Always" and Decimal(n.lower) == 0 and atemporal(n.operands[0]):
            raise ValueError(f"{name}: an STL::always from 0 over a state condition is a safety requirement; "
                             "state it as a #Prohibition")


def _statements(stmts):
    """Every statement in stmts, including those in if/else bodies."""
    for stmt in stmts or ():
        yield stmt
        if isinstance(stmt, IfStmt):
            yield from _statements(stmt.body)
            yield from _statements(stmt.else_body)
