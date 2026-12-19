#!/usr/bin/env python3
"""
SysML v2 Model Simulator

Parses a SysML v2 model file and simulates its behavior.
All simulation logic is derived from the model - no hardcoded domain knowledge.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Optional
import warnings
from contextvars import ContextVar

warnings.filterwarnings("ignore")

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

_RESOLVING_VALUES = ContextVar("clarity_resolving_values", default=frozenset())


class BoundExpression:
    """A live source binding, evaluated on the state at the time of the read."""

    def __init__(self, expression, context, ref_bindings, system):
        self.expression = expression
        self.context = context
        self.ref_bindings = ref_bindings
        self.system = system



class BindRef:
    """Marks a state entry as an alias for another state key."""
    __slots__ = ('target_key',)

    def __init__(self, target_key: str):
        self.target_key = target_key

    def __repr__(self) -> str:
        return f"→{self.target_key}"


def resolve_value(state: dict, key: str) -> Any:
    """Read a stored value or evaluate its live source binding."""
    seen = _RESOLVING_VALUES.get()
    identity = (id(state), key)
    if identity in seen:
        raise ValueError(f"cyclic source binding: {key}")
    token = _RESOLVING_VALUES.set(seen | {identity})
    try:
        value = state.get(key)
        if isinstance(value, BindRef):
            return resolve_value(state, value.target_key)
        if isinstance(value, BoundExpression):
            return ExpressionEvaluator(
                state, value.context, value.ref_bindings, value.system, strict=True
            ).evaluate(value.expression)
        return value
    finally:
        _RESOLVING_VALUES.reset(token)


def canonical_key(state: dict, key: str) -> str:
    """Follow the BindRef chain to the canonical (non-aliased) key."""
    seen: set = set()
    while isinstance(state.get(key), BindRef):
        if key in seen:
            return key  # cycle guard
        seen.add(key)
        key = state[key].target_key
    return key


import math

from sysml_parser import (
    PYSYSML2_AVAILABLE,
    Expr, LiteralExpr, RefExpr, BinaryExpr, TernaryExpr, UnaryExpr, CallExpr,
    ExpressionParser,
    Constraint, DerivedAttribute, StepAction, Parameter,
    AssignStmt, ItemDeclStmt, SendStmt, AcceptStmt, AttributeDeclStmt, IfStmt, PerformStmt,
    SubactionCallStmt, InputBindingStmt, ActionDef,
    Action, State, Transition, StateMachine, Flow, PartInstance, PartDef,
    SysMLParser,
)
from scan_clock import ScanClock, scan_guards, exact_expression


# =============================================================================
# Functions a model may call
# =============================================================================

# The primitive each resolvable function is bound to: imported standard
# library members by qualified name, and functions a model declares itself
# as #AnalyticFunction calc defs by name. Nothing else is callable.
LIBRARY_FUNCTIONS = {
    'RealFunctions::sqrt': math.sqrt,
    'TrigFunctions::pi': math.pi,
    'RealFunctions::abs': abs,
    'RealFunctions::max': max,
    'RealFunctions::min': min,
}
ANALYTIC_FUNCTIONS = {
    'exp': math.exp,
    # Encoder quantization to the nearest multiple of step.
    'quantize': lambda x, step: step*math.floor(x/step + 0.5),
}


def _contains_call(expr) -> bool:
    if isinstance(expr, CallExpr):
        return True
    if isinstance(expr, BinaryExpr):
        return _contains_call(expr.left) or _contains_call(expr.right)
    if isinstance(expr, UnaryExpr):
        return _contains_call(expr.operand)
    if isinstance(expr, TernaryExpr):
        return any(_contains_call(e) for e in (expr.condition, expr.true_expr, expr.false_expr))
    return False


def bind_functions(declared: dict[str, str]) -> dict[str, Any]:
    """Bind the functions a model imports or declares (parser.functions)."""
    bound = {}
    for name, source in declared.items():
        if source in LIBRARY_FUNCTIONS:
            bound[name] = LIBRARY_FUNCTIONS[source]
        elif source == '#AnalyticFunction':
            if name not in ANALYTIC_FUNCTIONS:
                raise ValueError(f"no primitive binding for #AnalyticFunction {name}")
            bound[name] = ANALYTIC_FUNCTIONS[name]
    return bound


# =============================================================================
# Expression Evaluator
# =============================================================================

class ExpressionEvaluator:
    """Evaluates parsed expressions against a state dictionary."""

    def __init__(self, state: dict[str, Any], context: str = "",
                 ref_bindings: dict[str, str] = None, system: str = "",
                 *, strict: bool = False, functions: Optional[dict[str, Any]] = None):
        self.strict = strict
        self.state = state
        self.context = context
        self.ref_bindings = ref_bindings or {}
        self.system = system
        self.functions = functions or {}

    def _call(self, expr: CallExpr) -> Any:
        """Call a function the model imports or declares; anything else is an error."""
        function = self.functions.get(expr.name)
        if not callable(function):
            raise ValueError(f"unresolved function {expr.name}(...): not imported or declared by the model")
        args = [self.evaluate(arg) for arg in expr.args]
        if any(type(arg) not in (int, float) for arg in args):
            raise ValueError(f"non-numeric argument to {expr.name}(...)")
        return function(*args)

    def _constant(self, path: list[str], value: Any) -> Any:
        """An unresolved plain name may be an imported constant, such as pi."""
        if value is None and len(path) == 1 and path[0] in self.functions:
            constant = self.functions[path[0]]
            if not callable(constant):
                return constant
        return value

    def evaluate(self, expr: Expr) -> Any:
        if self.strict:
            return self._evaluate_strict(expr)
        if isinstance(expr, LiteralExpr):
            return expr.value

        elif isinstance(expr, RefExpr):
            return self._constant(expr.path, self._resolve_ref(expr.path))

        elif isinstance(expr, CallExpr):
            return self._call(expr)

        elif isinstance(expr, BinaryExpr):
            if expr.op == 'implies':
                left = self.evaluate(expr.left)
                if not left:
                    return True
                return self.evaluate(expr.right)

            left = self.evaluate(expr.left)
            right = self.evaluate(expr.right)

            # Handle None values
            if left is None:
                left = 0.0 if expr.op in ['+', '-', '*', '/', '>=', '<=', '>', '<'] else False
            if right is None:
                right = 0.0 if expr.op in ['+', '-', '*', '/', '>=', '<=', '>', '<'] else False

            ops = {
                '+': lambda a, b: a + b,
                '-': lambda a, b: a - b,
                '*': lambda a, b: a * b,
                '/': lambda a, b: a / b if b != 0 else 0,
                '==': lambda a, b: a == b,
                '>=': lambda a, b: a >= b,
                '<=': lambda a, b: a <= b,
                '>': lambda a, b: a > b,
                '<': lambda a, b: a < b,
                'and': lambda a, b: a and b,
                'or': lambda a, b: a or b,
            }
            return ops[expr.op](left, right)

        elif isinstance(expr, TernaryExpr):
            cond = self.evaluate(expr.condition)
            return self.evaluate(expr.true_expr) if cond else self.evaluate(expr.false_expr)

        elif isinstance(expr, UnaryExpr):
            val = self.evaluate(expr.operand)
            if expr.op == 'not':
                return not val
            elif expr.op == '-':
                return -(val or 0)

        return None

    def _evaluate_strict(self, expr: Expr) -> Any:
        if isinstance(expr, LiteralExpr):
            return expr.value

        elif isinstance(expr, RefExpr):
            value = self._constant(expr.path, self._resolve_ref(expr.path))
            if self.strict and value is None:
                raise ValueError(f"unresolved requirement reference {'.'.join(expr.path)}")
            return value

        elif isinstance(expr, CallExpr):
            return self._call(expr)

        elif isinstance(expr, BinaryExpr):
            left = self.evaluate(expr.left)
            if expr.op in {"and", "or", "implies"}:
                if type(left) is not bool:
                    raise ValueError(f"non-Boolean left operand for {expr.op}")
                if expr.op == "and" and not left:
                    return False
                if expr.op == "or" and left:
                    return True
                if expr.op == "implies" and not left:
                    return True
                right = self.evaluate(expr.right)
                if type(right) is not bool:
                    raise ValueError(f"non-Boolean right operand for {expr.op}")
                return right
            right = self.evaluate(expr.right)
            if left is None or right is None:
                raise ValueError(f"undefined operand for {expr.op}")
            if expr.op != "==" and (type(left) not in (int, float) or type(right) not in (int, float)):
                raise ValueError(f"non-numeric operand for {expr.op}")
            if expr.op == "==" and (type(left) is bool) != (type(right) is bool):
                raise ValueError("incompatible Boolean/numeric equality")
            if expr.op == '/' and right == 0:
                raise ValueError("division by zero in source expression")
            ops = {
                '+': lambda a, b: a + b, '-': lambda a, b: a - b,
                '*': lambda a, b: a * b, '/': lambda a, b: a / b,
                '==': lambda a, b: a == b, '>=': lambda a, b: a >= b,
                '<=': lambda a, b: a <= b, '>': lambda a, b: a > b,
                '<': lambda a, b: a < b,
            }
            if expr.op not in ops:
                raise ValueError(f"unsupported source operator {expr.op}")
            return ops[expr.op](left, right)
        elif isinstance(expr, TernaryExpr):
            cond = self.evaluate(expr.condition)
            if type(cond) is not bool:
                raise ValueError("non-Boolean conditional guard")
            return self.evaluate(expr.true_expr) if cond else self.evaluate(expr.false_expr)
        elif isinstance(expr, UnaryExpr):
            val = self.evaluate(expr.operand)
            if expr.op == 'not' and type(val) is bool:
                return not val
            if expr.op == '-' and type(val) in (int, float):
                return -val
            raise ValueError(f"invalid operand for {expr.op}")
        raise ValueError(f"unsupported source expression {type(expr).__name__}")


    def _resolve_ref(self, path: list[str]) -> Any:
        """Resolve a reference path to a value in the state, following any BindRefs."""
        key = self._resolve_key(path)
        return None if key is None else resolve_value(self.state, key)

    def _resolve_key(self, path: list[str]) -> Optional[str]:
        """The state key a reference path names, or None."""
        original_path = list(path)
        dot_path = '.'.join(path)

        # Check if first element is a ref that needs to be resolved
        if len(path) >= 1 and self.ref_bindings and self.context:
            first = path[0]
            ref_key = f"{self.context}::{first}"
            if ref_key in self.ref_bindings:
                target = self.ref_bindings[ref_key]
                path = target.split('::') + list(path[1:])
                abs_key = '::'.join(path)
                if abs_key in self.state:
                    return abs_key

        # Try with context prefix and dot notation (for behavior.state patterns)
        if self.context:
            ctx_dot_key = f"{self.context}::{dot_path}"
            if ctx_dot_key in self.state:
                return ctx_dot_key

        # Try bare dot key
        if dot_path in self.state:
            return dot_path

        # Try as absolute path with :: separators
        abs_key = '::'.join(path)
        if abs_key in self.state:
            return abs_key

        # Try with context prefix and :: separators
        if self.context:
            full_key = f"{self.context}::" + '::'.join(original_path)
            if full_key in self.state:
                return full_key

        # Try with system prefix
        if self.system and len(original_path) >= 1:
            sys_key = f"{self.system}::" + '::'.join(original_path)
            if sys_key in self.state:
                return sys_key

        return None


# =============================================================================
# Compiled hold rates
# =============================================================================

class _NotCompiled(Exception):
    """An expression outside the subset compile_hold_rates translates."""


class HoldRateProgram:
    """The rate expressions of one nonlinear #ContinuousHold, translated once
    into a Python function of the held states.

    Each reference is resolved to its state key once, with the same rules as
    ExpressionEvaluator; each operation is the same Python operation, in the
    same order, so the rates are bit-identical to walking the expression
    trees. The translation is static: every operand type the strict
    evaluator checks at run time is checked here instead, and an expression
    whose types cannot be settled ahead is left to the tree walk."""

    def __init__(self, factory, constant_keys, constant_kinds):
        self.factory = factory
        self.constant_keys = constant_keys
        self.constant_kinds = constant_kinds

    def bind(self, state: dict):
        """The rates function for this hold, or None when a value read from
        the state no longer has the type the program was built for."""
        values = []
        for key, kind in zip(self.constant_keys, self.constant_kinds):
            value = state.get(key)
            if not (type(value) is bool if kind == 'bool' else type(value) in (int, float)):
                return None
            values.append(value)
        return self.factory(*values)


def compile_hold_rates(state, context, ref_bindings, system, functions,
                       keys, prior, group) -> Optional[HoldRateProgram]:
    """Translate a hold's rates: the prior assignments (derivative items the
    rates read), evaluated in order, then one rate per held state. Returns
    None when any expression falls outside the translated subset."""
    known = dict(state)
    resolver = ExpressionEvaluator(known, context, ref_bindings, system,
                                   strict=True, functions=functions)
    held = {k: f"x{i}" for i, k in enumerate(keys)}
    assigned: dict[str, tuple[str, str]] = {}
    constants: dict[str, tuple[str, str]] = {}
    namespace: dict[str, Any] = {}

    def literal(value):
        name = f"L{len(namespace)}"
        namespace[name] = value
        return name

    def kind_of(value):
        if type(value) is bool:
            return 'bool'
        if type(value) in (int, float):
            return 'num'
        raise _NotCompiled

    def gen(expr) -> tuple[str, str]:
        if isinstance(expr, LiteralExpr):
            return literal(expr.value), kind_of(expr.value)
        if isinstance(expr, RefExpr):
            key = resolver._resolve_key(expr.path)
            if key is None:
                constant = resolver._constant(expr.path, None)
                if constant is None:
                    raise _NotCompiled
                return literal(constant), kind_of(constant)
            key = canonical_key(known, key)
            if key in assigned:
                return assigned[key]
            if key in held:
                return held[key], 'num'
            if key not in constants:
                value = known.get(key)
                if isinstance(value, BoundExpression) or value is None:
                    raise _NotCompiled
                constants[key] = (f"c{len(constants)}", kind_of(value))
            return constants[key]
        if isinstance(expr, CallExpr):
            function = functions.get(expr.name)
            if not callable(function):
                raise _NotCompiled
            args = [gen(arg) for arg in expr.args]
            if any(kind != 'num' for _, kind in args):
                raise _NotCompiled
            return f"{literal(function)}({', '.join(code for code, _ in args)})", 'num'
        if isinstance(expr, BinaryExpr):
            (left, lk), (right, rk) = gen(expr.left), gen(expr.right)
            op = expr.op
            if op in ('and', 'or', 'implies'):
                if lk != 'bool' or rk != 'bool':
                    raise _NotCompiled
                if op == 'implies':
                    return f"({right} if {left} else True)", 'bool'
                return f"({left} {op} {right})", 'bool'
            if op == '==':
                if lk != rk:
                    raise _NotCompiled
                return f"({left} == {right})", 'bool'
            if lk != 'num' or rk != 'num':
                raise _NotCompiled
            if op in ('+', '-', '*', '/'):
                return f"({left} {op} {right})", 'num'
            if op in ('>=', '<=', '>', '<'):
                return f"({left} {op} {right})", 'bool'
            raise _NotCompiled
        if isinstance(expr, TernaryExpr):
            (cond, ck), (yes, yk), (no, nk) = (gen(expr.condition), gen(expr.true_expr),
                                               gen(expr.false_expr))
            if ck != 'bool' or yk != nk:
                raise _NotCompiled
            return f"({yes} if {cond} else {no})", yk
        if isinstance(expr, UnaryExpr):
            operand, kind = gen(expr.operand)
            if expr.op == 'not' and kind == 'bool':
                return f"(not {operand})", 'bool'
            if expr.op == '-' and kind == 'num':
                return f"(-{operand})", 'num'
        raise _NotCompiled

    try:
        lines = []
        for i, s in enumerate(prior):
            code, kind = gen(s.expr)
            lines.append(f"p{i} = {code}")
            target = canonical_key(known, f"{context}::" + "::".join(s.target))
            known.setdefault(target, 0.0)
            assigned[target] = (f"p{i}", kind)
        rates = [f"float({gen(s.expr)[0]})" for s in group]
    except _NotCompiled:
        return None
    names = [name for name, _ in constants.values()]
    body = "\n".join(f"            {line}" for line in lines)
    source = (f"def _make({', '.join(names)}):\n"
              f"    def _rates(x):\n"
              f"        try:\n"
              f"            {', '.join(held.values())}, = x\n"
              f"{body}\n"
              f"            return [{', '.join(rates)}]\n"
              f"        except ZeroDivisionError:\n"
              f"            raise ValueError('division by zero in source expression') from None\n"
              f"    return _rates\n")
    exec(compile(source, f"<hold rates {context}>", "exec"), namespace)
    return HoldRateProgram(namespace["_make"], list(constants),
                           [kind for _, kind in constants.values()])


# =============================================================================
# Constraint Solver
# =============================================================================

class ConstraintSolver:
    """Solves constraints by propagating values."""

    def __init__(self, state: dict[str, Any], system: str,
                 ref_bindings: dict[str, str] = None, flows: list = None,
                 instance_state_machines: dict = None):
        self.state = state
        self.system = system
        self.ref_bindings = ref_bindings or {}
        self.flows = flows or []
        self.instance_state_machines = instance_state_machines or {}
        self.constraints: list[Constraint] = []
        self.derived_attrs: list[DerivedAttribute] = []
        self.state_constraints: list[Constraint] = []
        self.assignment_constraints: list[Constraint] = []

    def add_constraint(self, constraint: Constraint):
        """Categorize and add a constraint."""
        if self._contains_implies(constraint.expression):
            self.state_constraints.append(constraint)
        else:
            self.assignment_constraints.append(constraint)
        self.constraints.append(constraint)

    def add_derived_attribute(self, attr: DerivedAttribute):
        self.derived_attrs.append(attr)

    def _contains_implies(self, expr: Expr) -> bool:
        if isinstance(expr, BinaryExpr):
            if expr.op == 'implies':
                return True
            return self._contains_implies(expr.left) or self._contains_implies(expr.right)
        return False

    def solve(self, current_sm_states: dict[str, str]):
        """Solve all constraints given current state machine states."""
        self._set_state_predicates(current_sm_states)

        # Keep source-derived sensor aliases live through each action cycle.
        for attr in self.derived_attrs:
            self.state[attr.qualified_name] = BoundExpression(
                attr.expression, attr.context, self.ref_bindings, self.system
            )

        # Solve state-based constraints (implies)
        for constraint in self.state_constraints:
            self._solve_implies_constraint(constraint)

        # Solve assignment constraints with flow propagation
        for _ in range(3):
            self._propagate_flows()
            for constraint in self.assignment_constraints:
                self._solve_assignment_constraint(constraint)

    def _set_state_predicates(self, current_sm_states: dict[str, str]):
        """Set boolean predicates for state machine states, one per instance."""
        # Clear all behavior predicates
        for key in list(self.state.keys()):
            if 'behavior.' in key:
                self.state[key] = False

        for inst_fqn, current_state in current_sm_states.items():
            sm = self.instance_state_machines.get(inst_fqn)
            if sm:
                # Per-instance predicates: {fqn}::behavior.{state}
                for state in sm.states:
                    self.state[f"{inst_fqn}::behavior.{state.name}"] = (state.name == current_state)
            # Global fallback for constraints that reference bare 'behavior.X'
            self.state[f"behavior.{current_state}"] = True

    def _solve_implies_constraint(self, constraint: Constraint):
        """Solve a constraint of form: condition implies assignments."""
        expr = constraint.expression

        # Handle conjunction of implies constraints: (A implies B) and (C implies D)
        if isinstance(expr, BinaryExpr) and expr.op == 'and':
            for sub_expr in (expr.left, expr.right):
                sub = Constraint(constraint.name, sub_expr, constraint.raw_text, constraint.context)
                self._solve_implies_constraint(sub)
            return

        if not isinstance(expr, BinaryExpr) or expr.op != 'implies':
            return

        evaluator = ExpressionEvaluator(self.state, constraint.context,
                                        self.ref_bindings, self.system)
        condition = evaluator.evaluate(expr.left)
        if not condition:
            return

        self._apply_assignments(expr.right, constraint.context)

    def _apply_assignments(self, expr: Expr, context: str):
        """Extract and apply assignments from an expression."""
        if isinstance(expr, BinaryExpr):
            if expr.op == 'and':
                self._apply_assignments(expr.left, context)
                self._apply_assignments(expr.right, context)
            elif expr.op == '==':
                if isinstance(expr.left, RefExpr):
                    evaluator = ExpressionEvaluator(self.state, context,
                                                    self.ref_bindings, self.system)
                    value = evaluator.evaluate(expr.right)
                    key = self._resolve_ref_to_key(expr.left.path, context)
                    if key:
                        self.state[canonical_key(self.state, key)] = value

    def _solve_assignment_constraint(self, constraint: Constraint):
        """Solve a constraint of form: ref == expr."""
        expr = constraint.expression
        if not isinstance(expr, BinaryExpr) or expr.op != '==':
            return

        evaluator = ExpressionEvaluator(self.state, constraint.context,
                                        self.ref_bindings, self.system)

        if isinstance(expr.left, RefExpr):
            value = evaluator.evaluate(expr.right)
            key = self._resolve_ref_to_key(expr.left.path, constraint.context)
            if key:
                self.state[canonical_key(self.state, key)] = value

    def _resolve_ref_to_key(self, path: list[str], context: str) -> Optional[str]:
        """Convert a reference path to a state key."""
        if len(path) >= 1 and self.ref_bindings and context:
            first = path[0]
            ref_key = f"{context}::{first}"
            if ref_key in self.ref_bindings:
                target = self.ref_bindings[ref_key]
                resolved_path = target.split('::') + path[1:]
                return '::'.join(resolved_path)

        if context:
            return f"{context}::" + '::'.join(path)
        return '::'.join(path)

    def _propagate_flows(self):
        """Propagate all port attribute values through flow connections."""
        for flow in self.flows:
            from_prefix = f"{self.system}::{flow.from_port.replace('.', '::')}::"
            to_prefix = f"{self.system}::{flow.to_port.replace('.', '::')}::"
            propagations = [
                (key, to_prefix + key[len(from_prefix):])
                for key in self.state
                if key.startswith(from_prefix)
            ]
            for from_key, to_key in propagations:
                from_val = resolve_value(self.state, from_key)
                if from_val is not None:
                    self.state[canonical_key(self.state, to_key)] = from_val


# =============================================================================
# Simulation Engine
# =============================================================================

class SimulationEngine:
    """Generic simulation engine driven by parsed SysML model."""

    def __init__(self, parser: SysMLParser):
        self.parser = parser
        # Functions the model imports or declares, bound to their primitives.
        self.functions = bind_functions(parser.functions)
        self.state: dict[str, Any] = {}
        self.current_sm_state: dict[str, str] = {}
        self.solver: Optional[ConstraintSolver] = None
        self.port_mailboxes: dict[str, list] = {}
        self.time = 0.0
        self.model = None  # Neural policy function: dict -> dict
        self.requirement_ledger = None
        self.dstl_monitor = None  # clarity_dstl.monitor.Monitor of the model's companion
        self.scan_clocks = {}
        self._scan_increments = {}
        self._scan_snapshots = {}
        self._scan_guards = {}

    def record_requirements(self, boundary, source=""):
        if self.requirement_ledger is not None:
            self.requirement_ledger.record(self, boundary, source)
        if self.dstl_monitor is not None and boundary in ("initialization", "cycle_end"):
            self.dstl_monitor.observe(self.dstl_values())

    def dstl_values(self) -> dict:
        """The companion's Signal values now: each source path read from the state;
        '<path>@holdMin/@holdMax' is the last hold's extreme (before any hold, the
        value itself)."""
        out = {}
        for ident, path in self.dstl_monitor.paths.items():
            base, _, suffix = path.partition("@")
            key = base.replace(".", "::")
            value = self.state.get(key + "@" + suffix) if suffix else None
            if value is None:
                value = resolve_value(self.state, canonical_key(self.state, key))
            if type(value) not in (int, float):
                raise ValueError(f"DSTL signal {path} has no numeric value")
            out[ident] = float(value)
        return out

    def initialize(self, overrides: dict[str, float] = None) -> None:
        overrides = overrides or {}

        # Initialize state from parameters
        for param in self.parser.parameters:
            key = param.qualified_name
            if param.cli_name in overrides:
                self.state[key] = overrides[param.cli_name]
            elif param.qualified_name in overrides:
                self.state[key] = overrides[param.qualified_name]
            else:
                self.state[key] = param.value

        # Initialize state machines — one entry per part instance
        for fqn, sm in self.parser.instance_state_machines.items():
            self.current_sm_state[fqn] = sm.initial_state

        # Initialize boolean and real attributes from part definitions
        for fqn, inst in self.parser.part_instances.items():
            part_def = self.parser.part_defs.get(inst.part_type)
            if part_def:
                for attr_name, attr_type in part_def.attributes.items():
                    key = f"{fqn}::{attr_name}"
                    if key not in self.state:
                        if attr_type == 'Boolean':
                            self.state[key] = False
                        elif attr_type == 'Real':
                            self.state[key] = 0.0

        # Initialize per-instance behavior state predicates
        for fqn, sm in self.parser.instance_state_machines.items():
            for s in sm.states:
                self.state[f"{fqn}::behavior.{s.name}"] = (s.name == sm.initial_state)

        # Populate BindRef entries for all bind statements
        for lhs_key, rhs_key in self.parser.parsed_bindings.items():
            self.state[lhs_key] = BindRef(rhs_key)

        # Pre-initialize transition do-action target keys so they exist for flow propagation
        for fqn, sm in self.parser.instance_state_machines.items():
            for trans in sm.transitions:
                if trans.do_action:
                    for stmt in trans.do_action:
                        if isinstance(stmt, AssignStmt):
                            key = f"{fqn}::" + "::".join(stmt.target)
                            if key not in self.state:
                                self.state[key] = 0.0

        # Create constraint solver
        self.solver = ConstraintSolver(self.state, self.parser.system_part,
                                       self.parser.ref_bindings, self.parser.flows,
                                       self.parser.instance_state_machines)
        for constraint in self.parser.parsed_constraints:
            if 'ScenarioConstraint' in getattr(constraint, 'metadata', []):
                continue
            self.solver.add_constraint(constraint)
        for attr in self.parser.derived_attributes:
            self.solver.add_derived_attribute(attr)

        for attr in self.parser.derived_attributes:
            self.state[attr.qualified_name] = BoundExpression(
                attr.expression, attr.context, self.parser.ref_bindings,
                self.parser.system_part,
            )

        # Install declared mutable starting values before any sensor/action.
        from parser_values import initialization_values
        pending = initialization_values(self.parser)
        for attr in pending:
            self.state.pop(attr.qualified_name, None)
        while pending:
            remaining = []
            for attr in pending:
                try:
                    value = ExpressionEvaluator(
                        self.state, attr.context, self.parser.ref_bindings,
                        self.parser.system_part, strict=True, functions=self.functions
                    ).evaluate(attr.expression)
                except ValueError as exc:
                    if "unresolved requirement reference" not in str(exc):
                        raise
                    remaining.append(attr)
                    continue
                self.state[attr.qualified_name] = value
            if len(remaining) == len(pending):
                raise ValueError("unresolved or cyclic initial values: " +
                                 ", ".join(a.qualified_name for a in remaining))
            pending = remaining

        # Initial constraint solving
        self.solver.solve(self.current_sm_state)

        for context, stmts in self.parser.step_action_bodies:
            evaluator = ExpressionEvaluator(self.state, context,
                                            self.parser.ref_bindings, self.parser.system_part, functions=self.functions)
            for spec in scan_guards(stmts):
                key = context + '::' + '::'.join(spec.current.path)
                clock = ScanClock(evaluator.evaluate(spec.current),
                                  evaluator.evaluate(spec.previous))
                self.scan_clocks[key] = clock
                self._scan_increments[(context, id(spec.increment))] = clock
                self._scan_snapshots[(context, id(spec.snapshot))] = clock
                self._scan_guards[(context, id(spec.guard))] = (clock, spec)

    def step(self, dt: float) -> None:
        if not self.parser.system_part:
            return

        # Process state machine transitions
        self._process_state_machines()

        # Solve constraints
        self.solver.solve(self.current_sm_state)

        # Execute step action bodies (assigns, sends, if/perform, accept)
        self.state['dt'] = dt
        for fqn, stmts in self.parser.step_action_bodies:
            self._execute_action_stmts(stmts, fqn)

        self.time += dt
        self.record_requirements("cycle_end")

    def _process_state_machine(self, inst_fqn: str) -> bool:
        """Try to fire one transition for the given instance. Returns True if fired."""
        sm = self.parser.instance_state_machines.get(inst_fqn)
        if not sm:
            return False
        current = self.current_sm_state.get(inst_fqn)

        for trans in sm.transitions:
            if trans.from_state != current:
                continue

            # Check trigger
            matched_item = None
            if trans.trigger:
                if trans.trigger_port:
                    # Item-based trigger: look in the port's mailbox
                    port_key = f"{inst_fqn}::{trans.trigger_port.replace('.', '::')}"
                    for item in self.port_mailboxes.get(port_key, []):
                        if self._is_subtype(item['type'], trans.trigger):
                            matched_item = item
                            break
                    if matched_item is None:
                        continue
                    # Expose trigger_var attributes in state for guard evaluation
                    if trans.trigger_var:
                        for attr_path, val in matched_item['attrs'].items():
                            state_key = (f"{inst_fqn}::{trans.trigger_var}::"
                                         f"{attr_path.replace('.', '::')}")
                            self.state[state_key] = val
                else:
                    # Legacy state-flag trigger
                    trigger_key = f"{inst_fqn}::{trans.trigger}"
                    if not self.state.get(trigger_key, False):
                        continue
                    self.state[trigger_key] = False

            # Check guard
            if trans.guard is not None:
                evaluator = ExpressionEvaluator(self.state, inst_fqn,
                                                self.parser.ref_bindings,
                                                self.parser.system_part, functions=self.functions)
                if not evaluator.evaluate(trans.guard):
                    continue

            # Execute do action
            if trans.do_action:
                self._execute_action_stmts(trans.do_action, inst_fqn)

            # Consume matched item from mailbox
            if matched_item is not None:
                port_key = f"{inst_fqn}::{trans.trigger_port.replace('.', '::')}"
                mailbox = self.port_mailboxes.get(port_key, [])
                if matched_item in mailbox:
                    mailbox.remove(matched_item)

            # Perform transition
            self.current_sm_state[inst_fqn] = trans.to_state
            return True
        return False

    def _process_state_machines(self) -> None:
        for inst_fqn in self.parser.instance_state_machines:
            self._process_state_machine(inst_fqn)

    def _is_subtype(self, type_name: str, expected_type: str) -> bool:
        """Return True if type_name is expected_type or descends from it via :>."""
        t: Optional[str] = type_name
        while t is not None:
            if t == expected_type:
                return True
            t = self.parser.item_type_parents.get(t)
        return False

    def _find_connected_port(self, port_key: str) -> Optional[str]:
        """Return the port key connected to port_key via a connect statement.

        Handles sub-ports: if port_key is system::controller::volumeSensor1Port::req
        and a connect maps controller.volumeSensor1Port <-> volumeSensor1.modbusPort,
        returns system::volumeSensor1::modbusPort::req (suffix transferred).
        """
        system = self.parser.system_part
        for from_port, to_port in self.parser.connects:
            from_key = f"{system}::{from_port.replace('.', '::')}"
            to_key = f"{system}::{to_port.replace('.', '::')}"
            if port_key == from_key:
                return to_key
            if port_key == to_key:
                return from_key
            # Check if port_key is a sub-port of either side
            if port_key.startswith(from_key + "::"):
                suffix = port_key[len(from_key):]
                return to_key + suffix
            if port_key.startswith(to_key + "::"):
                suffix = port_key[len(to_key):]
                return from_key + suffix
        return None

    def _send_item(self, type_name: str, attrs: dict,
                   sender_fqn: str, port_name: str) -> Optional[str]:
        """Deliver an item to the port connected to sender_fqn::port_name.

        Single-slot-per-type: a new item replaces any existing item of the same
        type in the destination mailbox, so the consumer always sees the latest value.
        Returns the destination port key (so caller can trigger recipient SM), or None.
        """
        sender_port_key = f"{sender_fqn}::{port_name.replace('.', '::')}"
        dest_port_key = self._find_connected_port(sender_port_key)
        if dest_port_key:
            mailbox = self.port_mailboxes.setdefault(dest_port_key, [])
            new_item = {'type': type_name, 'attrs': attrs}
            for i, existing in enumerate(mailbox):
                if existing['type'] == type_name:
                    mailbox[i] = new_item
                    return dest_port_key
            mailbox.append(new_item)
            return dest_port_key
        return None

    def _find_action(self, context: str, action_name: str):
        """Look up a named action from the part def of the given context."""
        inst = self.parser.part_instances.get(context)
        if not inst:
            return None
        pdef = self.parser.part_defs.get(inst.part_type)
        if not pdef:
            return None
        for action in pdef.actions:
            if action.name == action_name:
                return action
        return None

    def _find_action_def(self, context: str, type_name: str) -> Optional[ActionDef]:
        """Look up an ActionDef by type name from the part def of the given context."""
        inst = self.parser.part_instances.get(context)
        if not inst:
            return None
        pdef = self.parser.part_defs.get(inst.part_type)
        if not pdef:
            return None
        for ad in pdef.action_defs:
            if ad.name == type_name:
                return ad
        return None

    def execute_part_step(self, context: str, dt: float) -> None:
        """Run one part's own step action, alone: no state machines, no other parts."""
        bodies = [stmts for fqn, stmts in self.parser.step_action_bodies if fqn == context]
        if len(bodies) != 1:
            raise ValueError(f"{context} has no single step action")
        self.state['dt'] = dt
        self._execute_action_stmts(bodies[0], context)

    def _execute_action_stmts(self, stmts: list, context: str, local_items: dict = None) -> None:
        """Evaluate and apply a list of ActionStmt nodes in the given part context."""
        # Use passed-in locals (for recursive calls) or create fresh
        if local_items is None:
            local_items = {}

        # Collect local item declarations first
        for stmt in stmts:
            if isinstance(stmt, ItemDeclStmt):
                local_items[stmt.name] = {'type': stmt.type_name, 'attrs': {}}

        evaluator = ExpressionEvaluator(self.state, context,
                                        self.parser.ref_bindings,
                                        self.parser.system_part, functions=self.functions)
        held = set()
        for index, stmt in enumerate(stmts):
            if id(stmt) in held:
                continue
            if isinstance(stmt, AssignStmt) and 'ContinuousHold' in stmt.metadata:
                group = [stmt]
                for later in stmts[index+1:]:
                    if not (isinstance(later, AssignStmt) and 'ContinuousHold' in later.metadata):
                        break
                    group.append(later)
                    held.add(id(later))
                self._advance_continuous_hold(group, stmts[:index], context)
                continue
            if isinstance(stmt, AssignStmt):
                if local_items and stmt.target[0] in local_items:
                    # Local item attribute — track in item dict and expose in state
                    attr_key = '.'.join(stmt.target[1:])
                    value = evaluator.evaluate(stmt.expr)
                    if value is not None:
                        local_items[stmt.target[0]]['attrs'][attr_key] = value
                        state_key = f"{context}::" + "::".join(stmt.target)
                        self.state[state_key] = value
                else:
                    key = f"{context}::" + "::".join(stmt.target)
                    # A write through a reference part (plant.x with
                    # bind controller.plant = plant) writes the part itself.
                    alias = self.parser.ref_bindings.get(f"{context}::{stmt.target[0]}")
                    if alias is not None and len(stmt.target) > 1:
                        key = alias + "::" + "::".join(stmt.target[1:])
                    value = evaluator.evaluate(stmt.expr)
                    if value is not None:
                        ckey = canonical_key(self.state, key)
                        cap = self._capacity_for(ckey)
                        if cap is not None:
                            value = min(cap, value)
                        clock = self._scan_increments.get((context, id(stmt)))
                        if clock is not None:
                            clock.advance(self.state[ckey], self.state['dt'], value)
                        clock = self._scan_snapshots.get((context, id(stmt)))
                        if clock is not None:
                            clock.snapshot(value)
                        self.state[ckey] = value
            elif isinstance(stmt, SendStmt):
                if stmt.item_name in local_items:
                    item = local_items[stmt.item_name]
                    dest = self._send_item(item['type'], item['attrs'], context, stmt.port)
                    # Trigger recipient SM so it can process the message immediately
                    if dest:
                        # dest is like "system::volumeSensor1::modbusPort::req"
                        # extract the instance FQN (everything before the port path)
                        for inst_fqn in self.parser.instance_state_machines:
                            if dest.startswith(inst_fqn + "::"):
                                self._process_state_machine(inst_fqn)
                                break
            elif isinstance(stmt, IfStmt):
                scan = self._scan_guards.get((context, id(stmt)))
                if scan is None:
                    cond_val = evaluator.evaluate(stmt.condition)
                else:
                    clock, spec = scan
                    cond_val = clock.due(
                        evaluator.evaluate(spec.current), evaluator.evaluate(spec.previous),
                        exact_expression(stmt.condition.right, evaluator.evaluate),
                        evaluator.evaluate(stmt.condition.right))
                if cond_val:
                    self._execute_action_stmts(stmt.body, context, local_items)
                elif stmt.else_body:
                    self._execute_action_stmts(stmt.else_body, context, local_items)
            elif isinstance(stmt, PerformStmt):
                action = self._find_action(context, stmt.action_name)
                if action:
                    self._execute_action_stmts(action.body, context, local_items)
            elif isinstance(stmt, AcceptStmt):
                port_key = f"{context}::{stmt.port.replace('.', '::')}"
                mailbox = self.port_mailboxes.get(port_key, [])
                # If no mailbox at the full path, try the parent port
                # (e.g., thermometerPort.reading -> thermometerPort)
                if not mailbox and '::' in port_key:
                    parent_key = port_key.rsplit('::', 1)[0]
                    mailbox = self.port_mailboxes.get(parent_key, [])
                for i, item in enumerate(mailbox):
                    if self._is_subtype(item['type'], stmt.type_name):
                        if stmt.var_name:
                            local_items[stmt.var_name] = item
                            # Expose item attrs in state so expressions can resolve them
                            for attr_path, val in item.get('attrs', {}).items():
                                state_key = f"{context}::{stmt.var_name}::{attr_path.replace('.', '::')}"
                                self.state[state_key] = val
                        mailbox.pop(i)
                        break
            elif isinstance(stmt, AttributeDeclStmt):
                if stmt.init_expr:
                    value = evaluator.evaluate(stmt.init_expr)
                    if value is not None:
                        self.state[f"{context}::{stmt.name}"] = value
            elif isinstance(stmt, SubactionCallStmt):
                action_def = self._find_action_def(context, stmt.type_name)
                if action_def and 'Neural' in action_def.metadata:
                    # Collect input bindings into a dict
                    inputs = {}
                    for binding in stmt.bindings:
                        if isinstance(binding, InputBindingStmt):
                            inputs[binding.name] = evaluator.evaluate(binding.expr)
                    # Call the neural model
                    if self.model is not None:
                        outputs = self.model(inputs)
                    else:
                        outputs = {}
                    # Store outputs in state so policyCall.X references resolve
                    for key, value in outputs.items():
                        self.state[f"{context}::{stmt.name}::{key}"] = value

    def _execute_step_sends(self, dt: float) -> None:
        """Send items produced by step action bodies (e.g. thermometer reading)."""
        self.state['dt'] = dt
        for fqn, stmts in self.parser.step_action_bodies:
            # Only process bodies that actually declare and send items
            local_items: dict[str, dict] = {}
            for stmt in stmts:
                if isinstance(stmt, ItemDeclStmt):
                    local_items[stmt.name] = {'type': stmt.type_name, 'attrs': {}}
            if not local_items:
                continue
            evaluator = ExpressionEvaluator(self.state, fqn,
                                            self.parser.ref_bindings,
                                            self.parser.system_part, functions=self.functions)
            for stmt in stmts:
                if isinstance(stmt, AssignStmt) and stmt.target[0] in local_items:
                    attr_key = '.'.join(stmt.target[1:])
                    value = evaluator.evaluate(stmt.expr)
                    if value is not None:
                        local_items[stmt.target[0]]['attrs'][attr_key] = value
                elif isinstance(stmt, SendStmt) and stmt.item_name in local_items:
                    item = local_items[stmt.item_name]
                    self._send_item(item['type'], item['attrs'], fqn, stmt.port)

    def _capacity_for(self, target_key: str) -> Optional[float]:
        """Find the capacity bound for a step-action target variable."""
        part_key = target_key.rsplit('::', 1)[0]
        cap_key = f"{part_key}::capacity"
        for param in self.parser.parameters:
            if param.qualified_name == cap_key:
                return param.value
        return None

    def _integrate_continuous_hold(self, keys, x0, rates, context) -> None:
        """Solve a nonlinear hold numerically: classical fourth-order Runge-Kutta
        over the step, at the integrationStepSeconds the holding part declares.
        Every stage evaluates the model's own rate expressions."""
        dt = float(self.state['dt'])
        step = resolve_value(self.state, f"{context}::integrationStepSeconds")
        if type(step) not in (int, float) or step <= 0:
            raise ValueError(f"nonlinear #ContinuousHold in {context} needs a positive "
                             f"integrationStepSeconds attribute")
        count = round(dt / step)
        if count < 1 or abs(count * step - dt) > 1e-9 * dt:
            raise ValueError(f"{context} integrationStepSeconds must divide the {dt} s step")
        h = dt / count
        x = list(x0)
        low, high = list(x0), list(x0)
        for _ in range(count):
            k1 = rates(x)
            k2 = rates([xi + h/2*ki for xi, ki in zip(x, k1)])
            k3 = rates([xi + h/2*ki for xi, ki in zip(x, k2)])
            k4 = rates([xi + h*ki for xi, ki in zip(x, k3)])
            x = [xi + h/6*(a + 2*b + 2*c + d) for xi, a, b, c, d in zip(x, k1, k2, k3, k4)]
            low = [min(a, b) for a, b in zip(low, x)]; high = [max(a, b) for a, b in zip(high, x)]
        for key, value in zip(keys, x):
            self.state[key] = value
        self._record_hold_extrema(keys, low, high)

    def _record_hold_extrema(self, keys, low, high) -> None:
        """The lowest/highest sampled value of each held state over this hold."""
        for key, lo, hi in zip(keys, low, high):
            self.state[key + '@holdMin'] = lo
            self.state[key + '@holdMax'] = hi

    def _advance_continuous_hold(self, group, earlier, context) -> None:
        """Consecutive #ContinuousHold assignments give the time derivatives
        of their targets, with every other value held over the step. Affine
        rates Ax+b advance by the exact solution x(t+dt) = e^(A dt) x(t) +
        (integral_0^dt e^(A s) ds) b; any other rates are solved numerically
        (see _integrate_continuous_hold)."""
        from fractions import Fraction
        from clarity.continuous_hold import float_held_input_matrices
        keys = [canonical_key(self.state, f"{context}::" + "::".join(s.target)) for s in group]
        # The rates may read values assigned earlier in this step, such as a
        # derivative item computed from the current state.
        prior = [s for s in earlier if isinstance(s, AssignStmt)]

        def rates(values, strict=False):
            trial = dict(self.state)
            trial.update(zip(keys, values))
            evaluator = ExpressionEvaluator(trial, context, self.parser.ref_bindings,
                                            self.parser.system_part, strict=strict,
                                            functions=self.functions)
            for s in prior:
                value = evaluator.evaluate(s.expr)
                if value is not None:
                    trial[canonical_key(trial, f"{context}::" + "::".join(s.target))] = value
            return [float(evaluator.evaluate(s.expr)) for s in group]

        def strict_rates():
            # The translated rates when every expression is in the compiled
            # subset; otherwise walk the expression trees at each stage.
            programs = self.__dict__.setdefault('_hold_rate_programs', {})
            signature = (context, tuple(keys), len(self.state))
            if signature not in programs:
                programs[signature] = compile_hold_rates(
                    self.state, context, self.parser.ref_bindings, self.parser.system_part,
                    self.functions, keys, prior, group)
            program = programs[signature]
            bound = program.bind(self.state) if program is not None else None
            return bound if bound is not None else (lambda x: rates(x, strict=True))

        n = len(keys)
        x0 = [float(self.state[k]) for k in keys]
        if any(_contains_call(s.expr) for s in [*group, *prior]):
            self._integrate_continuous_hold(keys, x0, strict_rates(), context)
            return
        # A depends only on the part's parameters (attributes no step assigns);
        # derive and check it once per parameter values.
        parameters = self.__dict__.setdefault('_continuous_hold_parameters', {})
        if context not in parameters:
            assigned = {canonical_key(self.state, sa.target_key) for sa in self.parser.step_actions}
            parameters[context] = tuple(
                p.qualified_name for p in self.parser.parameters
                if p.qualified_name.startswith(context+'::')
                and canonical_key(self.state, p.qualified_name) not in assigned)
        signature = (context, tuple(keys), float(self.state['dt']),
                     tuple(self.state.get(k) for k in parameters[context]))
        cache = self.__dict__.setdefault('_continuous_hold_cache', {})
        if signature not in cache:
            b = rates([0.0]*n)
            columns = [[r-c for r, c in zip(rates([float(i == j) for i in range(n)]), b)] for j in range(n)]
            A = tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))
            affine = True
            for probe in ([1.0]*n, [float(j % 3)-1.0 for j in range(n)]):
                linear = [b[i]+sum(A[i][j]*probe[j] for j in range(n)) for i in range(n)]
                if any(abs(r-v) > 1e-9*max(1.0, abs(r)) for r, v in zip(rates(probe), linear)):
                    affine = False
            dt_q = Fraction(repr(float(self.state['dt'])))
            cache[signature] = ((A,)+float_held_input_matrices(A, dt_q)
                                +(tuple(float_held_input_matrices(A, dt_q*j/8) for j in range(1, 8)),)
                                if affine else None)
        if cache[signature] is None:
            self._integrate_continuous_hold(keys, x0, strict_rates(), context)
            return
        A, phi, psi, inner = cache[signature]
        # Rates at the current state were just computed by this step's earlier
        # assignments; the held part is b = rates - A x.
        evaluator = ExpressionEvaluator(self.state, context, self.parser.ref_bindings,
                                        self.parser.system_part, functions=self.functions)
        current = [float(evaluator.evaluate(s.expr)) for s in group]
        b = [current[i]-sum(A[i][j]*x0[j] for j in range(n)) for i in range(n)]
        low, high = list(x0), list(x0)
        for phi_t, psi_t in inner:
            point = [sum(phi_t[i][j]*x0[j] for j in range(n)) + sum(psi_t[i][j]*b[j] for j in range(n))
                     for i in range(n)]
            low = [min(a, c) for a, c in zip(low, point)]; high = [max(a, c) for a, c in zip(high, point)]
        for i, key in enumerate(keys):
            self.state[key] = (sum(phi[i][j]*x0[j] for j in range(n)) +
                               sum(psi[i][j]*b[j] for j in range(n)))
        x1 = [self.state[key] for key in keys]
        self._record_hold_extrema(keys, [min(a, c) for a, c in zip(low, x1)], [max(a, c) for a, c in zip(high, x1)])

    def _apply_step_actions(self, dt: float) -> None:
        """Evaluate and apply all owned step actions for one timestep."""
        self.state['dt'] = dt
        for sa in self.parser.step_actions:
            evaluator = ExpressionEvaluator(self.state, sa.context,
                                            self.parser.ref_bindings,
                                            self.parser.system_part, functions=self.functions)
            new_value = evaluator.evaluate(sa.expression)
            if new_value is not None:
                cap = self._capacity_for(sa.target_key)
                if cap is not None:
                    new_value = min(cap, new_value)
                self.state[canonical_key(self.state, sa.target_key)] = new_value

    def get_status(self) -> dict:
        # Report the controller's state; fall back to any instance
        ctrl = self.parser.controller_part
        if ctrl and ctrl in self.current_sm_state:
            sm_state = self.current_sm_state[ctrl]
        elif self.current_sm_state:
            sm_state = next(iter(self.current_sm_state.values()))
        else:
            sm_state = "unknown"

        # Collect state variables - those updated by step actions
        state_vars = {}
        for sa in self.parser.step_actions:
            key = sa.target_key
            if key in self.state:
                # Create a short display name from the key
                parts = key.split('::')
                if len(parts) >= 2:
                    display_name = f"{parts[-2]}.{parts[-1]}"
                else:
                    display_name = parts[-1]
                state_vars[display_name] = self.state[key]

        # Find flow rate from any port
        flow_rate = 0.0
        for key, val in self.state.items():
            if '::flowRate' in key and val:
                flow_rate = val
                break

        return {
            "time": self.time,
            "state": sm_state,
            "state_vars": state_vars,
            "flow_rate": flow_rate,
        }

    def requirement_statuses(self) -> dict[str, dict]:
        """Evaluate all parsed requirements against the current state.

        Returns a dict mapping requirement names to:
            {"kind": str or None, "status": bool}
        where kind is the first metadata annotation (e.g. "Obligation",
        "Prohibition") or None, and status is True when the requirement holds.
        """
        from sysml_parser import is_temporal
        result = {}
        for req in self.parser.parsed_requirements:
            if is_temporal(req.expression):
                continue        # judged over time by the DSTL monitor, not per state
            evaluator = ExpressionEvaluator(
                self.state, req.context,
                self.parser.ref_bindings, self.parser.system_part, functions=self.functions)
            try:
                status = bool(evaluator.evaluate(req.expression))
            except Exception:
                status = False
            kind = req.metadata[0] if req.metadata else None
            result[req.name] = {"kind": kind, "status": status}
        return result

    def issue_command(self, command: str) -> None:
        ctrl = self.parser.controller_part
        key = f"{ctrl}::{command}" if ctrl else command
        self.state[key] = True


# =============================================================================
# CLI and Main
# =============================================================================

def load_config(config_path: Path) -> dict:
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML required for config files.")
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def build_argument_parser(parser: SysMLParser) -> argparse.ArgumentParser:
    argparser = argparse.ArgumentParser(
        description="Simulate SysML model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    argparser.add_argument("-m", "--model-file", default="model.sysml",
                          help="Path to SysML model file (default: model.sysml)")
    argparser.add_argument("-c", "--config", type=Path,
                          help="Path to YAML configuration file")
    argparser.add_argument("-t", "--timestep", type=float, default=0.1,
                          help="Simulation timestep in seconds (default: 0.1)")
    argparser.add_argument("-d", "--duration", type=float, default=20.0,
                          help="Simulation duration in seconds (default: 20.0)")
    argparser.add_argument("-o", "--output-interval", type=float, default=1.0,
                          help="Output interval in seconds (default: 1.0)")
    argparser.add_argument("-s", "--initial-state",
                          help="Initial state machine state")
    argparser.add_argument("-q", "--quiet", action="store_true",
                          help="Suppress step-by-step output")
    argparser.add_argument("--list-parameters", action="store_true",
                          help="List all configurable parameters and exit")

    param_group = argparser.add_argument_group("Model Parameters")
    for param in parser.parameters:
        param_group.add_argument(
            f"--{param.cli_name}", type=float, metavar="VALUE",
            help=f"{param.qualified_name} (default: {param.value})"
        )

    return argparser


def run_simulation(engine: SimulationEngine, parser: SysMLParser,
                   timestep: float, duration: float,
                   output_interval: float, quiet: bool) -> list[dict]:
    history = []
    steps = int(duration / timestep)
    output_steps = max(1, int(output_interval / timestep))

    # Issue first trigger from state machine (to start the simulation)
    triggers = parser.get_triggers()
    if triggers:
        engine.issue_command(triggers[0])

    for step in range(steps + 1):
        if step % output_steps == 0:
            status = engine.get_status()
            history.append(status)

            if not quiet:
                vars_str = " | ".join(f"{k}={v:7.1f}" for k, v in status['state_vars'].items())
                print(
                    f"t={status['time']:6.1f}s | "
                    f"state={status['state']:8s} | "
                    f"{vars_str} | "
                    f"flow={status['flow_rate']:5.1f}"
                )

        if step < steps:
            engine.step(timestep)

    return history


def main() -> int:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("-m", "--model-file", default=None)
    pre_parser.add_argument("-c", "--config", type=Path)
    pre_parser.add_argument("--list-parameters", action="store_true")
    pre_args, remaining = pre_parser.parse_known_args()

    model_path = pre_args.model_file
    if model_path is None:
        for arg in remaining:
            if not arg.startswith('-') and (arg.endswith('.sysml') or Path(arg).exists()):
                model_path = arg
                break
        if model_path is None:
            model_path = "model.sysml"

    if not Path(model_path).exists():
        print(f"Error: Model file not found: {model_path}", file=sys.stderr)
        return 1

    try:
        parser = SysMLParser(model_path)
        parser.parse()
    except Exception as e:
        print(f"Error parsing model: {e}", file=sys.stderr)
        return 1

    argparser = build_argument_parser(parser)
    args = argparser.parse_args()

    if args.list_parameters:
        print("Configurable parameters:\n")
        for param in parser.parameters:
            print(f"  --{param.cli_name}")
            print(f"      {param.qualified_name}")
            print(f"      Default: {param.value}\n")
        return 0

    config = {}
    if args.config:
        if not args.config.exists():
            print(f"Error: Config file not found: {args.config}", file=sys.stderr)
            return 1
        config = load_config(args.config)

    overrides = {}
    for key, value in config.items():
        if key not in ('timestep', 'duration', 'output_interval', 'initial_state'):
            overrides[key] = value

    for param in parser.parameters:
        cli_value = getattr(args, param.cli_name.replace('-', '_'), None)
        if cli_value is not None:
            overrides[param.cli_name] = cli_value

    engine = SimulationEngine(parser)
    engine.initialize(overrides)

    if args.initial_state:
        valid = {s.name for sm in parser.state_machines for s in sm.states}
        if args.initial_state not in valid:
            print(f"Error: Invalid state '{args.initial_state}'. Valid: {sorted(valid)}", file=sys.stderr)
            return 1
        for fqn, sm in parser.instance_state_machines.items():
            if args.initial_state in [s.name for s in sm.states]:
                engine.current_sm_state[fqn] = args.initial_state
        engine.solver.solve(engine.current_sm_state)

    timestep = config.get('timestep', args.timestep)
    duration = config.get('duration', args.duration)
    output_interval = config.get('output_interval', args.output_interval)

    if not args.quiet:
        print("=" * 70)
        print(f"SysML Model Simulation: {model_path}")
        print("=" * 70)
        print(f"System: {parser.system_part}")
        print(f"Controller: {parser.controller_part}")
        print(f"State machines: {[sm.name for sm in parser.state_machines]}")
        ctrl = parser.controller_part
        init_state = (engine.current_sm_state.get(ctrl)
                      if ctrl else next(iter(engine.current_sm_state.values()), 'N/A'))
        print(f"Initial state: {init_state}")
        print(f"\nStep actions: {len(parser.step_actions)}")
        for sa in parser.step_actions:
            print(f"  {sa.action_name}({sa.target_key}) := ...")
        print(f"\nParameters:")
        for param in parser.parameters:
            value = engine.state.get(param.qualified_name, param.value)
            print(f"  {param.qualified_name}: {value}")
        print(f"\nTimestep: {timestep}s, Duration: {duration}s")
        print("=" * 70 + "\n")

    run_simulation(engine, parser, timestep, duration, output_interval, args.quiet)

    if not args.quiet:
        print("\n" + "=" * 70)
        print("Simulation complete")
        print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
