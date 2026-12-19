#!/usr/bin/env python3
"""
SysML v2 → nuXmv SMV Translator

Translates a SysML v2 model (in the format used by this project) into an
SMV model suitable for verification with nuXmv.

Translation strategy:
  - State machine          → enum VAR + next() case expression
  - Step-action variables  → VAR (real or bounded integer) + Euler next()
  - Do-action variables    → VAR (real or bounded integer) + next() case expression
  - Controlled booleans    → boolean VAR + next() derived from state machine
  - Command triggers       → boolean IVAR (nondeterministic inputs)
  - Trigger-var attributes → real IVAR (Phase 1; promoted to DEFINE in Phase 3)
  - Parameters/constants   → DEFINE
  - Derived attributes     → DEFINE
  - Flow constraints       → DEFINE (computed flow rates)
  - Flow connections       → DEFINE (port-to-port propagation)
  - Bind statements        → DEFINE (port attribute aliases)

Integer step-action targets use bounded integer arithmetic with Euler
integration and clamping; real targets use nuXmv native real arithmetic
without clamping.  dt = 1 time unit per step.

Requirements go through the STL IR (the DSTL companion): the generic SysML
binding (tools/dstl, clarity_dstl.bindings.sysml) builds the IR from the
model, the IR is written (--ir) and parsed back, and clarity_dstl.smv
translates the parsed IR into every requirement property: the #Prohibition
and #Obligation requirements, each over the hold envelopes where it compares
a held state, and the #NeuralRequirement hold bounds. The extractor's own
direct translation of each requirement is kept only as a check: one more
obligation per property, the IR property equivalent to the direct one.
A requirement written with the STL operators (STL::always, STL::eventually,
STL::'until') has no direct translation: its property comes from the IR alone,
through observer registers the extractor adds to the model (clarity_dstl.smv,
SMVTranslation.observer), which record the past and constrain nothing.
"""

import argparse
from dataclasses import replace
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dstl" / "src"))

from sysml_parser import (
    ExpressionParser,
    Expr, LiteralExpr, RefExpr, BinaryExpr, TernaryExpr, UnaryExpr, CallExpr,
    AssignStmt, ItemDeclStmt, SendStmt, AcceptStmt, AttributeDeclStmt, IfStmt, PerformStmt,
    SubactionCallStmt, InputBindingStmt,
    Action,
    Constraint, Requirement, DerivedAttribute, StepAction, Parameter,
    State, Transition, StateMachine, Flow, PartInstance, PartDef,
    SysMLParser,
)
from scan_clock import scan_guards, after_increment


# =============================================================================
# Expression → SMV string translator
# =============================================================================

def expr_to_smv(expr: Expr, context: str, system: str,
                ref_bindings: dict[str, str],
                state_var: str = "controller_state", *,
                preserve_real_literals: bool = False) -> str:
    """Recursively translate an expression AST node to SMV syntax."""

    def smv_name(key: str) -> str:
        parts = key.split("::")
        if parts and parts[0] == system:
            parts = parts[1:]
        return "_".join(parts)

    def resolve_ref(path: list[str]) -> str:
        # behavior.stateName → state variable comparison
        if len(path) == 2 and path[0] == "behavior":
            return f"{state_var} = {path[1]}"
        # dt is the global timestep constant
        if len(path) == 1 and path[0] == "dt":
            return "dt"
        # Follow ref binding if available
        if context and ref_bindings:
            ref_key = f"{context}::{path[0]}"
            if ref_key in ref_bindings:
                target = ref_bindings[ref_key]
                full = target + "::" + "::".join(path[1:]) if len(path) > 1 else target
                return smv_name(full)

        # Context-qualified path
        if context:
            return smv_name(context + "::" + "::".join(path))
        return smv_name("::".join(path))

    def trans(e: Expr) -> str:
        if isinstance(e, LiteralExpr):
            v = e.value
            if isinstance(v, bool):
                return "TRUE" if v else "FALSE"
            if isinstance(v, float) and v == int(v) and not preserve_real_literals:
                return str(int(v))
            return str(v)

        elif isinstance(e, RefExpr):
            return resolve_ref(e.path)

        elif isinstance(e, BinaryExpr):
            op_map = {
                "+": "+", "-": "-", "*": "*", "/": "/",
                "==": "=", ">=": ">=", "<=": "<=", ">": ">", "<": "<",
                "and": "&", "or": "|", "implies": "->",
            }
            L = trans(e.left)
            R = trans(e.right)
            op = op_map.get(e.op, e.op)
            return f"({L} {op} {R})"

        elif isinstance(e, TernaryExpr):
            C = trans(e.condition)
            T = trans(e.true_expr)
            F = trans(e.false_expr)
            return f"(case {C} : {T}; TRUE : {F}; esac)"

        elif isinstance(e, UnaryExpr):
            V = trans(e.operand)
            if e.op == "not":
                return f"(!{V})"
            elif e.op == "-":
                return f"(-{V})"

        elif isinstance(e, CallExpr):
            if e.name == "quantize" and len(e.args) == 2:
                # #AnalyticFunction quantize(x, step): nearest multiple of step,
                # exactly as simulated (nuXmv floor on reals).
                X, S = trans(e.args[0]), trans(e.args[1])
                return f"({S} * floor({X} / {S} + 0.5))"
            raise ValueError(f"no SMV translation for the function call {e.name}(...)")

        return "TRUE"

    return trans(expr)


# =============================================================================
# SMV Generator
# =============================================================================

def _plain_decimal(value) -> str:
    """A number as SMV text, never in exponent notation (5e-05 -> 0.00005)."""
    text = str(value)
    if 'e' not in text.lower():
        return text
    from decimal import Decimal
    return format(Decimal(text), 'f')


def _contains_implies(expr: Expr) -> bool:
    if isinstance(expr, BinaryExpr):
        return expr.op == "implies" or _contains_implies(expr.left) or _contains_implies(expr.right)
    return False


def _find_neural_call(stmts: list, type_name: str) -> Optional[SubactionCallStmt]:
    """Recursively find a SubactionCallStmt invoking the named #Neural action def."""
    for s in stmts:
        if isinstance(s, SubactionCallStmt) and s.type_name == type_name:
            return s
        if isinstance(s, IfStmt):
            r = _find_neural_call(s.body, type_name) or _find_neural_call(s.else_body, type_name)
            if r:
                return r
    return None


def _shown_source(path) -> str:
    """The SysML file for the model's header: relative to the repository (no machine folders)."""
    source, root = Path(path).resolve(), Path(__file__).resolve().parents[1]
    return str(source.relative_to(root)) if source.is_relative_to(root) else source.name


class SMVGenerator:
    """Generates a nuXmv SMV model from a parsed SysML model."""

    def __init__(self, parser: SysMLParser, *, dt: str = "1", max_int: int = 2147483647,
                 ir_path: Optional[Path] = None):
        if any('PhaseCircuitIntegration' in action.metadata
               for part in parser.part_defs.values()
               for action in part.action_defs):
            raise ValueError(
                'SMV translation does not implement PhaseCircuitIntegration; '
                'refusing to omit the motor circuit dynamics.')
        self.parser = parser
        # A time step such as 5e-05 is written as the plain decimal 0.00005.
        self._dt = _plain_decimal(dt)
        self._dt_is_real = '.' in self._dt
        self._max_int = max_int
        self._ir_path = Path(ir_path) if ir_path is not None else None
        self.ir = None                               # the parsed STL IR (FormulaSpec)
        self.ir_records: list[dict] = []             # per property: IR and direct translations
        self._observer_var: list[str] = []           # registers of the temporal requirements
        self._observer_assign: list[str] = []
        self.system = parser.system_part
        self.ref_bindings = parser.ref_bindings

        # Per-instance state machines: fqn → SM
        self._sm_instances: dict[str, StateMachine] = dict(parser.instance_state_machines)

        # Compute STATE_VAR for backward compat (controlled booleans, implies constraints).
        # Prefer the controller instance; fall back to the first SM instance.
        ctrl_fqn = parser.controller_part  # already a full FQN like "system::ctrl"
        if ctrl_fqn and ctrl_fqn in self._sm_instances:
            self.STATE_VAR = self._state_var(ctrl_fqn)
        elif self._sm_instances:
            self.STATE_VAR = self._state_var(next(iter(self._sm_instances)))
        else:
            self.STATE_VAR = "controller_state"

        # Populated by _build_info()
        self._step_actions: list[StepAction] = []
        self._sa_keys: set[str] = set()            # step-action target keys
        self._da_keys: set[str] = set()            # do-action target keys
        self._defines: dict[str, str] = {}         # smv_name → smv_expr
        self._controlled: dict[str, dict[str, Any]] = {}  # smv_name → {state: value}
        self._bool_ivars: list[str] = []           # SMV names for boolean IVARs
        self._real_ivars: list[str] = []           # SMV names for real IVARs
        self._scan_phase_count: int = 0            # number of scan sub-phases (0 = no sub-stepping)
        self._neural_invar: Optional[str] = None    # INVAR from #NeuralRequirement
        # States whose hold envelope a #NeuralRequirement constrains through
        # holdMin(...)/holdMax(...): SMV name -> state key.
        self._held: dict[str, str] = {}
        self._reset_promise: list[str] = []         # INIT bounds of the reset hold
        # Phase effects for strengthening invariants:
        # Each entry: {phase, condition_smv, target_smv, value_smv, device_fqn}
        self._phase_effects: list[dict] = []
        # Sensor read phases: sensor_response_smv → (read_phase, value_source_smv)
        self._sensor_read_phases: dict[str, tuple[int, str]] = {}

        self._build_info()
        self._build_neural_ivars()

    # ------------------------------------------------------------------
    # Naming helpers
    # ------------------------------------------------------------------

    def _smv(self, key: str) -> str:
        """Convert a qualified key to a flat SMV identifier."""
        parts = key.split("::")
        if parts and parts[0] == self.system:
            parts = parts[1:]
        return "_".join(parts)

    def _state_var(self, inst_fqn: str) -> str:
        """Return the SMV state variable name for a part instance FQN."""
        return self._smv(inst_fqn) + "_state"

    def _attr_type(self, key: str) -> Optional[str]:
        """Return the SysML type string for a qualified attribute key, or None.

        Resolves multi-segment paths (e.g. inst::portName::itemName::attrName)
        by walking part_def_ports → port_def_items → item_def_attrs.
        Local item declarations in step/do-action bodies are also consulted.
        """
        parts = key.split("::")
        if parts and parts[0] == self.system:
            parts = parts[1:]
        if len(parts) == 1:
            # An attribute of the system part itself, such as currentTimeSeconds.
            system_def = self.parser.part_defs.get(self.parser.system_type)
            return system_def.attributes.get(parts[0]) if system_def else None
        if len(parts) < 2:
            return None
        inst_name = parts[0]
        path = parts[1:]

        inst = self.parser.part_instances.get(f"{self.system}::{inst_name}")
        if inst is None:
            return None

        current_type = inst.part_type
        current_kind = "part"  # "part" | "port" | "item"

        for i, segment in enumerate(path):
            is_last = (i == len(path) - 1)

            if current_kind == "part":
                part_def = self.parser.part_defs.get(current_type)
                if part_def and segment in part_def.attributes:
                    return part_def.attributes[segment] if is_last else None
                port_type = self.parser.part_def_ports.get(current_type, {}).get(segment)
                if port_type:
                    current_type = port_type
                    current_kind = "port"
                    continue
                local_type = self._resolve_local_item(inst_name, segment)
                if local_type:
                    current_type = local_type
                    current_kind = "item"
                    continue
                return None

            elif current_kind == "port":
                item_type = self.parser.port_def_items.get(current_type, {}).get(segment)
                if item_type:
                    current_type = item_type
                    current_kind = "item"
                    continue
                return None

            elif current_kind == "item":
                item_attrs = self.parser.item_def_attrs.get(current_type, {})
                if segment in item_attrs:
                    return item_attrs[segment] if is_last else None
                return None

        return None

    def _resolve_local_item(self, inst_name: str, var_name: str) -> Optional[str]:
        """Return the item type of a local 'item var : Type' declaration found
        in step or do-action bodies for the given part instance name."""
        inst_fqn = f"{self.system}::{inst_name}"
        for fqn, stmts in self.parser.step_action_bodies:
            if fqn == inst_fqn:
                for stmt in stmts:
                    if isinstance(stmt, ItemDeclStmt) and stmt.name == var_name:
                        return stmt.type_name
        sm = self._sm_instances.get(inst_fqn)
        if sm:
            for trans in sm.transitions:
                if trans.do_action:
                    for stmt in trans.do_action:
                        if isinstance(stmt, ItemDeclStmt) and stmt.name == var_name:
                            return stmt.type_name
        return None

    def _needs_real(self, key: str) -> bool:
        """True if this step-action target should be real (native real, or dt is fractional).
        Boolean attributes are never promoted to real."""
        if self._is_boolean(key):
            return False
        return self._is_real(key) or self._dt_is_real

    def _is_real(self, key: str) -> bool:
        """Return True if the attribute identified by key has SysML type Real."""
        return self._attr_type(key) == "Real"

    def _is_boolean(self, key: str) -> bool:
        """Return True if the attribute identified by key has SysML type Boolean."""
        return self._attr_type(key) == "Boolean"

    def _trigger_ivar_name(self, inst_fqn: str, trigger_port: Optional[str],
                           trigger: str) -> str:
        """Return the boolean IVAR name for a trigger on a part instance."""
        inst_smv = self._smv(inst_fqn)
        if trigger_port:
            port_smv = trigger_port.replace('.', '_')
            return f"{inst_smv}_{port_smv}_{trigger}_available"
        return f"{inst_smv}_{trigger}_available"

    def _is_single_state(self, inst_fqn: str) -> bool:
        """True if this SM instance has only one state (nuXmv treats it as constant)."""
        sm = self._sm_instances.get(inst_fqn)
        return sm is not None and len(sm.states) < 2

    def _is_item_type_or_subtype(self, sent_type: str, accepted_type: str) -> bool:
        """Return True if sent_type equals accepted_type or is a subtype of it."""
        t: Optional[str] = sent_type
        while t is not None:
            if t == accepted_type:
                return True
            t = self.parser.item_type_parents.get(t)
        return False

    def _resolve_ref(self, path: list[str], context: str) -> str:
        """Resolve a path to its SMV identifier, following ref bindings."""
        if len(path) == 2 and path[0] == "behavior":
            return f"{self.STATE_VAR} = {path[1]}"
        if len(path) == 1 and path[0] == "dt":
            return "dt"
        if context and self.ref_bindings:
            ref_key = f"{context}::{path[0]}"
            if ref_key in self.ref_bindings:
                target = self.ref_bindings[ref_key]
                full = target + "::" + "::".join(path[1:]) if len(path) > 1 else target
                return self._smv(full)
        if context:
            return self._smv(context + "::" + "::".join(path))
        return self._smv("::".join(path))

    def _continuous_hold_values(self) -> dict[str, str]:
        """next() for consecutive #ContinuousHold assignments of one part.

        Each such assignment gives its target's time derivative r, affine in
        the targets: r = A x + b, with b held over the step. The exact step is
        x' = e^(A dt) x + Psi b = x + Psi r, since e^(A dt) = I + Psi A with
        Psi = integral_0^dt e^(A s) ds, a rational within 5e-31 per entry.
        """
        if hasattr(self, "_continuous_hold_cache"):
            return self._continuous_hold_cache
        from fractions import Fraction
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from clarity.continuous_hold import held_input_matrices
        parameters = {p.qualified_name: Fraction(str(p.value))
                      for p in self.parser.parameters
                      if isinstance(p.value, (int, float)) and not isinstance(p.value, bool)}
        actions, result, index = self._step_actions, {}, 0
        while index < len(actions):
            if 'ContinuousHold' not in actions[index].metadata:
                index += 1
                continue
            start = index
            while (index+1 < len(actions) and 'ContinuousHold' in actions[index+1].metadata
                   and actions[index+1].context == actions[start].context):
                index += 1
            group, context = actions[start:index+1], actions[start].context
            keys = [sa.target_key for sa in group]
            prior = {sa.target_key: sa.expression for sa in actions[:start] if sa.context == context}

            def affine(expr):
                # (coefficients on the targets, constant or None if it depends
                # on values held over the step, such as the input voltage)
                if isinstance(expr, LiteralExpr):
                    return {}, Fraction(str(expr.value))
                if isinstance(expr, RefExpr):
                    key = context + '::' + '::'.join(expr.path)
                    if key in keys:
                        return {key: Fraction(1)}, Fraction(0)
                    if key in prior:
                        return affine(prior[key])
                    if key in parameters:
                        return {}, parameters[key]
                    return {}, None
                if isinstance(expr, UnaryExpr) and expr.op in ('-', '+'):
                    c, k = affine(expr.operand)
                    if expr.op == '+':
                        return c, k
                    return {n: -v for n, v in c.items()}, None if k is None else -k
                if isinstance(expr, BinaryExpr) and expr.op in ('+', '-'):
                    (lc, lk), (rc, rk) = affine(expr.left), affine(expr.right)
                    sign = 1 if expr.op == '+' else -1
                    c = dict(lc)
                    for n, v in rc.items():
                        c[n] = c.get(n, 0)+sign*v
                    return c, None if lk is None or rk is None else lk+sign*rk
                if isinstance(expr, BinaryExpr) and expr.op in ('*', '/'):
                    (lc, lk), (rc, rk) = affine(expr.left), affine(expr.right)
                    if expr.op == '/':
                        if rc or rk is None or rk == 0:
                            raise ValueError('#ContinuousHold rate divides by a non-constant')
                        return {n: v/rk for n, v in lc.items()}, None if lk is None else lk/rk
                    if not lc and lk is not None:
                        return {n: lk*v for n, v in rc.items()}, None if rk is None else lk*rk
                    if not rc and rk is not None:
                        return {n: rk*v for n, v in lc.items()}, None if lk is None else lk*rk
                    if not lc and not rc:
                        return {}, None
                raise ValueError('#ContinuousHold rates must be affine in their targets')

            try:
                A = [[affine(sa.expression)[0].get(key, Fraction(0)) for key in keys] for sa in group]
            except ValueError:
                # A nonlinear hold has no exact SMV step. Its next value is
                # left free, bounded only by the hold envelope a
                # #NeuralRequirement gives every such state.
                if not all(self._smv(key) in self._held for key in keys):
                    raise
                for key in keys:
                    result[key] = f"{self._smv(key)}_held_next"
                    self._real_ivars.append(result[key])
                index += 1
                continue
            _, psi, _, _ = held_input_matrices(A, Fraction(self._dt))
            literal = lambda q: f'({q.numerator}.0 / {q.denominator}.0)'

            def inline(expr):
                # Values assigned earlier in the same step, such as a
                # derivative item, are used as just computed.
                if isinstance(expr, RefExpr):
                    key = context + '::' + '::'.join(expr.path)
                    return inline(prior[key]) if key in prior else expr
                if isinstance(expr, BinaryExpr):
                    return replace(expr, left=inline(expr.left), right=inline(expr.right))
                if isinstance(expr, UnaryExpr):
                    return replace(expr, operand=inline(expr.operand))
                if isinstance(expr, TernaryExpr):
                    return replace(expr, condition=inline(expr.condition),
                                   true_expr=inline(expr.true_expr), false_expr=inline(expr.false_expr))
                return expr

            rates = [self._to_smv(inline(sa.expression), context) for sa in group]
            for i, key in enumerate(keys):
                result[key] = ' + '.join([self._smv(key)]+[
                    f'{literal(v)} * ({rate})' for v, rate in zip(psi[i], rates) if v])
            index += 1
        self._continuous_hold_cache = result
        return result

    def _to_smv(self, expr: Expr, context: str, *, preserve_real_literals=False) -> str:
        return expr_to_smv(expr, context, self.system, self.ref_bindings, self.STATE_VAR,
                           preserve_real_literals=preserve_real_literals)

    # ------------------------------------------------------------------
    # Info collection
    # ------------------------------------------------------------------

    def _build_info(self):
        # Collect step actions and their target keys
        self._step_actions = list(self.parser.step_actions)
        self._scan_conditions = {}
        # Source statements are sequential; SMV next() assignments are
        # simultaneous. The scan guard and snapshot read the updated clock.
        for context, stmts in self.parser.step_action_bodies:
            for spec in scan_guards(stmts):
                condition = after_increment(spec.guard.condition, spec)
                self._scan_conditions[(context, id(spec.guard.condition))] = condition
                target = context + '::' + '::'.join(spec.snapshot.target)
                self._step_actions = [
                    replace(sa, condition=condition,
                            expression=after_increment(sa.expression, spec))
                    if sa.target_key == target and sa.condition == spec.guard.condition
                    else sa for sa in self._step_actions]
        for sa in self._step_actions:
            self._sa_keys.add(sa.target_key)

        # dt is a global constant for Euler integration
        self._defines['dt'] = self._dt

        # Collect trigger IVARs from all SM instances
        seen_bool: set[str] = set()
        seen_real: set[str] = set()
        for inst_fqn, sm in self._sm_instances.items():
            for trans in sm.transitions:
                if trans.trigger:
                    name = self._trigger_ivar_name(inst_fqn, trans.trigger_port, trans.trigger)
                    if name not in seen_bool:
                        seen_bool.add(name)
                        self._bool_ivars.append(name)
                if trans.trigger_var:
                    if trans.guard:
                        self._collect_trigger_var_ivars(
                            trans.trigger_var, trans.guard, inst_fqn, seen_real)
                    if trans.do_action:
                        for do_stmt in trans.do_action:
                            if isinstance(do_stmt, AssignStmt):
                                self._collect_trigger_var_ivars(
                                    trans.trigger_var, do_stmt.expr, inst_fqn, seen_real)

        # Collect do-action target keys
        for inst_fqn, sm in self._sm_instances.items():
            for trans in sm.transitions:
                if trans.do_action:
                    for stmt in trans.do_action:
                        if isinstance(stmt, AssignStmt):
                            target_key = inst_fqn + "::" + "::".join(stmt.target)
                            self._da_keys.add(target_key)

        # Identify #ScenarioInput parameters → FROZENVAR (not DEFINE)
        self._scenario_input_keys: set[str] = {
            p.qualified_name for p in self.parser.parameters
            if 'ScenarioInput' in p.metadata
        }

        # A #ScenarioInput that is also a state variable (a randomized episode
        # start, such as a plant state) stays a VAR. It gets no fixed init()
        # value: its start is constrained by the #ScenarioConstraint INIT.
        self._var_scenario_keys: set[str] = self._scenario_input_keys & (set(self._sa_keys) | set(self._da_keys))

        # Save #ScenarioConstraint constraints → INIT block
        self._scenario_constraints = [c for c in self.parser.parsed_constraints
            if 'ScenarioConstraint' in getattr(c, 'metadata', [])]

        # Filter out ScenarioConstraint — they are only for RL scenario generation.
        _constraints = [c for c in self.parser.parsed_constraints
                        if 'ScenarioConstraint' not in getattr(c, 'metadata', [])]

        # Process assignment constraints → DEFINE
        for c in _constraints:
            if _contains_implies(c.expression):
                continue
            e = c.expression
            if isinstance(e, BinaryExpr) and e.op == "==" and isinstance(e.left, RefExpr):
                lhs = self._resolve_ref(e.left.path, c.context)
                rhs = self._to_smv(e.right, c.context)
                self._defines[lhs] = rhs

        # Process derived attributes → DEFINE
        for attr in self.parser.derived_attributes:
            smv_n = self._smv(attr.qualified_name)
            self._defines[smv_n] = self._to_smv(attr.expression, attr.context)

        # Bind statements → DEFINE aliases (Phase 2)
        for lhs_key, rhs_key in self.parser.parsed_bindings.items():
            lhs_smv = self._smv(lhs_key)
            rhs_smv = self._smv(rhs_key)
            if lhs_smv not in self._defines:
                self._defines[lhs_smv] = rhs_smv

        # Process non-behavior implies constraints → conditional DEFINE (case expression)
        # Must run before Phase 3a so flow propagation sees pump/valve flowRate DEFINEs.
        cond_branches: dict[str, list[tuple[str, str]]] = {}
        for c in _constraints:
            if not _contains_implies(c.expression):
                continue
            self._collect_cond_branches(c.expression, c.context, cond_branches)
        for lhs_smv, branches in cond_branches.items():
            if lhs_smv not in self._defines:
                case_str = " ".join(f"{cond} : {val};" for cond, val in branches)
                self._defines[lhs_smv] = f"(case {case_str} TRUE : 0; esac)"

        # Phase 3a: Generic flow DEFINE propagation.
        # For each flow from A.portX to B.portY, scan all currently known SMV
        # names for the prefix smv(A.portX)_ and emit a DEFINE alias
        # smv(B.portY)_suffix := smv(A.portX)_suffix for each match.
        # Iterate to a fixed point so chained flows are fully propagated.
        changed = True
        while changed:
            changed = False
            known = (
                {self._state_var(fqn) for fqn in self._sm_instances}
                | {self._smv(k) for k in self._sa_keys}
                | {self._smv(k) for k in self._da_keys}
                | set(self._bool_ivars)
                | set(self._real_ivars)
                | set(self._defines.keys())
            )
            for flow in self.parser.flows:
                from_smv = self._smv(
                    f"{self.system}::{flow.from_port.replace('.', '::')}")
                to_smv = self._smv(
                    f"{self.system}::{flow.to_port.replace('.', '::')}")
                from_prefix = from_smv + "_"
                for name in sorted(known):
                    if name.startswith(from_prefix):
                        suffix = name[len(from_prefix):]
                        dest = to_smv + "_" + suffix
                        if dest not in self._defines:
                            self._defines[dest] = name
                            changed = True

        # Phase 3b: Promote trigger-var real IVARs to DEFINE aliases.
        # For each real IVAR produced in Phase 1d, check whether Phases 2/3a
        # have created a DEFINE that corresponds to the same attribute reached
        # via the trigger port.  Matching: given IVAR
        #   {inst}_{trigger_var}_{attr_suffix}
        # look for a DEFINE key starting with {inst}_{trigger_port}_ and
        # ending with _{attr_suffix}.  If exactly one match exists, the IVAR
        # is redundant — replace it with a DEFINE alias pointing to that key.
        promoted: dict[str, str] = {}  # ivar_name → matched define key
        for inst_fqn, sm in self._sm_instances.items():
            inst_smv = self._smv(inst_fqn)
            for trans in sm.transitions:
                if not (trans.trigger_var and trans.trigger_port and trans.guard):
                    continue
                refs: list[str] = []
                self._collect_trigger_var_refs(
                    trans.trigger_var, trans.guard, inst_fqn, refs)
                tv_prefix = f"{inst_smv}_{trans.trigger_var}_"
                port_prefix = f"{inst_smv}_{trans.trigger_port}_"
                for ivar_name in refs:
                    if ivar_name not in self._real_ivars:
                        continue
                    if not ivar_name.startswith(tv_prefix):
                        continue
                    attr_suffix = ivar_name[len(tv_prefix):]
                    candidates = [
                        k for k in self._defines
                        if k.startswith(port_prefix)
                        and k.endswith("_" + attr_suffix)
                    ]
                    if len(candidates) == 1:
                        promoted[ivar_name] = candidates[0]

        for ivar_name, define_name in promoted.items():
            self._real_ivars.remove(ivar_name)
            if ivar_name not in self._defines:
                self._defines[ivar_name] = define_name

        # Phase 3c: Couple sender do-action sends to receiver trigger IVARs.
        # For each boolean IVAR produced in Phase 1d from a receiver's accept trigger,
        # check whether a connected sender's SM transitions contain do-action SendStmts
        # that send the matching item type via the connected port.  If so, replace the
        # free IVAR with a DEFINE equal to the disjunction of the sender's firing
        # conditions, making the causal link explicit.
        #
        # Uses parser.connects [(from_dot, to_dot)] to map sender.outputPort →
        # receiver.inputPort.  Each dot token is relative to the enclosing system def.
        inst_by_name: dict[str, str] = {
            fqn.split("::")[-1]: fqn for fqn in self._sm_instances
        }
        connect_map: dict[str, str] = {
            to_dot: from_dot for from_dot, to_dot in self.parser.connects
        }
        coupled: dict[str, str] = {}
        for recv_fqn, recv_sm in self._sm_instances.items():
            recv_name = recv_fqn.split("::")[-1]
            for trans in recv_sm.transitions:
                if not trans.trigger or not trans.trigger_port:
                    continue
                ivar_name = self._trigger_ivar_name(
                    recv_fqn, trans.trigger_port, trans.trigger)
                if ivar_name not in self._bool_ivars:
                    continue
                send_dot = connect_map.get(f"{recv_name}.{trans.trigger_port}")
                if send_dot is None:
                    continue
                send_parts = send_dot.split(".", 1)
                if len(send_parts) != 2:
                    continue
                send_part_name, send_port_name = send_parts
                send_fqn = inst_by_name.get(send_part_name)
                if send_fqn is None or send_fqn not in self._sm_instances:
                    continue
                send_sm = self._sm_instances[send_fqn]
                send_state_var = self._state_var(send_fqn)
                firing_conditions: list[str] = []
                for strans in send_sm.transitions:
                    if not strans.do_action:
                        continue
                    for stmt in strans.do_action:
                        if not isinstance(stmt, SendStmt) or stmt.port != send_port_name:
                            continue
                        item_type = next(
                            (d.type_name for d in strans.do_action
                             if isinstance(d, ItemDeclStmt) and d.name == stmt.item_name),
                            None,
                        )
                        if item_type is None:
                            continue
                        if not self._is_item_type_or_subtype(item_type, trans.trigger):
                            continue
                        cond_parts: list[str] = (
                            [] if self._is_single_state(send_fqn)
                            else [f"{send_state_var} = {strans.from_state}"]
                        )
                        if strans.trigger:
                            cond_parts.append(self._trigger_ivar_name(
                                send_fqn, strans.trigger_port, strans.trigger))
                        if strans.guard:
                            cond_parts.append(
                                f"({self._to_smv(strans.guard, send_fqn)})")
                        firing_conditions.append(
                            " & ".join(cond_parts) if cond_parts else "TRUE")
                if firing_conditions:
                    expr = (
                        " | ".join(f"({c})" for c in firing_conditions)
                        if len(firing_conditions) > 1
                        else firing_conditions[0]
                    )
                    coupled[ivar_name] = expr

        for ivar_name, expr in coupled.items():
            self._bool_ivars.remove(ivar_name)
            if ivar_name not in self._defines:
                self._defines[ivar_name] = expr

        # Phase 3d: Action-body-aware coupling for SM-less controllers.
        self._phase3d_action_body_coupling()

        # Process implies constraints → controlled boolean assignments per state
        for c in _constraints:
            if not _contains_implies(c.expression):
                continue
            self._process_implies(c)

    def _build_accept_map_from_action(self, ctrl_def, ctrl_fqn: str) -> dict:
        """Build accept-var map from AcceptStmts in the controller's action bodies.

        Returns: {var_name: (device_smv, item_name)}
        """
        accept_map: dict[str, tuple[str, str]] = {}
        ctrl_name = ctrl_fqn.split("::")[-1]

        # Build reverse connect map: "controller.port" → "device.port"
        rev_connect: dict[str, str] = {}
        for c in self.parser.connects:
            c_from, c_to = c if isinstance(c, tuple) else (c.from_port, c.to_port)
            from_parts = c_from.split('.', 1)
            to_parts = c_to.split('.', 1)
            if from_parts[0] == ctrl_name:
                rev_connect[c_from] = c_to
            elif to_parts[0] == ctrl_name:
                rev_connect[c_to] = c_from

        for action in ctrl_def.actions:
            flat_stmts = list(self._flatten_action_stmts(
                action.body, ctrl_def))
            for stmt, _cond in flat_stmts:
                if isinstance(stmt, AcceptStmt) and stmt.var_name:
                    port_parts = stmt.port.split('.')
                    top_port = port_parts[0]
                    sender_dot = f"{ctrl_name}.{top_port}"
                    peer_dot = rev_connect.get(sender_dot)
                    if peer_dot:
                        peer_inst_name = peer_dot.split('.', 1)[0]
                        peer_fqn = f"{self.system}::{peer_inst_name}"
                        peer_smv = self._smv(peer_fqn)
                        item_name = self._find_device_response_item(
                            peer_fqn, stmt.type_name)
                        if item_name:
                            accept_map[stmt.var_name] = (peer_smv, item_name)
        return accept_map

    def _build_neural_ivars(self):
        """Detect #Neural action, declare output IVARs, build INVAR from #NeuralRequirement."""
        ctrl_fqn = self.parser.controller_part
        if not ctrl_fqn:
            return
        ctrl_inst = self.parser.part_instances.get(ctrl_fqn)
        if not ctrl_inst:
            return
        ctrl_def = self.parser.part_defs.get(ctrl_inst.part_type)
        if not ctrl_def:
            return

        # Find #Neural action def.
        neural_def = None
        for ad in ctrl_def.action_defs:
            if 'Neural' in ad.metadata:
                neural_def = ad
                break
        if not neural_def:
            return

        # Find SubactionCallStmt that invokes it in any controller action body.
        call_stmt = None
        for action in ctrl_def.actions:
            call_stmt = _find_neural_call(action.body, neural_def.name)
            if call_stmt:
                break
        if not call_stmt:
            return

        ctrl_smv = self._smv(ctrl_fqn)
        call_name = call_stmt.name  # e.g. "policyCall"

        # 1. Declare output params using their SysML scalar type.  The three
        # original models expose Boolean neural outputs, while continuous-
        # action models expose Real outputs.
        param_to_smv: dict[str, str] = {}
        for p in neural_def.out_params:
            ivar_name = f"{ctrl_smv}_{call_name}_{p.name}"
            if p.type_name == "Boolean":
                self._bool_ivars.append(ivar_name)
            elif p.type_name == "Real":
                self._real_ivars.append(ivar_name)
            else:
                raise ValueError(
                    f"unsupported #Neural output type {p.type_name!r} "
                    f"for {p.name!r}")
            param_to_smv[p.name] = ivar_name

        # 2. Map input params to SMV expressions via InputBindingStmts.
        #    Use accept_map (built by _phase3d) to resolve accepted item refs.
        #    If _phase3d didn't run (no scan-cycle controller), build a local
        #    accept map from AcceptStmts in the action body.
        accept_map = getattr(self, '_accept_map', {})
        if not accept_map:
            accept_map = self._build_accept_map_from_action(
                ctrl_def, ctrl_fqn)
        for b in call_stmt.bindings:
            if isinstance(b, InputBindingStmt):
                param_to_smv[b.name] = self._to_smv_with_accept_map(
                    b.expr, ctrl_fqn, accept_map)

        # 3. Find #NeuralRequirement and build INVAR.
        for req_name, _sv, _st, req_expr, req_meta in ctrl_def.requirements:
            if 'NeuralRequirement' not in req_meta:
                continue
            import re
            # Strip subject prefix (e.g. "p.") from expression.
            clean = re.sub(rf'\b{re.escape(_sv)}\.', '', req_expr)
            clean = self._resolve_hold_terms(clean)
            # Substitute each param name with its SMV equivalent.
            # Sort by length descending to avoid partial matches.
            for pname, smv_expr in sorted(param_to_smv.items(),
                                          key=lambda x: -len(x[0])):
                clean = re.sub(rf'\b{re.escape(pname)}\b', smv_expr, clean)
            # Resolve remaining bare identifiers as controller-scoped attributes.
            # These are references like "toleranceCelcius" that aren't Policy
            # params but belong to the controller's part definition.
            import re as _re2
            # Build set of all known SMV names (defines, vars, params)
            _known_smv = set(self._defines.keys())
            _known_smv.update(self._smv(k) for k in self._sa_keys | self._da_keys)
            _known_smv.update(self._smv(pp.qualified_name)
                              for pp in self.parser.parameters)
            def _resolve_bare(m):
                name = m.group(0)
                # Skip SMV keywords and names already resolved
                if name in ('TRUE', 'FALSE', 'not', 'and', 'or',
                            'implies', 'case', 'esac', 'next', 'init'):
                    return name
                if name in _known_smv:
                    return name
                # Try as controller attribute
                key = ctrl_fqn + "::" + name
                smv_n = self._smv(key)
                if smv_n in _known_smv:
                    return smv_n
                return name
            clean = _re2.sub(r'\b([a-zA-Z_]\w*)\b', _resolve_bare, clean)
            # Collapse whitespace before operator conversion so that
            # multi-line expressions like "...) and\n(...)" become
            # "...) and (...)" and the simple replace matches.
            clean = ' '.join(clean.split())
            # Convert SysML operators to SMV.
            clean = clean.replace(' and ', ' & ')
            clean = clean.replace(' or ', ' | ')
            clean = clean.replace(' implies ', ' -> ')
            clean = _re2.sub(r'\bnot\b', '!', clean)
            clean = clean.replace('==', '=')
            # Parenthesise comparisons: "a < b = c" → "(a < b) = c"
            # so nuXmv doesn't choke on precedence.
            import re as _re
            clean = _re.sub(
                r'(\([^()]+\)|[\w_.]+(?:\s*[-+*/]\s*[\w_.]+)*)'
                r'\s*(<|>|<=|>=)\s*'
                r'(\([^()]+\)|[\w_.]+(?:\s*[-+*/]\s*[\w_.]+)*)',
                r'(\1 \2 \3)', clean)
            # In non-scan-cycle models the TRANS uses the sensor reading VAR
            # (one step behind the environment).  This is intentional: the
            # controller observes the reading, not the physical temperature,
            # and the INVARSPEC checks lastObservedTemperature (= previous
            # reading) which equals what the TRANS saw when it decided.
            self._neural_invar = clean
            # The command in effect at reset starts a hold before any
            # decision; it is treated as admitted, so its hold gets the same
            # holdMin/holdMax bounds as the decisions' holds.
            self._reset_promise = [
                re.sub(r"\b(\w+)_holdMin\b", r"\1_promised_low",
                       re.sub(r"\b(\w+)_holdMax\b", r"\1_promised_high", part))
                for part in self._split_top_level_conjuncts(clean)
                if "_holdMin" in part or "_holdMax" in part]

    def _resolve_hold_terms(self, text: str) -> str:
        """holdMin(path)/holdMax(path) and dotted system paths in a #NeuralRequirement.

        holdMin(x)/holdMax(x) are the lowest and highest value of the stepped
        state x over the hold that this decision's command starts. Other
        dotted names are paths from the system part, such as plant.x.
        """
        import re

        def hold(m):
            key = self.system + "::" + m.group(2).replace(".", "::")
            if key not in self._sa_keys:
                raise ValueError(f"{m.group(1)} needs a stepped state, not {m.group(2)}")
            smv_n = self._smv(key)
            if smv_n not in self._held:
                self._held[smv_n] = key
                self._real_ivars.extend(f"{smv_n}_{suffix}" for suffix in
                                        ("holdMin", "holdMax", "hold_low_value", "hold_high_value"))
            return f"{smv_n}_{m.group(1)}"

        text = re.sub(r"\b(holdMin|holdMax)\(\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\)", hold, text)
        return re.sub(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b",
                      lambda m: self._resolve_ref(m.group(0).split("."), self.system), text)

    def _hold_guard(self, key: str) -> str:
        """When the #ContinuousHold step of key, and the controller's decision, execute."""
        steps = [sa for sa in self._step_actions if sa.target_key == key]
        if len(steps) != 1 or "ContinuousHold" not in steps[0].metadata or steps[0].condition:
            raise ValueError(f"holdMin/holdMax need one unconditional #ContinuousHold step: {key}")
        return "scan_phase = 0" if self._scan_phase_count > 0 else "TRUE"

    def _gen_hold_var(self) -> list[str]:
        lines = []
        for smv_n in self._held:
            lines.append(f"  {smv_n}_promised : boolean;")
            lines.append(f"  {smv_n}_promised_low : real;")
            lines.append(f"  {smv_n}_promised_high : real;")
            lines.append(f"  {smv_n}_hold_certified : boolean;")
            lines.append(f"  {smv_n}_hold_low : real;")
            lines.append(f"  {smv_n}_hold_high : real;")
        return lines

    def _gen_hold_assign(self) -> list[str]:
        """The decision stores its promise; the next hold of the state checks it."""
        lines = []
        for smv_n, key in self._held.items():
            guard = self._hold_guard(key)
            # A randomized start: the hold bounds start at the state's own start.
            init = smv_n if key in self._var_scenario_keys else self._init_for(key)
            # The reset command's promise is TRUE; its bounds are set by INIT.
            for name, value in ((f"{smv_n}_promised", "TRUE"), (f"{smv_n}_hold_certified", "FALSE")):
                lines.append(f"  init({name}) := {value};")
            for name in ("hold_low", "hold_high"):
                lines.append(f"  init({smv_n}_{name}) := {init};")
            for name, value in (("promised", "TRUE"), ("promised_low", f"{smv_n}_holdMin"),
                                ("promised_high", f"{smv_n}_holdMax")):
                lines.append(f"  next({smv_n}_{name}) := case {guard} : {value}; TRUE : {smv_n}_{name}; esac;")
            for name, value in (("hold_certified", f"{smv_n}_promised"), ("hold_low", f"{smv_n}_hold_low_value"),
                                ("hold_high", f"{smv_n}_hold_high_value")):
                lines.append(f"  next({smv_n}_{name}) := case {guard} : {value}; TRUE : {smv_n}_{name}; esac;")
        return lines

    def _gen_hold_trans(self) -> list[str]:
        lines = ["-- The command in effect at reset is treated as admitted.",
                 "INIT", "  " + " & ".join(self._reset_promise) + ";"]
        for smv_n, key in self._held.items():
            guard = self._hold_guard(key)
            low, high = f"{smv_n}_hold_low_value", f"{smv_n}_hold_high_value"
            lines += [f"-- Hold envelope of {smv_n}: it contains both ends of each hold, and a",
                      "-- hold started by a decision stays within that decision's promise.",
                      "TRANS",
                      f"  ({guard}) -> ({low} <= {smv_n} & {low} <= next({smv_n}) & "
                      f"{high} >= {smv_n} & {high} >= next({smv_n}));",
                      "TRANS",
                      f"  ({guard} & {smv_n}_promised) -> ({smv_n}_promised_low <= {low} & "
                      f"{high} <= {smv_n}_promised_high);"]
        return lines

    def _hold_interval(self, spec_expr: str) -> Optional[str]:
        """The requirement over the hold envelopes: at every time in each certified hold."""
        interval, used = spec_expr, []
        for smv_n in self._held:
            changed = (interval.replace(f"({smv_n} >= ", f"({smv_n}_hold_low >= ")
                       .replace(f"({smv_n} > ", f"({smv_n}_hold_low > ")
                       .replace(f"({smv_n} <= ", f"({smv_n}_hold_high <= ")
                       .replace(f"({smv_n} < ", f"({smv_n}_hold_high < "))
            if changed != interval:
                if f"({smv_n} " in changed:
                    raise ValueError(f"unsupported interval requirement form for {smv_n}")
                interval = changed
                used.append(f"{smv_n}_hold_certified")
        return None if not used else f"({' & '.join(used)}) -> ({interval})"

    def _collect_trigger_var_ivars(self, trigger_var: str, guard: Expr,
                                   inst_fqn: str, seen: set[str]):
        """Collect real IVAR names for trigger-variable attributes used in a guard."""
        refs: list[str] = []
        self._collect_trigger_var_refs(trigger_var, guard, inst_fqn, refs)
        for r in refs:
            if r not in seen:
                seen.add(r)
                self._real_ivars.append(r)

    def _collect_trigger_var_refs(self, trigger_var: str, expr: Expr,
                                  inst_fqn: str, refs: list[str]):
        """Walk expr and collect SMV names for paths starting with trigger_var."""
        if isinstance(expr, RefExpr) and expr.path and expr.path[0] == trigger_var:
            refs.append(self._resolve_ref(expr.path, inst_fqn))
        elif isinstance(expr, BinaryExpr):
            self._collect_trigger_var_refs(trigger_var, expr.left, inst_fqn, refs)
            self._collect_trigger_var_refs(trigger_var, expr.right, inst_fqn, refs)
        elif isinstance(expr, UnaryExpr):
            self._collect_trigger_var_refs(trigger_var, expr.operand, inst_fqn, refs)
        elif isinstance(expr, TernaryExpr):
            self._collect_trigger_var_refs(trigger_var, expr.condition, inst_fqn, refs)
            self._collect_trigger_var_refs(trigger_var, expr.true_expr, inst_fqn, refs)
            self._collect_trigger_var_refs(trigger_var, expr.false_expr, inst_fqn, refs)

    def _process_implies(self, constraint: Constraint):
        """Extract state → {var: bool} from a 'behavior.X implies (...)' constraint."""
        e = constraint.expression
        if not (isinstance(e, BinaryExpr) and e.op == "implies"):
            return
        if not (isinstance(e.left, RefExpr) and len(e.left.path) == 2
                and e.left.path[0] == "behavior"):
            return
        state_name = e.left.path[1]
        self._extract_assignments(e.right, state_name, constraint.context)

    def _collect_cond_branches(self, expr: Expr, context: str,
                               result: dict[str, list[tuple[str, str]]]):
        """Collect (condition_smv, value_smv) branches from non-behavior implies."""
        if isinstance(expr, BinaryExpr) and expr.op == "and":
            self._collect_cond_branches(expr.left, context, result)
            self._collect_cond_branches(expr.right, context, result)
            return
        if not (isinstance(expr, BinaryExpr) and expr.op == "implies"):
            return
        lhs, rhs = expr.left, expr.right
        # Skip behavior.X implies (...)  — handled by _process_implies
        if isinstance(lhs, RefExpr) and len(lhs.path) == 2 and lhs.path[0] == "behavior":
            return
        # Only handle X == expr on RHS
        if isinstance(rhs, BinaryExpr) and rhs.op == "==" and isinstance(rhs.left, RefExpr):
            target_smv = self._resolve_ref(rhs.left.path, context)
            cond_smv = self._to_smv(lhs, context)
            val_smv = self._to_smv(rhs.right, context)
            result.setdefault(target_smv, []).append((cond_smv, val_smv))

    def _extract_assignments(self, expr: Expr, state_name: str, context: str):
        if isinstance(expr, BinaryExpr):
            if expr.op == "and":
                self._extract_assignments(expr.left, state_name, context)
                self._extract_assignments(expr.right, state_name, context)
            elif expr.op == "==" and isinstance(expr.left, RefExpr):
                smv_n = self._resolve_ref(expr.left.path, context)
                if isinstance(expr.right, LiteralExpr):
                    if smv_n not in self._controlled:
                        self._controlled[smv_n] = {}
                    self._controlled[smv_n][state_name] = expr.right.value

    # ------------------------------------------------------------------
    # Phase 3d: Action-body-aware coupling for SM-less controllers
    # ------------------------------------------------------------------

    def _phase3d_action_body_coupling(self):
        """Couple receiver trigger IVARs to controller action-body sends.

        When the controller has no state machine, its behavior is in action
        bodies (e.g. ScanCycle).  This phase:
        1. Emits a scan_fires DEFINE from the step body's if-condition.
        2. Couples device trigger boolean IVARs to scan_fires.
        3. Emits shouldRunPump DEFINEs from AttributeDeclStmts.
        4. Couples trigger-var attribute IVARs (coilValue, coilAddress, etc.)
           to the values assigned in the ScanCycle action body.
        """
        ctrl_fqn = self.parser.controller_part
        if not ctrl_fqn or ctrl_fqn in self._sm_instances:
            return  # Controller has SM; Phase 3c handled it

        ctrl_inst = self.parser.part_instances.get(ctrl_fqn)
        if not ctrl_inst:
            return
        ctrl_def = self.parser.part_defs.get(ctrl_inst.part_type)
        if not ctrl_def:
            return

        ctrl_name = ctrl_fqn.split("::")[-1]

        # 1. Emit scan_fires DEFINE from controller step body's if-condition
        for fqn, stmts in self.parser.step_action_bodies:
            if fqn == ctrl_fqn:
                for stmt in stmts:
                    if isinstance(stmt, IfStmt):
                        condition = self._scan_conditions.get(
                            (ctrl_fqn, id(stmt.condition)), stmt.condition)
                        self._defines['scan_fires'] = self._to_smv(
                            condition, ctrl_fqn, preserve_real_literals=
                            (ctrl_fqn, id(stmt.condition)) in self._scan_conditions)
                        break
                break

        # Build connect maps
        # rev_connect: "controller.pump1Port" → "pump1.modbusPort"
        rev_connect: dict[str, str] = {}
        for from_dot, to_dot in self.parser.connects:
            rev_connect[from_dot] = to_dot
            rev_connect[to_dot] = from_dot

        # Build accept-var → device response map for expression resolution.
        # Maps accept var name to (device_inst_smv, local_item_name) so
        # "volume1Res.response" → "volumeSensor1_rsp_response".
        # Stored as instance var for use by _build_neural_ivars.
        accept_map: dict[str, tuple[str, str]] = {}
        self._accept_map = accept_map

        # A controller may either send directly from its step action (as the
        # cruise and pendulum controllers do) or have step dispatch a named
        # scan action (as the mixing controller does).  Direct step sends must
        # be processed here; otherwise connected receiver inputs remain free
        # IVARs and the generated transition system is not the SysML system.
        step_action = next(
            (action for action in ctrl_def.actions if action.name == 'step'),
            None)
        if (step_action is not None and
                self._contains_direct_send(step_action.body)):
            # A direct-send step without a scan guard executes every cycle.
            # If Phase 2 found a genuine scan guard it already supplied the
            # more precise definition.
            self._defines.setdefault('scan_fires', 'TRUE')
            self._phase3d_process_action(
                step_action, ctrl_fqn, ctrl_name, rev_connect, accept_map,
                ctrl_def, step_action=True)
            return

        # Find actions referenced by PerformStmt in non-step actions — skip
        # these since they'll be inlined via the flattener.  The remaining
        # path is the established step -> named scan-action representation.
        performed_names: set[str] = set()
        for action in ctrl_def.actions:
            if action.name == 'step':
                continue
            for stmt in action.body:
                self._collect_performed_names(stmt, performed_names)

        # Collect all non-step, non-sub actions (e.g. ScanCycle)
        for action in ctrl_def.actions:
            if action.name == 'step' or action.name in performed_names:
                continue
            self._phase3d_process_action(
                action, ctrl_fqn, ctrl_name, rev_connect, accept_map, ctrl_def)

    @staticmethod
    def _contains_direct_send(stmts: list) -> bool:
        """Return whether this body itself contains a send.

        PerformStmt targets are intentionally not followed: a step that only
        performs a named scan action stays on the established scan-action
        path and is not encoded twice.
        """
        for stmt in stmts:
            if isinstance(stmt, SendStmt):
                return True
            if isinstance(stmt, IfStmt):
                if (SMVGenerator._contains_direct_send(stmt.body) or
                        SMVGenerator._contains_direct_send(stmt.else_body)):
                    return True
        return False

    @staticmethod
    def _collect_performed_names(stmt, names: set):
        """Recursively collect action names referenced by PerformStmt."""
        if isinstance(stmt, PerformStmt):
            names.add(stmt.action_name)
        elif isinstance(stmt, IfStmt):
            for s in stmt.body:
                SMVGenerator._collect_performed_names(s, names)
            for s in stmt.else_body:
                SMVGenerator._collect_performed_names(s, names)

    def _flatten_action_stmts(self, stmts: list, ctrl_def: PartDef,
                               condition: Optional[Expr] = None):
        """Recursively flatten action stmts, yielding (stmt, condition) pairs.

        Follows PerformStmt into sub-action bodies and tracks enclosing
        IfStmt conditions so each yielded stmt carries its full condition.
        """
        for stmt in stmts:
            if isinstance(stmt, PerformStmt):
                sub = next((a for a in ctrl_def.actions
                            if a.name == stmt.action_name), None)
                if sub:
                    yield from self._flatten_action_stmts(
                        sub.body, ctrl_def, condition)
            elif isinstance(stmt, IfStmt):
                if_cond = (stmt.condition if condition is None
                           else BinaryExpr('and', condition, stmt.condition))
                yield from self._flatten_action_stmts(
                    stmt.body, ctrl_def, if_cond)
                if stmt.else_body:
                    neg = UnaryExpr('not', stmt.condition)
                    else_cond = (neg if condition is None
                                 else BinaryExpr('and', condition, neg))
                    yield from self._flatten_action_stmts(
                        stmt.else_body, ctrl_def, else_cond)
            else:
                yield (stmt, condition)

    def _phase3d_process_action(self, action: Action, ctrl_fqn: str,
                                 ctrl_name: str, rev_connect: dict,
                                 accept_map: dict, ctrl_def: PartDef,
                                 *, step_action: bool = False):
        """Process a single controller action body for Phase 3d coupling.

        Recursively flattens PerformStmt (sub-action calls) and IfStmt/else
        branches, then assigns sequential scan_phase numbers to each send.
        """
        # Flatten all statements (follows performs, expands if/else)
        flat_stmts = list(self._flatten_action_stmts(
            action.body, ctrl_def))

        # Build local item type map
        local_items: dict[str, str] = {}
        for stmt, _cond in flat_stmts:
            if isinstance(stmt, ItemDeclStmt):
                local_items[stmt.name] = stmt.type_name

        # Build accept-var map: var_name → (device_inst_smv, local_item_name)
        for stmt, _cond in flat_stmts:
            if isinstance(stmt, AcceptStmt) and stmt.var_name:
                port_parts = stmt.port.split('.')
                top_port = port_parts[0]
                sender_dot = f"{ctrl_name}.{top_port}"
                peer_dot = rev_connect.get(sender_dot)
                if peer_dot:
                    peer_parts = peer_dot.split('.', 1)
                    peer_inst_name = peer_parts[0]
                    peer_fqn = f"{self.system}::{peer_inst_name}"
                    peer_smv = self._smv(peer_fqn)
                    item_name = self._find_device_response_item(
                        peer_fqn, stmt.type_name)
                    if item_name:
                        accept_map[stmt.var_name] = (peer_smv, item_name)

        # 2. Single-pass: accumulate item assigns and process sends in order.
        #    This ensures each send sees only the assigns that precede it
        #    (important when the same item name is reused across sub-actions).
        item_assigns: dict[tuple[str, str], Expr] = {}
        phase = 0
        # ivar_name → [(phase, condition)]
        trigger_phases: dict[str, list[tuple[int, Optional[Expr]]]] = {}
        # (send_stmt, recv_fqn, trigger_var, phase, condition, assigns_snapshot)
        send_to_recv: list[tuple[SendStmt, str, str, int, Optional[Expr], dict]] = []
        send_to_recv_keys: set[tuple[int, str, str, int, int | None]] = set()

        for stmt, cond in flat_stmts:
            # Accumulate assigns as we go
            if isinstance(stmt, AssignStmt) and len(stmt.target) == 2:
                item_assigns[(stmt.target[0], stmt.target[1])] = stmt.expr
                continue
            # Single-target assigns to controller attributes → DEFINE alias.
            # E.g. "assign observedLevel := sensorRes.response" becomes
            # controller_observedLevel := volumeSensor_rsp_response.
            if (isinstance(stmt, AssignStmt) and len(stmt.target) == 1 and
                    not step_action):
                attr = stmt.target[0]
                smv_target = self._smv(ctrl_fqn + "::" + attr)
                smv_val = self._to_smv_with_accept_map(
                    stmt.expr, ctrl_fqn, accept_map)
                self._defines[smv_target] = smv_val
                continue
            if not isinstance(stmt, SendStmt):
                continue
            port_parts = stmt.port.split('.')
            top_port = port_parts[0]
            sub_port = '.'.join(port_parts[1:]) if len(port_parts) > 1 else None
            sender_dot = f"{ctrl_name}.{top_port}"
            peer_dot = rev_connect.get(sender_dot)
            if not peer_dot:
                continue
            peer_parts = peer_dot.split('.', 1)
            recv_inst_name = peer_parts[0]
            recv_port_name = peer_parts[1] if len(peer_parts) > 1 else None
            recv_fqn = f"{self.system}::{recv_inst_name}"
            if recv_fqn not in self._sm_instances:
                continue

            sent_type = local_items.get(stmt.item_name)
            if not sent_type:
                continue

            phase += 1

            recv_sm = self._sm_instances[recv_fqn]
            for trans in recv_sm.transitions:
                if not trans.trigger or not trans.trigger_port:
                    continue
                if recv_port_name and sub_port:
                    expected = f"{recv_port_name}.{sub_port}"
                    if trans.trigger_port != expected:
                        continue
                if not self._is_item_type_or_subtype(sent_type, trans.trigger):
                    continue

                ivar_name = self._trigger_ivar_name(
                    recv_fqn, trans.trigger_port, trans.trigger)
                phase_entry = (phase, cond)
                if phase_entry not in trigger_phases.setdefault(ivar_name, []):
                    trigger_phases[ivar_name].append(phase_entry)

                if trans.trigger_var:
                    send_key = (
                        id(stmt), recv_fqn, trans.trigger_var, phase,
                        id(cond) if cond is not None else None)
                    if send_key not in send_to_recv_keys:
                        send_to_recv_keys.add(send_key)
                        send_to_recv.append(
                            (stmt, recv_fqn, trans.trigger_var, phase, cond,
                             dict(item_assigns)))

                # Record phase effects for strengthening invariants.
                cond_smv = (self._to_smv_with_accept_map(cond, ctrl_fqn, accept_map)
                            if cond is not None else None)
                if trans.do_action:
                    for do_stmt in trans.do_action:
                        if isinstance(do_stmt, AssignStmt):
                            target_key = recv_fqn + "::" + "::".join(do_stmt.target)
                            if target_key in self._da_keys:
                                target_smv = self._smv(target_key)
                                val_smv = self._to_smv(do_stmt.expr, recv_fqn)
                                self._phase_effects.append({
                                    'phase': phase,
                                    'condition': cond_smv,
                                    'target_smv': target_smv,
                                    'value_smv': val_smv,
                                    'device_fqn': recv_fqn,
                                })
                                # Track response-item field writes as sensor
                                # reads.  A one-segment target is receiver
                                # state (for example amplifier.executedVoltage),
                                # not a sensor response snapshot and must not
                                # receive sensor-synchronisation invariants.
                                if len(do_stmt.target) > 1:
                                    self._sensor_read_phases[target_smv] = (
                                        phase, val_smv)

        self._scan_phase_count = phase

        # Build trigger IVAR DEFINEs (OR of all phase+condition pairs)
        for ivar_name, phases in trigger_phases.items():
            if ivar_name in self._bool_ivars:
                self._bool_ivars.remove(ivar_name)
            parts = []
            for ph, c in phases:
                if c is not None:
                    c_smv = self._to_smv_with_accept_map(c, ctrl_fqn, accept_map)
                    parts.append(f"(scan_phase = {ph} & {c_smv})")
                else:
                    parts.append(f"(scan_phase = {ph})")
            self._defines[ivar_name] = " | ".join(parts)

        # 3. Emit shouldRunPump DEFINEs from AttributeDeclStmts
        for stmt, _cond in flat_stmts:
            if isinstance(stmt, AttributeDeclStmt) and stmt.init_expr:
                smv_name = self._smv(f"{ctrl_fqn}::{stmt.name}")
                smv_expr = self._to_smv_with_accept_map(
                    stmt.init_expr, ctrl_fqn, accept_map)
                self._defines[smv_name] = smv_expr

        # 4. Couple trigger-var attribute IVARs (coilValue, coilAddress, etc.)
        #    Collect per-ivar (phase, condition, value) for case expressions.
        trigvar_entries: dict[str, list[tuple[int, Optional[Expr], str]]] = {}

        for send_stmt, recv_fqn, trigger_var, ph, cond, assigns_snap in send_to_recv:
            recv_smv = self._smv(recv_fqn)
            tv_prefix = f"{recv_smv}_{trigger_var}_"
            for ivar_name in list(self._real_ivars):
                if not ivar_name.startswith(tv_prefix):
                    continue
                attr_suffix = ivar_name[len(tv_prefix):]
                assign_expr = assigns_snap.get(
                    (send_stmt.item_name, attr_suffix))
                if assign_expr is not None:
                    # Assignments in an entry step are state updates at phase
                    # 0.  A send at a later scan phase must transmit that
                    # latched item field, not re-evaluate the RHS against a
                    # newer observation at the send phase.
                    item_target = (
                        f"{ctrl_fqn}::{send_stmt.item_name}::{attr_suffix}")
                    if step_action and item_target in self._sa_keys:
                        smv_val = self._smv(item_target)
                    else:
                        smv_val = self._to_smv_with_accept_map(
                            assign_expr, ctrl_fqn, accept_map)
                    trigvar_entries.setdefault(ivar_name, []).append(
                        (ph, cond, smv_val))

        # Emit trigger-var DEFINEs
        for ivar_name, entries in trigvar_entries.items():
            if ivar_name in self._real_ivars:
                self._real_ivars.remove(ivar_name)
            if len(entries) == 1:
                # Single assignment — simple DEFINE
                self._defines[ivar_name] = entries[0][2]
            else:
                # Multiple phases — case expression
                parts = []
                for ph, c, val in entries:
                    if c is not None:
                        c_smv = self._to_smv_with_accept_map(
                            c, ctrl_fqn, accept_map)
                        parts.append(f"scan_phase = {ph} & {c_smv} : {val}")
                    else:
                        parts.append(f"scan_phase = {ph} : {val}")
                case_body = "; ".join(parts)
                self._defines[ivar_name] = (
                    f"case {case_body}; TRUE : {entries[0][2]}; esac")

    def _find_device_response_item(self, device_fqn: str, response_type: str) -> Optional[str]:
        """Find the local item name used in a device's do-action or action body for a response type."""
        # Check state machine transitions
        sm = self._sm_instances.get(device_fqn)
        if sm:
            for trans in sm.transitions:
                if not trans.do_action:
                    continue
                for stmt in trans.do_action:
                    if isinstance(stmt, ItemDeclStmt):
                        if self._is_item_type_or_subtype(stmt.type_name, response_type):
                            return stmt.name
        # Check action bodies (for devices without state machines)
        inst = self.parser.part_instances.get(device_fqn)
        if inst:
            pdef = self.parser.part_defs.get(inst.part_type)
            if pdef:
                for action in pdef.actions:
                    for stmt in action.body:
                        if isinstance(stmt, ItemDeclStmt):
                            if self._is_item_type_or_subtype(stmt.type_name, response_type):
                                return stmt.name
        return None

    def _to_smv_with_accept_map(self, expr: Expr, context: str,
                                 accept_map: dict) -> str:
        """Translate expression to SMV, resolving accept-var refs via accept_map.

        accept_map maps accept var names to (device_smv, item_name), so
        volume1Res.response → volumeSensor1_rsp_response.
        """
        if isinstance(expr, LiteralExpr):
            v = expr.value
            if isinstance(v, bool):
                return "TRUE" if v else "FALSE"
            if isinstance(v, float) and v == int(v):
                return str(int(v))
            return str(v)
        elif isinstance(expr, RefExpr):
            # Check if first path element is an accept var
            if expr.path and expr.path[0] in accept_map:
                dev_smv, item_name = accept_map[expr.path[0]]
                suffix = "_".join(expr.path[1:]) if len(expr.path) > 1 else ""
                if suffix:
                    return f"{dev_smv}_{item_name}_{suffix}"
                return f"{dev_smv}_{item_name}"
            return self._resolve_ref(expr.path, context)
        elif isinstance(expr, BinaryExpr):
            op_map = {
                "+": "+", "-": "-", "*": "*", "/": "/",
                "==": "=", ">=": ">=", "<=": "<=", ">": ">", "<": "<",
                "and": "&", "or": "|", "implies": "->",
            }
            L = self._to_smv_with_accept_map(expr.left, context, accept_map)
            R = self._to_smv_with_accept_map(expr.right, context, accept_map)
            op = op_map.get(expr.op, expr.op)
            return f"({L} {op} {R})"
        elif isinstance(expr, UnaryExpr):
            V = self._to_smv_with_accept_map(expr.operand, context, accept_map)
            if expr.op == "not":
                return f"(!{V})"
            elif expr.op == "-":
                return f"(-{V})"
        elif isinstance(expr, TernaryExpr):
            C = self._to_smv_with_accept_map(expr.condition, context, accept_map)
            T = self._to_smv_with_accept_map(expr.true_expr, context, accept_map)
            F = self._to_smv_with_accept_map(expr.false_expr, context, accept_map)
            return f"(case {C} : {T}; TRUE : {F}; esac)"
        return "TRUE"

    # ------------------------------------------------------------------
    # Capacity / bounds helpers
    # ------------------------------------------------------------------

    def _capacity_for(self, level_key: str) -> int:
        """Find the capacity value for a level variable (e.g. feederTank1::currentLevel)."""
        cap_key = level_key.rsplit("::", 1)[0] + "::capacity"
        for p in self.parser.parameters:
            if p.qualified_name == cap_key:
                return int(p.value)
        return self._max_int  # fallback: use configured max

    def _init_for(self, key: str) -> str:
        """Find the initial value for a parameter key, formatted for its type."""
        if self._is_boolean(key):
            for p in self.parser.parameters:
                if p.qualified_name == key:
                    return "TRUE" if p.value else "FALSE"
            return "FALSE"
        use_real = self._needs_real(key)
        for p in self.parser.parameters:
            if p.qualified_name == key:
                v = p.value
                if use_real:
                    if isinstance(v, float) and v == int(v):
                        return f"{int(v)}.0"
                    if isinstance(v, int):
                        return f"{v}.0"
                    return _plain_decimal(v)
                return str(int(v)) if isinstance(v, float) else str(v)
        return "0.0" if use_real else "0"

    # ------------------------------------------------------------------
    # Undefined reference detection
    # ------------------------------------------------------------------

    def _collect_refs_in_expr(self, expr: Expr, context: str, refs: set[str]):
        """Collect all SMV names referenced in an expression."""
        if isinstance(expr, RefExpr):
            name = self._resolve_ref(expr.path, context)
            # Skip state comparisons (they resolve to 'state_var = X')
            if " = " not in name:
                refs.add(name)
        elif isinstance(expr, BinaryExpr):
            self._collect_refs_in_expr(expr.left, context, refs)
            self._collect_refs_in_expr(expr.right, context, refs)
        elif isinstance(expr, TernaryExpr):
            self._collect_refs_in_expr(expr.condition, context, refs)
            self._collect_refs_in_expr(expr.true_expr, context, refs)
            self._collect_refs_in_expr(expr.false_expr, context, refs)
        elif isinstance(expr, UnaryExpr):
            self._collect_refs_in_expr(expr.operand, context, refs)

    def _find_undefined_refs(self) -> set[str]:
        """Find SMV names referenced in expressions but not declared anywhere."""
        all_refs: set[str] = set()
        params_smv = {self._smv(p.qualified_name) for p in self.parser.parameters}
        sa_smv = {self._smv(k) for k in self._sa_keys}
        da_smv = {self._smv(k) for k in self._da_keys}
        ivar_smv = set(self._bool_ivars) | set(self._real_ivars)
        state_vars = {self._state_var(fqn) for fqn in self._sm_instances}
        declared = (set(self._defines.keys()) | params_smv | sa_smv | da_smv
                    | ivar_smv | state_vars | set(self._controlled.keys()))

        for sa in self._step_actions:
            self._collect_refs_in_expr(sa.expression, sa.context, all_refs)

        for attr in self.parser.derived_attributes:
            self._collect_refs_in_expr(attr.expression, attr.context, all_refs)

        return all_refs - declared

    # ------------------------------------------------------------------
    # SMV section generators
    # ------------------------------------------------------------------

    def _gen_var(self) -> list[str]:
        lines = ["VAR"]

        # State machine state variables (one per SM instance)
        # Skip single-state SMs — nuXmv collapses them to constants
        for inst_fqn, sm in self._sm_instances.items():
            if len(sm.states) < 2:
                continue
            state_var = self._state_var(inst_fqn)
            states = ", ".join(s.name for s in sm.states)
            lines.append(f"  {state_var} : {{{states}}};")

        # Step-action target variables
        for sa in self._step_actions:
            smv_n = self._smv(sa.target_key)
            if self._is_boolean(sa.target_key):
                lines.append(f"  {smv_n} : boolean;")
            elif self._needs_real(sa.target_key):
                lines.append(f"  {smv_n} : real;")
            else:
                upper = self._capacity_for(sa.target_key)
                lines.append(f"  {smv_n} : 0..{upper};")

        # Do-action controlled variables
        for key in sorted(self._da_keys):
            smv_n = self._smv(key)
            if self._is_boolean(key):
                lines.append(f"  {smv_n} : boolean;")
            elif self._needs_real(key):
                lines.append(f"  {smv_n} : real;")
            else:
                upper = self._capacity_for(key)
                lines.append(f"  {smv_n} : 0..{upper};")

        # Controlled booleans (from implies constraints, backward compat)
        for smv_n in sorted(self._controlled.keys()):
            lines.append(f"  {smv_n} : boolean;")

        # Scan phase counter (sequential action sub-stepping)
        if self._scan_phase_count > 0:
            lines.append(f"  scan_phase : 0..{self._scan_phase_count};")

        lines.extend(self._gen_hold_var())
        return lines

    def _gen_ivar(self) -> list[str]:
        if not self._bool_ivars and not self._real_ivars:
            return []
        lines = ["IVAR"]
        for name in self._bool_ivars:
            lines.append(f"  {name} : boolean;")
        for name in self._real_ivars:
            lines.append(f"  {name} : real;")
        return lines

    def _gen_frozenvar(self) -> list[str]:
        """Generate FROZENVAR declarations for #ScenarioInput parameters."""
        params = [p for p in self.parser.parameters
                  if p.qualified_name in self._scenario_input_keys
                  and p.qualified_name not in self._var_scenario_keys]
        if not params:
            return []
        lines = ["FROZENVAR"]
        for p in params:
            smv_n = self._smv(p.qualified_name)
            typ = "real" if self._is_real(p.qualified_name) else "integer"
            lines.append(f"  {smv_n} : {typ};")
        return lines

    def _gen_scenario_init(self) -> list[str]:
        """Generate INIT block from #ScenarioConstraint constraints."""
        if not self._scenario_constraints:
            return []
        parts = []
        for c in self._scenario_constraints:
            expr = c.expression
            if not expr and c.raw_text:
                try:
                    expr = ExpressionParser(c.raw_text).parse()
                except Exception:
                    pass
            if expr:
                smv_expr = self._to_smv(expr, c.context)
                parts.append(smv_expr)
        if not parts:
            return []
        return ["INIT", "  " + " &\n  ".join(parts) + ";"]

    def _gen_define(self) -> list[str]:
        lines = ["DEFINE"]

        # Constants from parameters (excluding VAR targets and FROZENVAR scenario inputs)
        for p in self.parser.parameters:
            if p.qualified_name in self._sa_keys or p.qualified_name in self._da_keys:
                continue
            if p.qualified_name in self._scenario_input_keys:
                continue
            smv_n = self._smv(p.qualified_name)
            if self._is_real(p.qualified_name):
                v = p.value
                val = f"{int(v)}.0" if isinstance(v, float) and v == int(v) else _plain_decimal(v)
            else:
                val = int(p.value) if isinstance(p.value, float) and p.value == int(p.value) else p.value
                if isinstance(val, float):
                    val = _plain_decimal(val)
            lines.append(f"  {smv_n} := {val};")

        # Computed expressions
        for smv_n, smv_expr in self._defines.items():
            lines.append(f"  {smv_n} := {smv_expr};")

        # Zero-define any flow-rate names that appear in dynamics expressions
        # but are not declared anywhere (e.g. an unconnected inlet port)
        undefined = self._find_undefined_refs()
        flow_rate_undefined = {n for n in undefined if "flowRate" in n}
        for n in sorted(flow_rate_undefined):
            lines.append(f"  {n} := 0;  -- unconnected port, defaults to zero")

        return lines

    def _gen_assign(self) -> list[str]:
        lines = ["ASSIGN"]

        # Determine the primary SM (for controlled-boolean init, backward compat)
        ctrl_fqn = self.parser.controller_part
        if ctrl_fqn and ctrl_fqn in self._sm_instances:
            primary_sm = self._sm_instances[ctrl_fqn]
        elif self._sm_instances:
            primary_sm = next(iter(self._sm_instances.values()))
        else:
            primary_sm = None

        # init() for state machine state variables (skip single-state SMs)
        for inst_fqn, sm in self._sm_instances.items():
            if len(sm.states) < 2:
                continue
            state_var = self._state_var(inst_fqn)
            lines.append(f"  init({state_var}) := {sm.initial_state};")

        # init() for step-action targets
        for sa in self._step_actions:
            if sa.target_key in self._var_scenario_keys:
                continue  # randomized start: set by the scenario INIT
            smv_n = self._smv(sa.target_key)
            val = self._init_for(sa.target_key)
            lines.append(f"  init({smv_n}) := {val};")

        # init() for do-action targets
        for key in sorted(self._da_keys):
            if key in self._var_scenario_keys:
                continue  # randomized start: set by the scenario INIT
            smv_n = self._smv(key)
            val = "FALSE" if self._is_boolean(key) else self._init_for(key)
            lines.append(f"  init({smv_n}) := {val};")

        # init() for controlled booleans (from primary SM initial state)
        if primary_sm:
            init_state = primary_sm.initial_state
            for smv_n in sorted(self._controlled.keys()):
                init_val = self._controlled[smv_n].get(init_state, False)
                lines.append(f"  init({smv_n}) := {'TRUE' if init_val else 'FALSE'};")

        # init/next for scan_phase counter (sequential action sub-stepping)
        if self._scan_phase_count > 0:
            n = self._scan_phase_count
            lines.append("  init(scan_phase) := 0;")
            lines.append("  next(scan_phase) :=")
            lines.append("    case")
            lines.append("      scan_phase = 0 & scan_fires : 1;")
            if n > 1:
                lines.append(
                    f"      scan_phase >= 1 & scan_phase < {n} : "
                    "scan_phase + 1;")
            lines.append(f"      scan_phase = {n} : 0;")
            lines.append("      TRUE : 0;")
            lines.append("    esac;")

        # next() for state machine transitions (skip single-state SMs)
        for inst_fqn, sm in self._sm_instances.items():
            if len(sm.states) < 2:
                continue
            state_var = self._state_var(inst_fqn)
            lines.append(f"  next({state_var}) :=")
            lines.append("    case")
            for trans in sm.transitions:
                cond_parts = [f"{state_var} = {trans.from_state}"]
                if trans.trigger:
                    cond_parts.append(
                        self._trigger_ivar_name(inst_fqn, trans.trigger_port, trans.trigger))
                if trans.guard:
                    cond_parts.append(f"({self._to_smv(trans.guard, inst_fqn)})")
                cond = " & ".join(cond_parts)
                lines.append(f"      {cond} : {trans.to_state};")
            lines.append(f"      TRUE : {state_var};")
            lines.append("    esac;")

        # next() for controlled booleans (backward compat, uses primary SM STATE_VAR)
        for smv_n in sorted(self._controlled.keys()):
            vals = self._controlled[smv_n]
            lines.append(f"  next({smv_n}) :=")
            lines.append("    case")
            for state_name, val in vals.items():
                smv_val = "TRUE" if val else "FALSE"
                lines.append(f"      next({self.STATE_VAR}) = {state_name} : {smv_val};")
            lines.append(f"      TRUE : {smv_n};")
            lines.append("    esac;")

        # next() for step-action targets (real: unclamped; integer: clamped case)
        # When sub-stepping is active, hold values during scan phases (only advance at phase 0)
        has_phases = self._scan_phase_count > 0
        held = self._continuous_hold_values()
        for sa in self._step_actions:
            smv_n = self._smv(sa.target_key)
            # Controller step expressions may refer to a locally accepted
            # item (for example reading.armAngleRadians).  Resolve that local
            # through the connected sender exactly as neural input bindings
            # and action-body sends do; otherwise an undefined
            # controller_reading_* identifier is emitted.
            accept_map = (getattr(self, '_accept_map', {})
                          if sa.context == self.parser.controller_part else {})
            new_val = held.get(sa.target_key) or (self._to_smv_with_accept_map(
                sa.expression, sa.context, accept_map)
                if accept_map else self._to_smv(sa.expression, sa.context))
            cond_smv = self._to_smv(sa.condition, sa.context, preserve_real_literals=
                any(sa.condition is c for c in self._scan_conditions.values())) if sa.condition else None
            if self._is_boolean(sa.target_key) or self._needs_real(sa.target_key):
                # Boolean and real targets: no clamping needed
                if has_phases or cond_smv:
                    lines.append(f"  next({smv_n}) :=")
                    lines.append("    case")
                    if has_phases:
                        lines.append(f"      scan_phase != 0 : {smv_n};")
                    if cond_smv:
                        # Conditional step-action (e.g. lastScanTimeSeconds)
                        phase0_cond = f"scan_phase = 0 & {cond_smv}" if has_phases else cond_smv
                        lines.append(f"      {phase0_cond} : ({new_val});")
                    else:
                        lines.append(f"      TRUE : ({new_val});")
                    lines.append(f"      TRUE : {smv_n};")
                    lines.append("    esac;")
                else:
                    lines.append(f"  next({smv_n}) := ({new_val});")
            else:
                # Integer targets: clamped to [0, upper]
                upper = self._capacity_for(sa.target_key)
                lines.append(f"  next({smv_n}) :=")
                lines.append("    case")
                if has_phases:
                    lines.append(f"      scan_phase != 0 : {smv_n};")
                if cond_smv:
                    phase0_cond = f"scan_phase = 0 & {cond_smv}" if has_phases else cond_smv
                    lines.append(f"      !({phase0_cond}) : {smv_n};")
                lines.append(f"      ({new_val}) < 0 : 0;")
                lines.append(f"      ({new_val}) > {upper} : {upper};")
                lines.append(f"      TRUE : ({new_val});")
                lines.append("    esac;")

        # next() for do-action targets (case expression over active transitions)
        da_branches: dict[str, list[tuple[str, str]]] = {}
        for inst_fqn, sm in self._sm_instances.items():
            state_var = self._state_var(inst_fqn)
            single = self._is_single_state(inst_fqn)
            for trans in sm.transitions:
                if not trans.do_action:
                    continue
                cond_parts: list[str] = [] if single else [f"{state_var} = {trans.from_state}"]
                if trans.trigger:
                    cond_parts.append(
                        self._trigger_ivar_name(inst_fqn, trans.trigger_port, trans.trigger))
                if trans.guard:
                    cond_parts.append(f"({self._to_smv(trans.guard, inst_fqn)})")
                cond = " & ".join(cond_parts) if cond_parts else "TRUE"
                for stmt in trans.do_action:
                    if isinstance(stmt, AssignStmt):
                        target_key = inst_fqn + "::" + "::".join(stmt.target)
                        if target_key not in self._da_keys:
                            continue
                        target_smv = self._smv(target_key)
                        val_smv = self._to_smv(stmt.expr, inst_fqn)
                        da_branches.setdefault(target_smv, []).append((cond, val_smv))

        for target_smv in sorted(da_branches.keys()):
            branches = da_branches[target_smv]
            lines.append(f"  next({target_smv}) :=")
            lines.append("    case")
            for cond, val in branches:
                lines.append(f"      {cond} : {val};")
            lines.append(f"      TRUE : {target_smv};")
            lines.append("    esac;")

        lines.extend(self._gen_hold_assign())
        return lines

    def _build_ir(self):
        """The model's STL IR: built by the generic SysML binding, written to
        the IR path (a temporary file when none is given) and parsed back, so
        the properties come from the IR file itself."""
        from clarity_dstl.bindings.sysml import _Model, build_spec_from_model
        from clarity_dstl.emit import emit_companion
        from clarity_dstl.parse import parse_companion
        spec = build_spec_from_model(_Model(Path(self.parser.file_path)), step_seconds=self._dt)
        if self._ir_path is not None:
            emit_companion(spec, self._ir_path)
            self.ir = parse_companion(self._ir_path)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.dstl.sysml"
                emit_companion(spec, path)
                self.ir = parse_companion(path)
        return self.ir

    def _gen_requirement_specs(self, declared_text: str, _spec) -> list[str]:
        """Every requirement property, from the STL IR; then the checks that
        each equals the extractor's direct translation."""
        from clarity_dstl.smv import SMVTranslation
        # The identifiers of the model written so far (its declarations), comments left out.
        code = re.sub(r"--[^\n]*", "", declared_text)
        t = SMVTranslation(self.ir, set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code)))
        # #Prohibition / #Obligation describe the inter-scan steady state, not
        # intra-scan transients: guarded with scan_phase = 0 under sub-stepping.
        guard = "scan_phase = 0 -> " if self._scan_phase_count > 0 else ""
        lines = ["-- Requirements, from the STL IR (the DSTL companion)", ""]
        checks = []
        held = set(self._held)
        sample = "scan_phase = 0" if self._scan_phase_count > 0 else "TRUE"
        for index, req in enumerate(self.parser.parsed_requirements):
            if "Completion" in req.metadata:
                # The task (a goal from the run's start, in the IR): checked once,
                # for the first sample. With the policy's outputs free here it
                # can hold only if every admissible run achieves it.
                if req.name not in t.goals:
                    raise ValueError(f"the STL IR has no goal for the task {req.name}")
                var, assign, prop = t.goal(req.name, sample, f"stl{index}")
                self._observer_var += [f"  -- {req.name}"] + var
                self._observer_assign += assign
                lines += [f"-- Requirement: {req.name}", _spec(prop), ""]
                self.ir_records.append(dict(requirement=req.name, kind="task", dstl=prop))
                continue
            if req.name in t.temporal:
                # STL operators: from the IR only, checked at each sample.
                var, assign, prop = t.observer(req.name, sample, f"stl{index}")
                self._observer_var += [f"  -- {req.name}"] + var
                self._observer_assign += assign
                lines += [f"-- Requirement: {req.name}", _spec(prop), ""]
                self.ir_records.append(dict(requirement=req.name, kind="temporal", dstl=prop))
                continue
            if req.name not in t.requirements:
                raise ValueError(f"the STL IR has no invariant for the requirement {req.name}")
            body = t.body(req.name)
            direct = self._to_smv(req.expression, req.context)
            lines += [f"-- Requirement: {req.name}", _spec(f"{guard}({body})"), ""]
            checks += [f"-- Requirement: {req.name} (IR = direct translation)", _spec(f"({direct}) <-> ({body})"), ""]
            self.ir_records.append(dict(requirement=req.name, kind=t.kind(req.name), dstl=body, extraction=direct))
            envelope = t.envelope(req.name, held)
            direct_interval = self._hold_interval(f"{guard}({direct})")
            if (envelope is None) != (direct_interval is None):
                raise ValueError(f"{req.name}: the IR and the direct translation disagree on its hold envelope")
            if envelope is not None:
                interval, used = envelope
                certified = " & ".join(f"{x}_hold_certified" for x in used)
                prop = f"({certified}) -> ({guard}({interval}))"
                name = f"{req.name} Throughout Each Hold"
                lines += [f"-- Requirement: {name}", _spec(prop), ""]
                checks += [f"-- Requirement: {name} (IR = direct translation)",
                           _spec(f"({direct_interval}) <-> ({prop})"), ""]
                self.ir_records.append(dict(requirement=name, kind="throughout each hold", dstl=prop,
                                            extraction=direct_interval))
        sources = {req.name for req in self.parser.parsed_requirements}
        for name in t.requirements:
            if name in sources:
                continue
            # The #NeuralRequirement bounds over each hold (holdMin/holdMax):
            # stated only in the IR, so there is no direct translation to check.
            holds = set()
            body = t.body(name, holds)
            if not holds:
                raise ValueError(f"the STL IR invariant {name} has no source requirement in the model")
            certified = " & ".join(f"{h}_hold_certified" for h in sorted(holds))
            for h in sorted(holds):
                if f"{h}_hold_certified" not in t.declared:
                    raise ValueError(f"{name}: the extraction declares no hold envelope for {h}")
            lines += [f"-- Requirement: {name}", _spec(f"({certified}) -> ({guard}({body}))"), ""]
            self.ir_records.append(dict(requirement=name, kind="throughout each hold", dstl=body))
        if checks:
            lines += ["-- Each IR property equals the extractor's direct translation", ""] + checks
        return lines

    def _gen_specs(self, declared_text: str = "") -> list[str]:
        lines = ["-- Verification properties", ""]

        if not self._sm_instances:
            return lines

        # Determine primary SM for controlled-boolean specs (backward compat)
        ctrl_fqn = self.parser.controller_part
        if ctrl_fqn and ctrl_fqn in self._sm_instances:
            primary_sm = self._sm_instances[ctrl_fqn]
        elif self._sm_instances:
            primary_sm = next(iter(self._sm_instances.values()))
        else:
            primary_sm = None

        # Use INVARSPEC when the model has real variables (k-induction required),
        # LTLSPEC G(...) otherwise (IC3 compatible).
        has_reals = self._dt_is_real or any(
            self._is_real(sa.target_key) for sa in self._step_actions)

        def _spec(body: str) -> str:
            return f"INVARSPEC {body}" if has_reals else f"LTLSPEC G({body})"

        # Safety: actuators follow state machine (controlled booleans, backward compat)
        if primary_sm and self._controlled:
            for state_name in [s.name for s in primary_sm.states]:
                parts_cond = []
                for smv_n, vals in sorted(self._controlled.items()):
                    if state_name in vals:
                        parts_cond.append(smv_n if vals[state_name] else f"!{smv_n}")
                if parts_cond:
                    body = " & ".join(parts_cond)
                    lines.append(f"-- When {state_name}: actuators match")
                    lines.append(_spec(f"{self.STATE_VAR} = {state_name} -> ({body})"))
                    lines.append("")

        # Safety: integer step-action targets stay within physical bounds
        for sa in self._step_actions:
            if not self._needs_real(sa.target_key) and not self._is_boolean(sa.target_key):
                smv_n = self._smv(sa.target_key)
                upper = self._capacity_for(sa.target_key)
                lines.append(f"-- {smv_n} never leaves its physical bounds")
                lines.append(_spec(f"{smv_n} >= 0 & {smv_n} <= {upper}"))
                lines.append("")

        # Requirements → INVARSPEC or LTLSPEC, through the STL IR.
        lines.extend(self._gen_requirement_specs(declared_text, _spec))

        # Phase 1f: placeholder spec per SM instance
        lines.append("-- TODO: additional verification properties")
        for inst_fqn in self._sm_instances:
            if self._is_single_state(inst_fqn):
                continue
            state_var = self._state_var(inst_fqn)
            lines.append(_spec("TRUE") + f"  -- placeholder for {state_var}")
        lines.append("")

        return lines

    # ------------------------------------------------------------------
    # Strengthening invariants for k-induction convergence
    # ------------------------------------------------------------------

    def _resolve_define_chain(self, smv_name: str) -> str:
        """Follow DEFINE aliases to find the underlying variable.

        E.g. volumeSensor1_tankConnection_reading_volumeMl
           → feederTank1_volumeSensorPort_reading_volumeMl
           → feederTank1_currentLevelMl  (a VAR, not a DEFINE → stop)
        """
        visited = set()
        cur = smv_name
        while cur in self._defines and cur not in visited:
            visited.add(cur)
            val = self._defines[cur]
            # Only follow simple name aliases (no operators, no case exprs)
            if val.isidentifier() or (val.replace('_', '').isalnum() and not val[0].isdigit()):
                cur = val
            else:
                break
        return cur

    def _gen_strengthening_invars(self) -> list[str]:
        """Generate strengthening INVARSPEC lines for k-induction convergence.

        These invariants encode implicit relationships that make the main
        properties inductive at low k values:
          1. Sensor-tank sync (after read phase, sensor = tank level)
          2. Non-negativity of step-action targets
          3. Actuator-condition ordering (after control phase, condition→state)
          4. Valve-pump coupling (pump running → valve open)
        """
        if self._scan_phase_count == 0:
            return []

        lines = ["", "-- Strengthening invariants (auto-generated for k-induction)"]
        max_phase = self._scan_phase_count
        sa_smv_names = {self._smv(k) for k in self._sa_keys}

        # 1. Sensor-tank sync: after sensor read phase, sensor = tank level.
        #    Only consider targets whose value source resolves to a step-action var
        #    (i.e., a physical quantity like tank level, not a coil command).
        for sensor_smv, (read_phase, value_source) in self._sensor_read_phases.items():
            # Trace the value source through DEFINEs to find the tank variable
            tank_var = self._resolve_define_chain(value_source)
            if tank_var not in sa_smv_names or tank_var == sensor_smv:
                continue
            lines.append(f"-- Sensor {sensor_smv} reads {tank_var} at phase {read_phase}")
            lines.append(
                f"INVARSPEC (scan_phase >= {read_phase + 1} & "
                f"scan_phase <= {max_phase}) -> "
                f"({sensor_smv} = {tank_var})")

        # 2. Non-negativity of integer step-action targets.  Integer targets
        #    are explicitly clamped to [0, capacity] by _gen_assigns, so this
        #    is a consequence of the emitted transition relation.  Real-valued
        #    targets (angles, rates, temperatures, etc.) have no such lower
        #    bound and must never receive this strengthening invariant.
        #    Skip variables monitored by a sensor — their non-negativity is
        #    not self-inductive for real-valued vars; H5 + bridge handle them.
        sensor_monitored_vars = set()
        for _s, (_, vs) in self._sensor_read_phases.items():
            resolved = self._resolve_define_chain(vs)
            if resolved in sa_smv_names:
                sensor_monitored_vars.add(resolved)
        for sa in self._step_actions:
            smv_n = self._smv(sa.target_key)
            if self._needs_real(sa.target_key) or self._is_boolean(sa.target_key):
                continue
            if smv_n in sensor_monitored_vars:
                continue
            lines.append(f"INVARSPEC {smv_n} >= 0")

        # 3. Actuator-condition ordering: after an actuator's "off" phase,
        #    if the condition is false, the actuator must be off.
        #    Detect "off" phases by finding negated conditions (e.g., (!shouldRunPump1)).
        #    Group phase effects by target and find the last "off" phase.
        from collections import defaultdict
        # target_smv → list of (phase, condition, value)
        target_effects: dict[str, list[tuple[int, Optional[str], str]]] = defaultdict(list)
        for eff in self._phase_effects:
            target_effects[eff['target_smv']].append(
                (eff['phase'], eff['condition'], eff['value_smv']))

        # The actuator helper invariants below (3-5) are boolean statements.
        target_keys = {self._smv(key): key for key in self._sa_keys | self._da_keys}

        def numeric_target(target_smv: str) -> bool:
            key = target_keys.get(target_smv)
            return key is not None and not self._is_boolean(key)

        for target_smv, effects in target_effects.items():
            # Skip sensor targets (already handled above)
            if target_smv in self._sensor_read_phases:
                tank_var = self._resolve_define_chain(
                    self._sensor_read_phases[target_smv][1])
                if tank_var in sa_smv_names:
                    continue

            # Find the "off" phase: the latest phase with a negated condition.
            # E.g., phase 5 has condition=(!controller_shouldRunPump1) → off
            # After phase 5, if !shouldRunPump1, then !pump1_isRunning.
            last_off_phase = -1
            off_cond = None
            off_val = None
            for phase, cond, val in effects:
                if cond is None:
                    continue
                # Detect negated condition: starts with (! or !
                cond_stripped = cond.strip()
                if (cond_stripped.startswith("(!") or
                        cond_stripped.startswith("!")):
                    if phase > last_off_phase:
                        last_off_phase = phase
                        off_cond = cond_stripped
                        off_val = val

            if 0 < last_off_phase < max_phase and off_cond:
                # Use last_off_phase + 1: at the send phase the actuator
                # still holds its OLD value; the new value takes effect
                # one phase later (next(target) receives the write).
                # Boolean actuators only: a numeric actuator (such as a
                # heater's output in watts) is not "off" by negation.
                if numeric_target(target_smv):
                    continue
                lines.append(
                    f"INVARSPEC (scan_phase >= {last_off_phase + 1} & "
                    f"scan_phase <= {max_phase} & "
                    f"{off_cond}) -> !{target_smv}")

        # 4. Actuator coupling: if two boolean do-action targets share the
        #    same controlling condition and the scan cycle always activates
        #    one before the other (and deactivates in reverse order), then
        #    the later one being on implies the earlier one is on.
        #    Derived purely from phase ordering and shared conditions —
        #    no naming heuristics needed.

        def _strip_negation(cond: str) -> tuple[str, bool]:
            """Return (base_condition, is_negated)."""
            c = cond.strip()
            if c.startswith("(!") and c.endswith(")"):
                return c[2:-1].strip(), True
            if c.startswith("!"):
                return c[1:].strip(), True
            return c, False

        # Collect per-target on/off phases grouped by base condition
        # target_smv → {base_cond → {'on': [phases], 'off': [phases]}}
        target_phase_info: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
            lambda: defaultdict(lambda: {'on': [], 'off': []}))

        for eff in self._phase_effects:
            cond = eff['condition']
            if cond is None:
                continue
            base_cond, is_neg = _strip_negation(cond)
            key = 'off' if is_neg else 'on'
            target_phase_info[eff['target_smv']][base_cond][key].append(eff['phase'])

        # For each pair of targets sharing a base condition, check ordering
        all_targets = [t for t in target_phase_info if not numeric_target(t)]
        for i, target_a in enumerate(all_targets):
            for target_b in all_targets[i + 1:]:
                # Find shared base conditions
                shared_conds = (set(target_phase_info[target_a].keys()) &
                                set(target_phase_info[target_b].keys()))
                for base_cond in shared_conds:
                    a_info = target_phase_info[target_a][base_cond]
                    b_info = target_phase_info[target_b][base_cond]
                    if not (a_info['on'] and b_info['on'] and
                            a_info['off'] and b_info['off']):
                        continue
                    # Check: A opens before B opens, and B closes before A closes
                    # → B being on implies A is on
                    if (max(a_info['on']) < min(b_info['on']) and
                            max(b_info['off']) < min(a_info['off'])):
                        lines.append(
                            f"-- Actuator coupling: {target_a} activates before "
                            f"{target_b}, deactivates after")
                        lines.append(
                            f"INVARSPEC {target_b} -> {target_a}")
                    # Check reverse: B opens before A opens, A closes before B closes
                    # → A being on implies B is on
                    elif (max(b_info['on']) < min(a_info['on']) and
                              max(a_info['off']) < min(b_info['off'])):
                        lines.append(
                            f"-- Actuator coupling: {target_b} activates before "
                            f"{target_a}, deactivates after")
                        lines.append(
                            f"INVARSPEC {target_a} -> {target_b}")

        # 5. Bidirectional policy-state synchronisation (H5).
        #    Parse the TRANS (neural_invar) to find equality conjuncts of the
        #    form  (expr) = ivar_name.  For each boolean IVAR that exclusively
        #    controls a do-action target, emit: scan_phase = 0 -> (target = expr).
        if self._neural_invar and self._scan_phase_count > 0:
            lines.append("")
            lines.append("-- H5: Bidirectional policy-state synchronisation")
            bool_ivar_set = set(self._bool_ivars)

            # Map boolean IVAR → its *exclusive* do-action target.
            # A target is exclusive if every phase-effect condition on it
            # (ignoring negation) is the same IVAR.
            # target_smv → set of controlling IVARs
            target_controllers: dict[str, set[str]] = defaultdict(set)
            for eff in self._phase_effects:
                cond = eff['condition']
                if not cond:
                    continue
                base, _ = _strip_negation(cond)
                if base in bool_ivar_set:
                    target_controllers[eff['target_smv']].add(base)
            ivar_to_target: dict[str, str] = {}
            for tgt, ivars in target_controllers.items():
                if len(ivars) == 1:
                    ivar_to_target[next(iter(ivars))] = tgt

            # Split TRANS into top-level conjuncts (balanced-paren aware).
            conjuncts = self._split_top_level_conjuncts(self._neural_invar)
            for conj in conjuncts:
                conj = conj.strip()
                # Strip outermost parens if balanced.
                if conj.startswith("(") and conj.endswith(")"):
                    inner = conj[1:-1]
                    depth = 0
                    balanced = True
                    for ch in inner:
                        if ch == '(':
                            depth += 1
                        elif ch == ')':
                            depth -= 1
                            if depth < 0:
                                balanced = False
                                break
                    if balanced and depth == 0:
                        conj = inner
                # Look for  (lhs) = rhs  where rhs is a boolean IVAR.
                # Find the last top-level '=' that is not '<=' or '>=' or '!='.
                eq_pos = self._find_top_level_eq(conj)
                if eq_pos < 0:
                    continue
                lhs = conj[:eq_pos].strip()
                rhs = conj[eq_pos + 1:].strip()
                # Normalise: ensure the IVAR is on the RHS.
                if lhs in bool_ivar_set and rhs not in bool_ivar_set:
                    lhs, rhs = rhs, lhs
                if rhs not in bool_ivar_set:
                    continue
                # Skip conjuncts where both sides are IVARs (e.g. pump = valve).
                if lhs in bool_ivar_set:
                    continue
                target = ivar_to_target.get(rhs)
                if not target or numeric_target(target):
                    continue
                lines.append(
                    f"INVARSPEC scan_phase = 0 -> "
                    f"({target} = ({lhs}))")

        # 6. Bridge invariant: level <= last sensor reading (drain-only tanks).
        #    For each sensor-tank pair from H1, if the tank's inlet flow rate
        #    resolves to 0 (unconnected port), the Euler step can only drain.
        #    After the first scan, tank level <= sensor reading at phase 0.
        if self._scan_phase_count > 0:
            # Find the lastScanTime SMV variable for the time guard.
            time_guard = None
            for sa in self._step_actions:
                smv_n = self._smv(sa.target_key)
                if "lastScanTime" in smv_n:
                    time_guard = smv_n
                    break

            if time_guard:
                bridge_lines = []
                for sensor_smv, (read_phase, value_source) in self._sensor_read_phases.items():
                    tank_var = self._resolve_define_chain(value_source)
                    if tank_var not in sa_smv_names or tank_var == sensor_smv:
                        continue
                    # Check if the tank's inlet flow rate is zero (unconnected).
                    # Convention: inlet port DEFINE name contains "inlet_flowRate"
                    # and resolves to 0.
                    # Find the step-action for this tank to inspect its expression.
                    inlet_is_zero = False
                    for ref_name, ref_val in self._defines.items():
                        if (tank_var.rsplit("_", 1)[0] in ref_name and
                                "inlet" in ref_name and "flowRate" in ref_name and
                                ref_val.strip() == "0"):
                            inlet_is_zero = True
                            break
                    # Also check zero-defined flow rates (unconnected ports).
                    if not inlet_is_zero:
                        undef = self._find_undefined_refs()
                        for n in undef:
                            if (tank_var.rsplit("_", 1)[0] in n and
                                    "inlet" in n and "flowRate" in n):
                                inlet_is_zero = True
                                break
                    if inlet_is_zero:
                        bridge_lines.append(
                            f"INVARSPEC (scan_phase = 0 & {time_guard} > 0) -> "
                            f"({tank_var} <= {sensor_smv})")
                if bridge_lines:
                    lines.append("")
                    lines.append("-- Bridge: drain-only tank level <= last sensor reading")
                    lines.extend(bridge_lines)

        # 7. FROZENVAR constraint promotion (H6).
        #    INIT constraints on FROZENVARs hold in all reachable states but are
        #    invisible to k-induction's inductive step.  Re-emit them as INVARSPEC.
        if self._scenario_input_keys:
            # Only true constants: a randomized start state changes after INIT.
            frozen_smv = {self._smv(k) for k in self._scenario_input_keys - self._var_scenario_keys}
            frozen_invars = []
            for c in self._scenario_constraints:
                expr = c.expression
                if not expr and c.raw_text:
                    try:
                        expr = ExpressionParser(c.raw_text).parse()
                    except Exception:
                        pass
                if not expr:
                    continue
                # Flatten top-level conjunctions into individual constraints
                # so each becomes a separate INVARSPEC conjunct.
                atoms = self._flatten_conjunction(expr)
                for atom in atoms:
                    smv_expr = self._to_smv(atom, c.context)
                    # Check that the constraint only references FROZENVARs.
                    import re as _re_frozen
                    refs = set(_re_frozen.findall(r'\b([a-zA-Z_]\w*)\b', smv_expr))
                    non_kw = refs - {'TRUE', 'FALSE', 'case', 'esac', 'next', 'init'}
                    if non_kw and non_kw <= frozen_smv:
                        frozen_invars.append(smv_expr)
            if frozen_invars:
                lines.append("")
                lines.append("-- H6: FROZENVAR constraint promotion")
                for fi in frozen_invars:
                    lines.append(f"INVARSPEC {fi}")

        return lines

    @staticmethod
    def _flatten_conjunction(expr: Expr) -> list[Expr]:
        """Recursively flatten a top-level 'and' (==) conjunction into atoms."""
        if isinstance(expr, BinaryExpr) and expr.op in ('and', '&&', '&'):
            return (SMVGenerator._flatten_conjunction(expr.left) +
                    SMVGenerator._flatten_conjunction(expr.right))
        return [expr]

    @staticmethod
    def _split_top_level_conjuncts(expr: str) -> list[str]:
        """Split an SMV expression on top-level '&' operators."""
        parts = []
        depth = 0
        start = 0
        for i, ch in enumerate(expr):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif ch == '&' and depth == 0:
                parts.append(expr[start:i].strip())
                start = i + 1
        parts.append(expr[start:].strip())
        return parts

    @staticmethod
    def _find_top_level_eq(expr: str) -> int:
        """Find the position of the last top-level '=' in *expr* that is not
        part of ``<=``, ``>=``, or ``!=``.  Returns -1 if none found."""
        depth = 0
        pos = -1
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif ch == '=' and depth == 0:
                # Check it's not <=, >=, !=
                prev = expr[i - 1] if i > 0 else ''
                nxt = expr[i + 1] if i + 1 < len(expr) else ''
                if prev not in ('<', '>', '!') and nxt != '=':
                    pos = i
            i += 1
        return pos

    # ------------------------------------------------------------------
    # Top-level generation
    # ------------------------------------------------------------------

    def generate(self) -> str:
        parts = [
            "-- Auto-generated nuXmv SMV model",
            f"-- Source: {_shown_source(self.parser.file_path)}",
            "",
            "MODULE main",
        ]
        # Before IVAR declaration: a nonlinear hold declares its free next values.
        self._continuous_hold_values()
        parts.extend(self._gen_var())

        frozen = self._gen_frozenvar()
        if frozen:
            parts.append("")
            parts.extend(frozen)

        ivar = self._gen_ivar()
        if ivar:
            parts.append("")
            parts.extend(ivar)

        parts.append("")
        parts.extend(self._gen_define())

        scenario_init = self._gen_scenario_init()
        if scenario_init:
            parts.append("")
            parts.extend(scenario_init)

        if self._neural_invar:
            parts.append("")
            # Use TRANS (not INVAR) because the constraint references IVARs.
            # INVAR cannot mention input variables; TRANS constrains
            # valid (state, input) pairs at each transition step.
            parts.append("TRANS")
            parts.append(f"  {self._neural_invar};")
        if self._held:
            parts.append("")
            parts.extend(self._gen_hold_trans())
        parts.append("")
        parts.extend(self._gen_assign())
        parts.append("")

        self._build_ir()
        spec_lines = self._gen_specs("\n".join(parts))
        if self._observer_var:
            parts += ["-- Observers of the temporal requirements (STL operators): the",
                      "-- formula's atemporal parts at earlier samples; they constrain nothing.",
                      "VAR"] + self._observer_var + ["ASSIGN"] + self._observer_assign + [""]
        strength_lines = self._gen_strengthening_invars()

        # Check for the // generate-combined-invariants pragma.
        combine = self.parser.content.lstrip().startswith(
            "// generate-combined-invariants")

        if combine:
            # Extract INVARSPEC bodies, conjoin into one INVARSPEC.
            # Keep non-INVARSPEC lines (comments, LTLSPEC) as-is.
            conjuncts: list[str] = []
            comment_lines: list[str] = []
            for line in spec_lines + strength_lines:
                stripped = line.strip()
                if stripped.startswith("INVARSPEC "):
                    body = stripped[len("INVARSPEC "):]
                    conjuncts.append(body)
                    comment_lines.append(f"-- {stripped}")
                elif stripped.startswith("LTLSPEC "):
                    # Cannot combine LTLSPEC into INVARSPEC; keep separate.
                    parts.append(line)
                else:
                    comment_lines.append(line)

            if conjuncts:
                parts.extend(comment_lines)
                parts.append("")
                parts.append(
                    "-- Combined INVARSPEC (all strengthening + requirements)")
                parts.append("INVARSPEC")
                for i, c in enumerate(conjuncts):
                    prefix = "  " if i == 0 else "  & "
                    parts.append(f"{prefix}({c})")
        else:
            parts.extend(spec_lines)
            parts.extend(strength_lines)

        return "\n".join(parts) + "\n"


# =============================================================================
# CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Translate a SysML v2 model to nuXmv SMV for model checking."
    )
    ap.add_argument("model_file", help="Path to the SysML v2 model file")
    ap.add_argument("-o", "--output", help="Output SMV file (default: stdout)")
    ap.add_argument("--dt", default="1", help="Time step for Euler integration (default: 1)")
    ap.add_argument("--max-int", type=int, default=2147483647,
                    help="Upper bound for integer ranges (default: 2147483647)")
    ap.add_argument("--ir", help="Output STL IR (DSTL companion) file; its per-property record is "
                                 "written beside it as .json (default with -o: <output>.dstl.sysml)")
    args = ap.parse_args()

    if not Path(args.model_file).exists():
        print(f"Error: model file not found: {args.model_file}", file=sys.stderr)
        return 1

    try:
        from runtime_backends import runtime_bindings
        if runtime_bindings(args.model_file):
            raise ValueError("native runtime services have no sound SMV translation; "
                             "refusing to emit a surrogate proof")
        parser = SysMLParser(args.model_file)
        parser.parse()
    except Exception as e:
        print(f"Error parsing model: {e}", file=sys.stderr)
        return 1

    ir = Path(args.ir) if args.ir else (Path(args.output).with_suffix(".dstl.sysml") if args.output else None)
    try:
        gen = SMVGenerator(parser, dt=args.dt, max_int=args.max_int, ir_path=ir)
        smv = gen.generate()
    except ValueError as e:
        print(f"Error translating model: {e}", file=sys.stderr)
        return 1
    if ir is not None:
        ir.with_suffix(".json").write_text(json.dumps(gen.ir_records, indent=1) + "\n")

    if args.output:
        Path(args.output).write_text(smv)
        print(f"Wrote {args.output}")
    else:
        print(smv, end="")

    return 0


if __name__ == "__main__":
    sys.exit(main())
