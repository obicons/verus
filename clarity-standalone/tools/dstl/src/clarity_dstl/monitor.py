"""NumPy DSTL evaluation for the pipeline (2026-11-17).

The pipeline is NumPy only, so it cannot use the PyTorch backend (backend.py).
This module evaluates the same saved formula graph with the same exact
semantics (backend.py's exact truth and exact robustness; no smoothing):
  - comparisons Le/Ge/Lt/Gt: truth with the stored strictness, robustness
    (b-a)/scale for Le/Lt and (a-b)/scale for Ge/Gt;
  - And/Or: min/max and conjunction/disjunction; Not: negation;
  - Always/Eventually over [a, b] seconds: offsets ceil(a/h)..floor(b/h),
    both ends included; min/max and all/any over the window;
  - Prop (a Boolean signal): its value, robustness +1 or -1;
  - Globally: Always over the whole trace (no time bound); on a finite trace
    it is false once its operand fails and unknown otherwise.

Monitor evaluates a trace online, one sample at a time, three-valued (true,
false, unknown while the needed future has not been observed). It supports the
formula shapes the generic extractor emits (every temporal node's operand is
atemporal or one Always/Eventually over an atemporal formula; no Until):
the root is a conjunction of conjuncts, each either an invariant
(Always from 0, or Globally, over an atemporal formula) or a goal (anything
else). The OBLIGATIONS conjunct (the model's #Obligation requirements) is
verified by nuXmv but not monitored: the run-time questions below concern the
other invariants and the goals, and only their signals are read.
The TEMPORAL conjunct (requirements written with the STL operators) is
observed: Always from 0 (or Globally) over a Boolean combination of atemporal
formulas and Always/Eventually/Until nodes over atemporal formulas. Until is
inclusive: Until[a,b](p, q) holds at k when q holds at some k+j, a <= j <= b,
and p at every k+i, 0 <= i <= j (backend.py's semantics); robustness
max_j min(r_q(k+j), min_i r_p(k+i)). Its verdicts are reported by
temporal_report() and never enter unsafe_now, margin_now,
violated_requirements_now or the goals.
"""
from __future__ import annotations

from fractions import Fraction
from decimal import Decimal
import math

import numpy as np

from .contracts import FormulaSpec, OBLIGATIONS, TEMPORAL as OBSERVED
from .parse import validate_spec

TEMPORAL = ('Always', 'Eventually', 'Until', 'Globally')
ATOMS = ('Le', 'Ge', 'Lt', 'Gt')
REQUIREMENT_ATOMS = ATOMS + ('Prop',)


class Monitor:
    def __init__(self, spec: FormulaSpec, capacity: int):
        validate_spec(spec)
        self.spec = spec
        self.nodes = spec.node_map()
        self.period = Fraction(Decimal(spec.step_duration_seconds))
        self.windows = {}
        for n in spec.nodes:
            if n.kind == 'Globally':
                self.windows[n.id] = (0, math.inf)
            elif n.kind in TEMPORAL:
                a = math.ceil(Fraction(Decimal(n.lower)) / self.period)
                b = math.floor(Fraction(Decimal(n.upper)) / self.period)
                if a > b:
                    raise ValueError(f'window for {n.id} contains no trace value')
                self.windows[n.id] = (a, b)
        self.atemporal = {}
        for n in spec.nodes:
            self._is_atemporal(n.id)
        root = self.nodes[spec.root]
        self.conjuncts = self._conjuncts(spec.root)
        self.invariants, self.goals, self.observed = [], [], []
        for c in self.conjuncts:
            n = self.nodes[c]
            if c == OBSERVED:
                if n.kind not in ('Always', 'Globally') or self.windows[c][0] != 0:
                    raise ValueError(f'{c} must be Always from 0 or Globally')
                self.observed.append(c)
            elif n.kind in ('Always', 'Globally') and self.windows[c][0] == 0 and self.atemporal[n.operands[0]]:
                self.invariants.append(c)
            else:
                self.goals.append(c)
        for n in spec.nodes:
            if n.kind == 'Globally' and n.id not in self.observed and (
                    n.id not in self.invariants or not self.atemporal[n.operands[0]]):
                raise ValueError(f'{n.id}: Globally is supported only as a conjunct over an atemporal formula')
        self.monitored = [c for c in self.invariants if c != OBLIGATIONS]
        reach = set()

        def visit(i):
            if i not in reach:
                reach.add(i)
                for o in self.nodes[i].operands:
                    visit(o)
        for c in self.monitored + self.goals:
            visit(c)
        for n in spec.nodes:
            if n.kind == 'Until' and n.id in reach:
                raise ValueError('the NumPy monitor evaluates Until only in observed (STL operator) requirements')
        # The atemporal formulas whose values are tracked over time.
        tracked = set()
        for n in spec.nodes:
            if n.kind in TEMPORAL and n.id in reach:
                op = n.operands[0]
                if self.atemporal[op]:
                    tracked.add(op)
                elif self.nodes[op].kind in TEMPORAL and self.atemporal[self.nodes[op].operands[0]]:
                    tracked.add(self.nodes[op].operands[0])
                else:
                    raise ValueError(f'{n.id}: nesting deeper than one temporal level is not supported')
        # Each invariant's operand is a conjunction of source requirements: its
        # leaves (one requirement each) are tracked to name what fails.
        self.requirement_leaves = {}
        for c in self.monitored:
            for leaf in self._leaves(self.nodes[c].operands[0]):
                names = self._requirements(leaf)
                self.requirement_leaves[leaf] = ', '.join(sorted(names))
                tracked.add(leaf)
        inner = {n.operands[0] for n in spec.nodes if n.kind in TEMPORAL and n.id in reach
                 and self.nodes[n.operands[0]].kind in TEMPORAL}
        # The observed requirements: their leaves, the atemporal formulas and
        # the inner temporal nodes they combine.
        self.observed_leaves = {}
        for c in self.observed:
            for leaf in self._leaves(self.nodes[c].operands[0]):
                self.observed_leaves[leaf] = ', '.join(sorted(self._requirements(leaf)))
                self._observed_parts(leaf, tracked, inner)
            visit(c)
        self.tracked = sorted(tracked)
        self.inner = sorted(inner)
        self.signals = sorted(n.id for n in spec.nodes if n.kind in ('Signal', 'Prop') and n.id in reach)
        self.paths = {i: self.nodes[i].source_path for i in self.signals}
        self.atoms = [n.id for n in spec.nodes if n.kind in REQUIREMENT_ATOMS and n.id in reach]
        self._compile()
        self.capacity = int(capacity)
        self.truth = {i: np.zeros(self.capacity, bool) for i in self.tracked + self.inner}
        self.robust = {i: np.zeros(self.capacity) for i in self.tracked + self.inner}
        self.decided = {i: np.zeros(self.capacity, bool) for i in self.inner}
        self.n = 0
        self.last_atoms = {}
        self._reset_observed()

    def _reset_observed(self):
        # Per observed leaf: the next index to decide, the decided count, the
        # first false index and the lowest robustness decided so far.
        self._observed = {leaf: dict(next=0, false_at=None, robustness=None) for leaf in self.observed_leaves}

    # -- structure ---------------------------------------------------------
    def _observed_parts(self, i, tracked, inner):
        """Walk an observed formula's Boolean structure down to its atemporal
        formulas (tracked) and its temporal nodes over atemporal formulas (inner)."""
        n = self.nodes[i]
        if self.atemporal[i]:
            tracked.add(i)
        elif n.kind in ('And', 'Or', 'Not'):
            for o in n.operands:
                self._observed_parts(o, tracked, inner)
        elif n.kind in ('Always', 'Eventually', 'Until') and all(self.atemporal[o] for o in n.operands):
            inner.add(i)
            tracked.update(n.operands)
        else:
            raise ValueError(f'{i}: an observed requirement may nest one temporal level only')

    def _is_atemporal(self, i):
        if i in self.atemporal:
            return self.atemporal[i]
        n = self.nodes[i]
        value = n.kind not in TEMPORAL and all(self._is_atemporal(o) for o in n.operands)
        self.atemporal[i] = value
        return value

    def _requirements(self, i):
        n = self.nodes[i]
        if n.kind in REQUIREMENT_ATOMS:
            return {n.source_requirement} if n.source_requirement else set()
        return set().union(*(self._requirements(o) for o in n.operands)) if n.operands else set()

    def _leaves(self, i):
        n = self.nodes[i]
        if n.kind == 'And' and len(self._requirements(i)) > 1:
            return self._leaves(n.operands[0]) + self._leaves(n.operands[1])
        return [i]

    def _conjuncts(self, i):
        n = self.nodes[i]
        if n.kind == 'And':
            return self._conjuncts(n.operands[0]) + self._conjuncts(n.operands[1])
        return [i]

    def _compile(self):
        """One generated function: signal values -> (truth, robustness) of every
        tracked atemporal formula and every comparison at one sample."""
        lines, emitted = [], set()

        def emit(i):
            if i in emitted:
                return
            n = self.nodes[i]
            for o in n.operands:
                emit(o)
            k = n.kind
            if k == 'Signal':
                lines.append(f'    e_{i} = s[{i!r}]')
            elif k == 'Prop':
                lines.append(f'    t_{i} = bool(s[{i!r}]); r_{i} = 1.0 if t_{i} else -1.0')
            elif k in ('Parameter', 'Literal'):
                lines.append(f'    e_{i} = {float(Decimal(n.value))!r}')
            elif k in ('Add', 'Sub', 'Mul', 'Div'):
                op = {'Add': '+', 'Sub': '-', 'Mul': '*', 'Div': '/'}[k]
                lines.append(f'    e_{i} = e_{n.operands[0]} {op} e_{n.operands[1]}')
            elif k == 'Abs':
                lines.append(f'    e_{i} = abs(e_{n.operands[0]})')
            elif k in ATOMS:
                a, b = n.operands
                scale = float(Decimal(n.scale))
                rel = {'Le': '<=', 'Ge': '>=', 'Lt': '<', 'Gt': '>'}[k]
                diff = f'(e_{b} - e_{a})' if k in ('Le', 'Lt') else f'(e_{a} - e_{b})'
                lines.append(f'    r_{i} = {diff} / {scale!r}; t_{i} = e_{a} {rel} e_{b}')
            elif k in ('And', 'Or'):
                a, b = n.operands
                fn, bo = ('min', 'and') if k == 'And' else ('max', 'or')
                lines.append(f'    r_{i} = {fn}(r_{a}, r_{b}); t_{i} = t_{a} {bo} t_{b}')
            elif k == 'Not':
                lines.append(f'    r_{i} = -r_{n.operands[0]}; t_{i} = not t_{n.operands[0]}')
            else:
                raise AssertionError(k)
            emitted.add(i)
        for i in self.tracked + self.atoms:
            emit(i)
        out = ', '.join(f'{i!r}: (t_{i}, r_{i})' for i in self.tracked + self.atoms)
        source = 'def sample(s):\n' + '\n'.join(lines) + f'\n    return {{{out}}}\n'
        namespace = {}
        exec(compile(source, f'<dstl {self.spec.name}>', 'exec'), namespace)
        self._sample = namespace['sample']

    def reset(self):
        """Start a new trace (the compiled formula is kept)."""
        for a in (*self.truth.values(), *self.robust.values(), *self.decided.values()):
            a[:] = 0
        self.n = 0
        self.last_atoms = {}
        self._reset_observed()

    # -- online evaluation ---------------------------------------------------
    def observe(self, values):
        """Add one sample: values maps every Signal node id to a float."""
        if self.n >= self.capacity:
            raise ValueError('trace longer than the monitor capacity')
        point = self._sample(values)
        k = self.n
        for i in self.tracked:
            self.truth[i][k], self.robust[i][k] = point[i]
        self.last_atoms = {i: point[i] for i in self.atoms}
        self.n += 1
        # Inner temporal nodes (Always/Eventually over an atemporal formula):
        # decide every index whose window is now complete.
        for i in self.inner:
            a, b = self.windows[i]
            j = self.n - 1 - b
            if j >= 0 and not self.decided[i][j]:
                if self.nodes[i].kind == 'Until':
                    self.truth[i][j], self.robust[i][j] = self._until(i, j, a, b)
                    self.decided[i][j] = True
                    continue
                op = self.nodes[i].operands[0]
                window_t = self.truth[op][j + a:j + b + 1]
                window_r = self.robust[op][j + a:j + b + 1]
                always = self.nodes[i].kind == 'Always'
                self.truth[i][j] = window_t.all() if always else window_t.any()
                self.robust[i][j] = window_r.min() if always else window_r.max()
                self.decided[i][j] = True
        self._decide_observed()

    def _until(self, i, j, a, b):
        hold, goal = self.nodes[i].operands
        truth, robust = False, -math.inf
        prefix_t, prefix_r = True, math.inf
        for d in range(b + 1):
            prefix_t = prefix_t and bool(self.truth[hold][j + d])
            prefix_r = min(prefix_r, float(self.robust[hold][j + d]))
            if d >= a:
                truth = truth or (prefix_t and bool(self.truth[goal][j + d]))
                robust = max(robust, min(prefix_r, float(self.robust[goal][j + d])))
        return truth, robust

    def _value(self, i, k):
        """(known, truth, robustness) of an observed formula at index k."""
        n = self.nodes[i]
        if i in self.decided:
            return bool(self.decided[i][k]), bool(self.truth[i][k]), float(self.robust[i][k])
        if self.atemporal[i]:
            return k < self.n, bool(self.truth[i][k]), float(self.robust[i][k])
        parts = [self._value(o, k) for o in n.operands]
        if not all(p[0] for p in parts):
            # Decided once every part is, so that truth and robustness are
            # final together: at most the longest window late, never early.
            return False, False, 0.0
        if n.kind == 'Not':
            return True, not parts[0][1], -parts[0][2]
        if n.kind == 'And':
            return True, all(p[1] for p in parts), min(p[2] for p in parts)
        return True, any(p[1] for p in parts), max(p[2] for p in parts)

    def _decide_observed(self):
        for leaf, state in self._observed.items():
            while state['next'] < self.n:
                known, truth, robust = self._value(leaf, state['next'])
                if not known:
                    break
                if not truth and state['false_at'] is None:
                    state['false_at'] = state['next']
                state['robustness'] = robust if state['robustness'] is None else min(state['robustness'], robust)
                state['next'] += 1

    def verdict(self, i=None, at=0):
        """'true', 'false' or 'unknown' for node i at index `at` on the trace so far."""
        i = self.spec.root if i is None else i
        n = self.nodes[i]
        if n.kind == 'And' or n.kind == 'Or':
            v = [self.verdict(o, at) for o in n.operands]
            if n.kind == 'And':
                return 'false' if 'false' in v else 'true' if all(x == 'true' for x in v) else 'unknown'
            return 'true' if 'true' in v else 'false' if all(x == 'false' for x in v) else 'unknown'
        if n.kind == 'Not':
            v = self.verdict(n.operands[0], at)
            return {'true': 'false', 'false': 'true'}.get(v, 'unknown')
        if self.atemporal[i]:
            if at >= self.n:
                return 'unknown'
            if i in self.truth:
                return 'true' if self.truth[i][at] else 'false'
            raise ValueError(f'{i} is not tracked')
        a, b = self.windows[i]
        op = n.operands[0]
        lo, hi = at + a, at + b
        if op in self.inner:
            known = self.decided[op][lo:min(hi, self.n - 1) + 1]
            values = self.truth[op][lo:min(hi, self.n - 1) + 1]
        else:
            stop = min(hi, self.n - 1) + 1
            values = self.truth[op][lo:stop] if lo < stop else np.zeros(0, bool)
            known = np.ones(len(values), bool)
        complete = hi <= self.n - 1 and known.all() and len(known) == hi - lo + 1
        if n.kind in ('Always', 'Globally'):
            if (known & ~values).any():
                return 'false'
            return 'true' if complete else 'unknown'
        if (known & values).any():
            return 'true'
        return 'false' if complete else 'unknown'

    # -- the pipeline's questions ---------------------------------------------
    def unsafe_now(self):
        """An invariant fails at the newest sample."""
        return any(not self.truth[self.nodes[c].operands[0]][self.n - 1] for c in self.monitored)

    def margin_now(self):
        """The smallest invariant robustness at the newest sample."""
        return min(float(self.robust[self.nodes[c].operands[0]][self.n - 1]) for c in self.monitored)

    def violated_requirements_now(self):
        """The source requirements (invariant leaves) that fail at the newest sample."""
        return sorted({name for leaf, name in self.requirement_leaves.items() if not self.truth[leaf][self.n - 1]})

    def goals_met(self):
        return bool(self.goals) and all(self.verdict(g) == 'true' for g in self.goals)

    def temporal_report(self):
        """For each observed (STL operator) requirement: its STL verdict on the
        trace so far ('false' once some index fails; 'true' when every index is
        decided and holds; otherwise 'unknown'), the lowest robustness over the
        decided indices, how many indices are decided and still pending, and
        the time of the first failing index. Observation only."""
        out = {}
        for leaf, name in self.observed_leaves.items():
            st = self._observed[leaf]
            status = 'false' if st['false_at'] is not None else 'true' if st['next'] == self.n else 'unknown'
            out[name] = dict(status=status, robustness=st['robustness'], decided=st['next'],
                             pending=self.n - st['next'],
                             first_violation_seconds=None if st['false_at'] is None
                             else float(st['false_at'] * self.period))
        return out

    def goals_failed(self):
        return any(self.verdict(g) == 'false' for g in self.goals)
