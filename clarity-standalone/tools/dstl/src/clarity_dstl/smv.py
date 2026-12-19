"""nuXmv properties from the STL IR (the DSTL companion), 2026-11-29.

The extractor (sysml-models/mc-extract.py) builds the IR from the SysML model
and calls this module for every requirement property of the SMV model it
writes. Each invariant conjunct of the IR's root, Always from 0 or Globally
over a formula with no temporal operator, holds one source requirement per
leaf. A requirement becomes one state formula over the SMV model's variables:
  - comparisons keep their relation and strictness, And/Or/Not become & | !,
    a Prop (Boolean signal) is its variable;
  - a Signal or Parameter with source path system.part.attr is the SMV
    identifier part_attr (a Parameter the model does not declare is its value);
  - a '<path>@holdMin' / '@holdMax' Signal (the extreme of a state over the
    hold the decision starts) is the extraction's hold envelope
    <x>_hold_low / <x>_hold_high, under <x>_hold_certified;
  - the time bound is dropped: nuXmv proves the formula in every reachable
    state, which implies it over [0, T].
`envelope` gives the same formula over the hold envelopes of the given states
(the requirement throughout each hold): a held state compared directly becomes
its envelope bound on the side the comparison constrains.
The robustness scales play no part: model checking uses truth values only.

Every other formula, with any nesting of Always / Eventually / Until over
windows in samples (ceil(a/h)..floor(b/h)), is translated by _Observer into
registers (counters and shift registers, which shift at every sample, are
functions of the run and constrain nothing) and an INVARSPEC:
  - `observer`: a requirement of the TEMPORAL conjunct (written with the STL
    operators), checked at every sample: Always of the formula over the samples;
  - `goal`: a goal conjunct from a #Completion requirement (a task), checked
    once: the formula at the first sample.
Until is inclusive, as in backend.py: Until[a,b](p, q) at k when q at some
k+j, a <= j <= b, and p at every k+i, 0 <= i <= j. tests/test_smv_observer.py
compares the translation with the oracle on random nested formulas."""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

from .contracts import FormulaSpec, OBLIGATIONS, TEMPORAL
from .parse import validate_spec

_REL = {'Le': '<=', 'Ge': '>=', 'Lt': '<', 'Gt': '>'}
_ARITH = {'Add': '+', 'Sub': '-', 'Mul': '*', 'Div': '/'}
_TEMPORAL = ('Always', 'Eventually', 'Until', 'Globally')


def smv_name(path: str) -> str:
    parts = path.split('.')
    return '_'.join(parts[1:] if parts[0] == 'system' else parts)


def _literal(value: str) -> str:
    d = Decimal(value)
    text = format(d.normalize(), 'f') if d == d.to_integral() else format(d, 'f')
    return text if not text.startswith('-') else f'({text})'


class SMVTranslation:
    def __init__(self, spec: FormulaSpec, declared: set[str]):
        validate_spec(spec)
        self.spec, self.declared = spec, set(declared)
        self.nodes = spec.node_map()
        self.period = Fraction(Decimal(spec.step_duration_seconds))
        self.requirements = self._requirements()
        self.temporal = self._temporal()
        self.goals = self._goals()

    # -- structure ---------------------------------------------------------
    def _atemporal(self, i) -> bool:
        n = self.nodes[i]
        return n.kind not in _TEMPORAL and all(self._atemporal(o) for o in n.operands)

    def _sources(self, i) -> set:
        n = self.nodes[i]
        if n.kind in _REL or n.kind == 'Prop':
            return {n.source_requirement} if n.source_requirement else set()
        return set().union(*(self._sources(o) for o in n.operands)) if n.operands else set()

    def _leaves(self, i) -> list:
        n = self.nodes[i]
        if n.kind == 'And' and len(self._sources(i)) > 1:
            return self._leaves(n.operands[0]) + self._leaves(n.operands[1])
        return [i]

    def _conjuncts(self, i) -> list:
        n = self.nodes[i]
        return self._conjuncts(n.operands[0]) + self._conjuncts(n.operands[1]) if n.kind == 'And' else [i]

    def _invariant(self, c) -> bool:
        n = self.nodes[c]
        if n.kind == 'Globally':
            return self._atemporal(n.operands[0])
        return (n.kind == 'Always' and math.ceil(Fraction(Decimal(n.lower)) / self.period) == 0
                and self._atemporal(n.operands[0]))

    def _requirements(self) -> dict:
        """{requirement name: (conjunct id, [leaf ids])}, in IR order."""
        out = {}
        for c in self._conjuncts(self.spec.root):
            if not self._invariant(c):
                continue                       # a goal (completion): not model checked
            for leaf in self._leaves(self.nodes[c].operands[0]):
                names = self._sources(leaf)
                if len(names) != 1:
                    raise ValueError(f'{leaf}: an invariant leaf must come from exactly one requirement')
                name = names.pop()
                conjunct, leaves = out.setdefault(name, (c, []))
                if conjunct != c:
                    raise ValueError(f'{name}: requirement split across invariant conjuncts')
                leaves.append(leaf)
        return out

    def _temporal(self) -> dict:
        """{requirement name: [leaf ids]} of the TEMPORAL conjunct."""
        out = {}
        for c in self._conjuncts(self.spec.root):
            if c != TEMPORAL:
                continue
            n = self.nodes[c]
            if not (n.kind == 'Globally' or (n.kind == 'Always' and Decimal(n.lower) == 0)):
                raise ValueError(f'{c} must be Always from 0 or Globally')
            for leaf in self._leaves(n.operands[0]):
                names = self._sources(leaf)
                if len(names) != 1:
                    raise ValueError(f'{leaf}: a temporal leaf must come from exactly one requirement')
                out.setdefault(names.pop(), []).append(leaf)
        return out

    def _samples(self, n) -> tuple[int, int]:
        a = math.ceil(Fraction(Decimal(n.lower)) / self.period)
        b = math.floor(Fraction(Decimal(n.upper)) / self.period)
        return a, b

    def _goals(self) -> dict:
        """{requirement name: [conjunct ids]} of the root's goal conjuncts (neither
        an invariant nor the TEMPORAL conjunct): a task, judged from the run's start."""
        out = {}
        for c in self._conjuncts(self.spec.root):
            if c == TEMPORAL or self._invariant(c):
                continue
            names = self._sources(c)
            if len(names) != 1:
                raise ValueError(f'{c}: a goal must come from exactly one requirement')
            out.setdefault(names.pop(), []).append(c)
        return out

    def observer(self, name: str, sample: str, prefix: str):
        """(VAR lines, ASSIGN lines, property) checking the TEMPORAL requirement
        `name` at every sample; `sample` is the SMV condition of a sample state
        and `prefix` names the registers."""
        return _Observer(self, sample, prefix).check(self.temporal[name], name, every_sample=True)

    def goal(self, name: str, sample: str, prefix: str):
        """(VAR lines, ASSIGN lines, property) checking the goal `name` (a task
        from a #Completion requirement) once, for the run's first sample."""
        return _Observer(self, sample, prefix).check(self.goals[name], name, every_sample=False)

    def kind(self, name: str) -> str:
        conjunct, leaves = self.requirements[name]
        holds = set()
        for leaf in leaves:
            self.expression(leaf, holds)
        if holds:
            return 'throughout each hold'
        return 'obligation' if conjunct == OBLIGATIONS else 'prohibition'

    # -- translation -------------------------------------------------------
    def _name(self, path: str) -> str:
        name = smv_name(path)
        if name not in self.declared:
            raise ValueError(f'{path}: no SMV variable {name}')
        return name

    def expression(self, i: str, holds: set, envelope: dict | None = None) -> str:
        """SMV text of node i. holds collects the states whose hold envelope it
        reads; envelope maps a node id to the SMV text that replaces it."""
        if envelope and i in envelope:
            return envelope[i]
        n = self.nodes[i]
        if n.kind == 'Signal':
            base, _, suffix = n.source_path.partition('@')
            name = smv_name(base)
            if suffix:
                holds.add(name)
                name += '_hold_low' if suffix == 'holdMin' else '_hold_high'
            if name not in self.declared:
                raise ValueError(f'{n.source_path}: no SMV variable {name}')
            return name
        if n.kind == 'Prop':
            return self._name(n.source_path)
        if n.kind == 'Parameter':
            name = smv_name(n.source_path) if n.source_path else ''
            return name if name in self.declared else _literal(n.value)
        if n.kind == 'Literal':
            return _literal(n.value)
        if n.kind in _ARITH:
            a, b = (self.expression(o, holds, envelope) for o in n.operands)
            return f'({a} {_ARITH[n.kind]} {b})'
        if n.kind == 'Abs':
            a = self.expression(n.operands[0], holds, envelope)
            return f'(case {a} >= 0 : {a}; TRUE : -({a}); esac)'
        if n.kind in _REL:
            a, b = (self.expression(o, holds, envelope) for o in n.operands)
            return f'({a} {_REL[n.kind]} {b})'
        if n.kind in ('And', 'Or'):
            a, b = (self.expression(o, holds, envelope) for o in n.operands)
            return f'({a} {"&" if n.kind == "And" else "|"} {b})'
        if n.kind == 'Not':
            return f'(!{self.expression(n.operands[0], holds, envelope)})'
        raise ValueError(f'{n.id}: {n.kind} has no state-formula translation')

    def body(self, name: str, holds: set | None = None, envelope: dict | None = None) -> str:
        holds = set() if holds is None else holds
        bodies = [self.expression(leaf, holds, envelope) for leaf in self.requirements[name][1]]
        return bodies[0] if len(bodies) == 1 else '(' + ' & '.join(bodies) + ')'

    def envelope(self, name: str, held: set[str]) -> tuple[str, list[str]] | None:
        """The requirement over the hold envelopes of the held states it compares
        directly, and the states used; None when it compares none. Within a
        comparison a >= b (or >) the lower envelope bounds a held a and the
        upper one a held b, and conversely for <= and <. A held state anywhere
        else (inside arithmetic, or under a negation) has no envelope form."""
        replace, used = {}, []

        def walk(i, positive):
            n = self.nodes[i]
            if n.kind in _REL:
                sides, changed = [], False
                for side, o in enumerate(n.operands):
                    m = self.nodes[o]
                    if m.kind == 'Signal' and '@' not in m.source_path and smv_name(m.source_path) in held:
                        if not positive:
                            raise ValueError(f'{name}: a held state under a negation has no envelope form')
                        low = (n.kind in ('Ge', 'Gt')) == (side == 0)
                        x = smv_name(m.source_path)
                        sides.append(f'{x}_hold_{"low" if low else "high"}'); changed = True
                        if x not in used:
                            used.append(x)
                    else:
                        walk(o, positive)
                        sides.append(self.expression(o, set()))
                if changed:
                    replace[i] = f'({sides[0]} {_REL[n.kind]} {sides[1]})'
            elif n.kind in ('And', 'Or'):
                for o in n.operands:
                    walk(o, positive)
            elif n.kind == 'Not':
                walk(n.operands[0], not positive)
            elif n.kind == 'Signal' and smv_name(n.source_path.partition('@')[0]) in held:
                raise ValueError(f'{name}: unsupported interval requirement form for {smv_name(n.source_path)}')
            else:
                for o in n.operands:
                    walk(o, positive)
        for leaf in self.requirements[name][1]:
            walk(leaf, True)
        if not used:
            return None
        for x in used:
            if f'{x}_hold_low' not in self.declared or f'{x}_hold_certified' not in self.declared:
                raise ValueError(f'{name}: the extraction declares no hold envelope for {x}')
        return self.body(name, envelope=replace), used


class _Observer:
    """SMV registers that evaluate a formula over the samples of a run.

    Each node compiles to (text, delay): the SMV text of the node's value at the
    sample `delay` samples before the current one, read at a sample state.
    A formula with no temporal operator has delay 0 and is the state formula
    itself. Not, And and Or keep their operands' delay, the less delayed operand
    read through a shift register (one boolean per sample of difference). Over an
    operand with delay d and a window of samples lo..hi, L = hi - lo + 1, a
    counter c holds its count up to the previous sample, and `now` (an SMV
    expression written out wherever it is used, not a variable) is the count
    updated with p's current value; c takes now's value at each sample:
      - Always[lo,hi] p: now counts p's consecutive true values ending at the
        current sample, saturating at L: now = L exactly when p held at the last
        L of p's values, which are those of the window of the time hi samples
        back. The node is (now >= L, d + hi).
      - Eventually[lo,hi] p: now counts p's values since its last true one (0 when
        p holds now), saturating at L: now < L exactly when p held at one of
        those L values. The node is (now < L, d + hi).
      - Until[lo,hi](p, q): its operands aligned and read through shift registers,
        expanded over the window; delay d + hi.
    The counters keep their value between samples and start as if the run had
    no earlier values (Always at 0, Eventually saturated). A value refers to a
    time before the run's first sample until the root's delay D has passed, and a
    counter or register reads only the last L (or delay-many) values of its
    operand, so once the current sample has index D or more every value the
    root reads is of the run. `seen` counts the samples before the current one,
    saturating at D (every sample) or D + 1 (once). The property is an
    INVARSPEC: at every sample with seen >= D it checks the formula at sample
    seen - D, which is Always of the formula over the samples; checked once, at
    the sample with seen = D, it is the formula at the first sample."""

    def __init__(self, t: SMVTranslation, sample: str, prefix: str):
        self.t, self.sample, self.prefix = t, sample, prefix
        self.var, self.assign = [], []
        self.shifts = {}            # SMV text -> (index, deepest register)
        self.counters = 0

    def _hold(self, reg, value):
        return f'  next({reg}) := case {self.sample} : {value}; TRUE : {reg}; esac;'

    def delayed(self, text, k):
        """text, k samples back (k shift registers; shared between uses)."""
        if k == 0:
            return text
        index, depth = self.shifts.get(text, (len(self.shifts), 0))
        self.shifts[text] = (index, max(depth, k))
        return f'{self.prefix}_r{index}_{k}'

    def aligned(self, compiled, delay):
        return [self.delayed(text, delay - d) for text, d in compiled]

    def compile(self, i, name):
        t = self.t
        n = t.nodes[i]
        if t._atemporal(i):
            return t.expression(i, set()), 0
        if n.kind == 'Not':
            text, d = self.compile(n.operands[0], name)
            return f'(!{text})', d
        if n.kind in ('And', 'Or'):
            parts = [self.compile(o, name) for o in n.operands]
            delay = max(d for _, d in parts)
            a, b = self.aligned(parts, delay)
            return f'({a} {"&" if n.kind == "And" else "|"} {b})', delay
        if n.kind in ('Always', 'Eventually'):
            text, d = self.compile(n.operands[0], name)
            lo, hi = t._samples(n)
            length = hi - lo + 1
            c = f'{self.prefix}_c{self.counters}'
            self.counters += 1
            self.var.append(f'  {c} : 0..{length};')
            if n.kind == 'Always':
                now = f'(case !{text} : 0; {c} >= {length} : {length}; TRUE : {c} + 1; esac)'
                self.assign += [f'  init({c}) := 0;', self._hold(c, now)]
                return f'({now} >= {length})', d + hi
            now = f'(case {text} : 0; {c} >= {length} : {length}; TRUE : {c} + 1; esac)'
            self.assign += [f'  init({c}) := {length};', self._hold(c, now)]
            return f'({now} < {length})', d + hi
        if n.kind == 'Until':
            (hold, dh), (goal, dg) = (self.compile(o, name) for o in n.operands)
            d = max(dh, dg)
            hold, goal = self.delayed(hold, d - dh), self.delayed(goal, d - dg)
            lo, hi = t._samples(n)
            # at the time hi samples back: the operands j samples after it are hi - j back.
            terms = ['(' + ' & '.join([self.delayed(goal, hi - j)] + [self.delayed(hold, hi - i) for i in range(j + 1)]) + ')'
                     for j in range(lo, hi + 1)]
            return '(' + ' | '.join(terms) + ')', d + hi
        raise ValueError(f'{name}: {n.kind} has no nuXmv translation')

    def check(self, roots, name, every_sample):
        compiled = [self.compile(r, name) for r in roots]
        delay = max(d for _, d in compiled)
        body = ' & '.join(self.aligned(compiled, delay))
        if len(roots) > 1:
            body = f'({body})'
        for text, (index, depth) in sorted(self.shifts.items(), key=lambda x: x[1][0]):
            for k in range(1, depth + 1):
                reg = f'{self.prefix}_r{index}_{k}'
                self.var.append(f'  {reg} : boolean;')
                self.assign += [f'  init({reg}) := FALSE;',
                                self._hold(reg, text if k == 1 else f'{self.prefix}_r{index}_{k - 1}')]
        top = delay if every_sample else delay + 1
        seen = f'{self.prefix}_seen'
        if top:
            self.var.insert(0, f'  {seen} : 0..{top};')
            self.assign[:0] = [f'  init({seen}) := 0;',
                               f'  next({seen}) := case {self.sample} & {seen} < {top} : {seen} + 1; TRUE : {seen}; esac;']
        if every_sample:
            guard = f'({self.sample} & {seen} >= {delay})' if delay else f'({self.sample})'
        else:
            guard = f'({self.sample} & {seen} = {delay})'
        return self.var, self.assign, f'{guard} -> ({body})'
