"""The nuXmv translation of STL formulas (smv._Observer) against the oracle.

Random formulas, nested up to two temporal levels, over a periodic trace that a
small SMV model generates. A formula's truth at a sample depends only on that
sample and later ones, so on a trace with period P it is periodic too: Always of
it over the samples holds when it holds at samples 0..P-1, and the goal form
(checked once) is its truth at sample 0. nuXmv's verdict on the generated
property must equal the oracle's (tests/oracle.py, the exact semantics)."""
from __future__ import annotations

import random
import re
import subprocess
from pathlib import Path

import pytest
from clarity_dstl.contracts import TEMPORAL, FormulaSpec, Node, Trace
from clarity_dstl.smv import SMVTranslation, _Observer

from oracle import oracle_evaluate

REPO = Path(__file__).resolve().parents[3]
NUXMV = REPO / "tools/nuxmv/bin/nuXmv"
pytestmark = pytest.mark.skipif(not (REPO / "tools/nuxmv/libexec/nuXmv").exists(),
                                reason="pinned nuXmv not installed")


class _Formula:
    def __init__(self, rng):
        self.rng, self.nodes, self.count = rng, [], 0

    def add(self, kind, operands=(), **kw):
        ident = f"n{self.count}"
        self.count += 1
        self.nodes.append(Node(ident, kind, tuple(operands), **kw))
        return ident

    def window(self):
        lo = self.rng.randint(0, 2)
        return dict(lower=str(lo), upper=str(lo + self.rng.randint(0, 3)))

    def atom(self):
        return self.rng.choice(["px", "py", "nx"])

    def build(self, levels):
        r = self.rng.random()
        if levels == 0 or r < 0.15:
            return self.atom()
        if r < 0.3:
            return self.add("Not", (self.build(levels),))
        if r < 0.5:
            return self.add(self.rng.choice(["And", "Or"]), (self.build(levels), self.build(levels)))
        if r < 0.6:
            return self.add("Until", (self.atom(), self.atom()), **self.window())
        return self.add(self.rng.choice(["Always", "Eventually"]), (self.build(levels - 1),), **self.window())


BASE = (Node("x", "Signal", source_path="system.x"), Node("y", "Signal", source_path="system.y"),
        Node("zero", "Literal", value="0"), Node("one", "Literal", value="1"),
        Node("px", "Gt", ("x", "zero"), source_requirement="R"),
        Node("py", "Gt", ("y", "zero"), source_requirement="R"),
        Node("nx", "Lt", ("x", "one"), source_requirement="R"))


def _nuxmv(tmp_path, xs, ys, var, assign, prop, substeps):
    """The property over x, y repeating xs, ys at the samples; with substeps a
    second, non-sample state between samples (the extractor's scan phases)."""
    period = len(xs)
    table = lambda vs: "case " + " ".join(f"k = {i} : {v};" for i, v in enumerate(vs)) + " TRUE : 0; esac"
    lines = ["MODULE main", "VAR", f"  k : 0..{period - 1};", "  ph : 0..1;"] + var
    lines += ["DEFINE", f"  x := {table(xs)};", f"  y := {table(ys)};"]
    advance = f"(k + 1) mod {period}"
    lines += ["ASSIGN", "  init(k) := 0;", "  init(ph) := 0;"]
    if substeps:
        lines += [f"  next(k) := case ph = 0 : {advance}; TRUE : k; esac;", "  next(ph) := 1 - ph;"]
    else:
        lines += [f"  next(k) := {advance};", "  next(ph) := 0;"]
    lines += assign + [f"INVARSPEC {prop}", ""]
    path = tmp_path / "m.smv"
    path.write_text("\n".join(lines))
    out = subprocess.run([str(NUXMV), str(path)], capture_output=True, text=True, timeout=120)
    verdict = re.findall(r"-- invariant .*? is (true|false)", out.stdout, re.S)
    assert len(verdict) == 1, out.stdout + out.stderr
    return verdict[0] == "true"


@pytest.mark.parametrize("seed", range(40))
def test_observer_matches_the_oracle(tmp_path, seed):
    rng = random.Random(seed)
    f = _Formula(rng)
    root = f.build(levels=2)
    if not any(n.kind in ("Always", "Eventually", "Until") for n in f.nodes):
        root = f.add("Eventually", (root,), **f.window())   # at least one temporal operator
    nodes = BASE + tuple(f.nodes)
    period = rng.randint(3, 7)
    xs = [rng.choice([-1, 0, 2]) for _ in range(period)]
    ys = [rng.choice([-1, 1]) for _ in range(period)]
    # The oracle on a trace long enough for every window from samples 0..P-1.
    n = 4 * period + 40
    trace = Trace([float(t) for t in range(n)],
                  {"x": [float(xs[t % period]) for t in range(n)], "y": [float(ys[t % period]) for t in range(n)]})
    oracle = FormulaSpec("o", "m.sysml", "0" * 64, "1", nodes, root)
    truth = [oracle_evaluate(oracle, trace, at_index=t).truth for t in range(period)]
    # Every sample: the formula as an observed (TEMPORAL) requirement.
    safe = Node("safe_through_deadline", "Globally", ("ok",))
    spec = FormulaSpec("m", "m.sysml", "0" * 64, "1", nodes + (
        Node("ok", "Ge", ("x", "x"), source_requirement="S"), safe, Node(TEMPORAL, "Globally", (root,)), Node("both", "And", ("safe_through_deadline", TEMPORAL))), "both")
    t = SMVTranslation(spec, {"x", "y"})
    substeps = bool(seed % 2)
    sample = "ph = 0" if substeps else "TRUE"
    assert _nuxmv(tmp_path, xs, ys, *t.observer("R", sample, "o"), substeps) is all(truth)
    # Once, at the first sample (a goal).
    var, assign, prop = _Observer(t, sample, "g").check([root], "R", every_sample=False)
    assert _nuxmv(tmp_path, xs, ys, var, assign, prop, substeps) is truth[0]
