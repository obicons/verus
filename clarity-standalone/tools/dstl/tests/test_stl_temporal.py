"""Requirements written with the STL library's operators (tools/dstl/sysml/STL.sysml):
the parser, the library, the binding, the observe-only monitor and the nuXmv observer."""
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from clarity_dstl.bindings.sysml import _Model, build_spec_from_model
from clarity_dstl.contracts import TEMPORAL, FormulaSpec, Node, Trace
from clarity_dstl.monitor import Monitor
from clarity_dstl.smv import SMVTranslation
from clarity_dstl.validate import validate_sysml

from oracle import oracle_evaluate

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
LIBRARY = ROOT / "sysml/STL.sysml"
sys.path.insert(0, str(REPO / "sysml-models"))
from sysml_parser import (ExpressionParser, SYSML_KEYWORDS, TEMPORAL_OPERATORS,  # noqa: E402
                          TemporalExpr, is_temporal)

REACTOR = REPO / "sysml-models/uniform/reactor/model.sysml"
EXCURSION_MODEL = REPO / "sysml-models/uniform/reactor-excursion/model.sysml"


def test_excursion_model_is_the_reactor_plus_its_requirement():
    """The excursion model differs from the reactor only by its header comment,
    package name, STL import and the excursion requirement."""
    import difflib
    a, b = REACTOR.read_text().splitlines(), EXCURSION_MODEL.read_text().splitlines()
    added, removed = [], []
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        (added if line.startswith("+") else removed).append(line[1:])
    assert removed == ["package ExothermicCSTRTemporary {"]
    body = "\n".join(l for l in added if not l.startswith("//"))
    assert body.startswith("package ExothermicCSTRExcursion {\n    private import STL::*;")
    assert body.count("requirement def") == 1 and "'Temperature Excursion Bounded'" in body
    assert "s.plant.temperatureKelvin > s.limits.maximumTemperatureKelvin implies" in body
    assert "STL::eventually(0.0, 90.0," in body


# -- parser and library ---------------------------------------------------------

def test_parser_reads_the_operators():
    e = ExpressionParser("s.x > 1.0 implies STL::eventually(0.0, 90.0, { s.x <= 1.0 })").parse()
    assert is_temporal(e) and isinstance(e.right, TemporalExpr) and e.right.op == "eventually"
    u = ExpressionParser("STL::'until'(0.0, 36.0, { s.a > 1.0 }, { s.b })").parse()
    assert u.op == "until" and len(u.conditions) == 2
    assert ExpressionParser("'always'(18.0, s.c.t, { not s.p })").parse().op == "always"
    assert not is_temporal(ExpressionParser("s.x > 1.0 and s.y").parse())


@pytest.mark.parametrize("text, message", [
    ("STL::until(0.0, 1.0, { s.a }, { s.b })", "SysML keyword"),
    ("STL::eventually(0.0, 1.0, s.x <= 1.0)", "condition"),
    ("STL::always(0.0, 1.0, { s.x <= 1.0 }", "expected"),
    ("s.x > 1.0 )", "Unexpected input"),
])
def test_parser_rejects_malformed_calls(text, message):
    with pytest.raises(ValueError, match=message):
        ExpressionParser(text).parse()


def test_library_matches_the_parser():
    """STL.sysml declares exactly the operators the parser reads: two bounds and as
    many constraint parameters as the parser's table; SysML keywords quoted."""
    text = LIBRARY.read_text()
    defs = dict(re.findall(r"calc def ('?\w+'?) \{(.*?)\n    \}", text, re.S))
    assert {name.strip("'") for name in defs} == set(TEMPORAL_OPERATORS)
    for name, body in defs.items():
        op = name.strip("'")
        assert (name.startswith("'")) == (op in SYSML_KEYWORDS)
        assert re.findall(r"in (\w+) : Real;", body) == ["lowerSeconds", "upperSeconds"]
        assert len(re.findall(r"in constraint \w+;", body)) == TEMPORAL_OPERATORS[op]
        assert "return : Boolean;" in body


def test_official_validator_accepts_library_and_a_model_using_it():
    assert validate_sysml(LIBRARY).valid
    sys.path.insert(0, str(REPO / "sysml-models"))
    from sysml_validation import validate
    messages = validate(LIBRARY, EXCURSION_MODEL)
    assert not [m for m in messages if ":ERROR:" in m]


# -- binding ----------------------------------------------------------------------

def test_binding_puts_temporal_requirements_in_their_own_conjunct():
    spec = build_spec_from_model(_Model(EXCURSION_MODEL))
    plain = build_spec_from_model(_Model(REACTOR))
    nodes = spec.node_map()
    temporal = nodes[TEMPORAL]
    assert temporal.kind == "Always" and temporal.upper == "36000"
    implies = nodes[temporal.operands[0]]
    assert implies.kind == "Or"
    eventually = nodes[implies.operands[1]]
    assert (eventually.kind, eventually.lower, eventually.upper) == ("Eventually", "0", "90")
    # The other requirements translate exactly as in the model without it.
    from clarity_dstl.smv import smv_name
    def translated(s):
        names = {smv_name(n.source_path.partition("@")[0]) for n in s.nodes if n.kind in ("Signal", "Parameter")}
        names |= {f"{x}_hold_{e}" for x in names for e in ("low", "high", "certified")}
        t = SMVTranslation(s, names)
        return {r: t.body(r) for r in t.requirements}
    assert translated(spec) == translated(plain)
    assert set(SMVTranslation(spec, set()).temporal) == {"Temperature Excursion Bounded"}
    monitor = Monitor(spec, capacity=4)
    assert monitor.monitored == Monitor(plain, capacity=4).monitored
    assert "Temperature Excursion Bounded" not in monitor.requirement_leaves.values()


# -- monitor against the oracle ------------------------------------------------------

def _spec(root_formula, extra):
    """x, y signals; formula nodes `extra`; the root either the formula itself
    (for the oracle) or the observed conjunct over it (for the monitor)."""
    base = [Node("x", "Signal", source_path="system.x"), Node("y", "Signal", source_path="system.y"),
            Node("zero", "Literal", value="0"),
            Node("px", "Gt", ("x", "zero"), source_requirement="R"),
            Node("py", "Gt", ("y", "zero"), source_requirement="R")]
    return base + extra, root_formula


FORMULAS = {
    # not p or eventually[0,2] q
    "eventually": [Node("np", "Not", ("px",)), Node("ev", "Eventually", ("py",), lower="0", upper="2"),
                   Node("f", "Or", ("np", "ev"))],
    # p implies always[1,3] q
    "always": [Node("np", "Not", ("px",)), Node("al", "Always", ("py",), lower="1", upper="3"),
               Node("f", "Or", ("np", "al"))],
    # until[1,3](p, q) and not q
    "until": [Node("un", "Until", ("px", "py"), lower="1", upper="3"), Node("nq", "Not", ("py",)),
              Node("f", "And", ("un", "nq"))],
}


@pytest.mark.parametrize("shape", sorted(FORMULAS))
def test_monitor_matches_the_oracle(shape):
    nodes, _ = _spec("f", FORMULAS[shape])
    oracle_spec = FormulaSpec("o", "m.sysml", "0" * 64, "1", tuple(nodes), "f")
    observed = Node(TEMPORAL, "Always", ("f",), lower="0", upper="100")
    safe = Node("safe_through_deadline", "Always", ("px",), lower="0", upper="100")
    root = Node("both", "And", ("safe_through_deadline", TEMPORAL))
    spec = FormulaSpec("m", "m.sysml", "0" * 64, "1", tuple(nodes) + (safe, observed, root), "both")
    rng = random.Random(7)
    for _ in range(30):
        n = 12
        xs = [rng.choice([-1.0, 0.5, 2.0]) for _ in range(n)]
        ys = [rng.choice([-2.0, 0.25, 1.0]) for _ in range(n)]
        m = Monitor(spec, capacity=n)
        for x, y in zip(xs, ys):
            m.observe({"x": x, "y": y})
        decided = m.temporal_report()["R"]["decided"]
        trace = Trace([float(t) for t in range(n)], {"x": xs, "y": ys})
        values = [oracle_evaluate(oracle_spec, trace, at_index=k) for k in range(decided)]
        assert all(v.status == "ok" for v in values)
        report = m.temporal_report()["R"]
        expected_false = next((k for k, v in enumerate(values) if not v.truth), None)
        assert report["first_violation_seconds"] == (None if expected_false is None else float(expected_false))
        if values:
            assert report["robustness"] == pytest.approx(min(float(v.exact_robustness) for v in values))
        # Observation only: the run-time safety questions ignore the requirement.
        assert m.unsafe_now() == (xs[-1] <= 0) and m.violated_requirements_now() == (["R"] if xs[-1] <= 0 else [])


# -- the nuXmv observer ---------------------------------------------------------

NUXMV = REPO / "tools/nuxmv/bin/nuXmv"


def _check(tmp_path, formula_nodes, root):
    """Translate the observed requirement over a 4-cycle counter x = 0, 1, 2, 3, 0, ...
    and return nuXmv's verdict on it."""
    nodes = [Node("x", "Signal", source_path="system.x")] + formula_nodes
    observed = Node(TEMPORAL, "Globally", (root,))
    safe = Node("safe_through_deadline", "Globally", ("ok",))
    spec = FormulaSpec("m", "m.sysml", "0" * 64, "1",
                       tuple(nodes) + (Node("big", "Literal", value="9"),
                                       Node("ok", "Le", ("x", "big"), source_requirement="S"), safe, observed,
                                       Node("both", "And", ("safe_through_deadline", TEMPORAL))), "both")
    var, assign, prop = SMVTranslation(spec, {"x"}).observer("R", "TRUE", "o")
    model = "\n".join(["MODULE main", "VAR", "  x : 0..3;"] + var +
                      ["ASSIGN", "  init(x) := 0;", "  next(x) := (x + 1) mod 4;"] + assign +
                      [f"INVARSPEC {prop}", ""])
    (tmp_path / "m.smv").write_text(model)
    out = subprocess.run([str(NUXMV), str(tmp_path / "m.smv")], capture_output=True, text=True, timeout=120)
    verdict = re.findall(r"-- invariant .*? is (true|false)", out.stdout, re.S)
    assert len(verdict) == 1, out.stdout + out.stderr
    return verdict[0] == "true"


def _is(value, ident):
    return [Node(f"c{value}", "Literal", value=str(value)),
            Node(f"{ident}_le", "Le", ("x", f"c{value}"), source_requirement="R"),
            Node(f"{ident}_ge", "Ge", ("x", f"c{value}"), source_requirement="R"),
            Node(ident, "And", (f"{ident}_le", f"{ident}_ge"))]


@pytest.mark.skipif(not (REPO / "tools/nuxmv/libexec/nuXmv").exists(), reason="pinned nuXmv not installed")
@pytest.mark.parametrize("upper, expected", [("3", True), ("2", False)])
def test_observer_eventually(tmp_path, upper, expected):
    # always eventually[0, upper] x = 0: true with a window of 3 steps, false with 2.
    nodes = _is(0, "zero") + [Node("ev", "Eventually", ("zero",), lower="0", upper=upper)]
    assert _check(tmp_path, nodes, "ev") is expected


@pytest.mark.skipif(not (REPO / "tools/nuxmv/libexec/nuXmv").exists(), reason="pinned nuXmv not installed")
@pytest.mark.parametrize("hold, expected", [("le2", True), ("le1", False)])
def test_observer_until(tmp_path, hold, expected):
    # x = 0 implies until[1,3](x <= hold bound, x = 2): from 0 the counter passes 1, 2,
    # so x <= 2 holds up to and including the witness, x <= 1 fails at the witness.
    nodes = _is(0, "zero") + [Node("c1", "Literal", value="1"), Node("c2", "Literal", value="2"),
                              Node("le1", "Le", ("x", "c1"), source_requirement="R"),
                              Node("le2", "Le", ("x", "c2"), source_requirement="R"),
                              Node("two_le", "Le", ("x", "c2"), source_requirement="R"),
                              Node("two_ge", "Ge", ("x", "c2"), source_requirement="R"),
                              Node("two", "And", ("two_le", "two_ge")),
                              Node("un", "Until", (hold, "two"), lower="1", upper="3"),
                              Node("nz", "Not", ("zero",)), Node("f", "Or", ("nz", "un"))]
    assert _check(tmp_path, nodes, "f") is expected
