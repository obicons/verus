import json
import math
import random
from pathlib import Path

import pytest

from clarity_dstl.contracts import FormulaSpec, Node, Trace
from tests.oracle import oracle_evaluate

ROOT = Path(__file__).resolve().parents[1]


def spec(nodes, root, *, h="1", beta="10"):
    return FormulaSpec("oracle", "fixture.sysml", "0"*64, h, tuple(nodes), root, beta)


def signal(name): return Node(name, "Signal", source_path=f"fixture.{name}")
def cmp(name, kind, lhs, rhs, scale="1"):
    return Node(name, kind, (lhs, rhs), scale=scale)


def test_oracle_hand_calculated_bootstrap_and_frozen_json():
    cases = json.loads((ROOT / "tests/fixtures/oracle_cases.json").read_text())["hand_calculated"]
    bootstrap = FormulaSpec.from_dict(json.loads((ROOT / "tests/fixtures/canonical.json").read_text()))
    result = oracle_evaluate(bootstrap, Trace([0, .1, .2], {"theta": [0, .1, .2]}))
    assert result.status == "ok"
    assert result.truth is True
    assert result.exact_robustness == pytest.approx(cases[0]["expected"][-1])
    assert result.smooth_robustness < result.exact_robustness


def test_zero_le_and_negation_truth_is_not_robustness_sign():
    s = spec([signal("x"), Node("zero", "Literal", value="0"), cmp("le", "Le", "x", "zero"), Node("n", "Not", ("le",))], "n")
    r = oracle_evaluate(s, Trace([0], {"x": [0]}))
    assert r.truth is False
    assert r.exact_robustness == 0
    assert math.copysign(1, r.exact_robustness) < 0


def test_until_inclusive_prefix_switch_witness():
    s = spec([signal("p"), signal("q"), cmp("phi", "Ge", "p", "z"), cmp("psi", "Ge", "q", "z"),
              Node("z", "Literal", value="0"), Node("u", "Until", ("phi", "psi"), lower="0", upper="1")], "u", beta="100")
    r = oracle_evaluate(s, Trace([0, 1], {"p": [.5, -.5], "q": [-1, .5]}))
    # At j=1, phi(1) fails: the inclusive witness margin is -.5.
    assert r.truth is False
    assert r.exact_robustness == pytest.approx(-.5)
    from clarity_dstl.backend import compile_spec, evaluate
    actual = evaluate(compile_spec(s), Trace([0, 1], {"p": [.5, -.5], "q": [-1, .5]}))
    assert actual.truth is False
    assert actual.exact_robustness.item() == pytest.approx(r.exact_robustness)
    assert actual.smooth_robustness.item() == pytest.approx(r.smooth_robustness)


def test_nonzero_lower_bound_nested_horizon_and_insufficient_data():
    # G[1,2](F[1,2](x >= 0)) requires four future values, not three.
    nodes = [signal("x"), Node("z", "Literal", value="0"), cmp("c", "Ge", "x", "z"),
             Node("f", "Eventually", ("c",), lower="1", upper="2"),
             Node("g", "Always", ("f",), lower="1", upper="2")]
    s = spec(nodes, "g")
    short = oracle_evaluate(s, Trace([0, 1, 2, 3], {"x": [-1, -1, 1, -1]}))
    assert short.status == "insufficient_data"
    full = oracle_evaluate(s, Trace([0, 1, 2, 3, 4], {"x": [-1, -1, 1, -1, 1]}))
    assert full.status == "ok"


def test_until_zero_upper_requires_left_subtree():
    # Even at j=0 both operands are visited, so the left operand's ten-second
    # horizon must be covered by the trace.
    nodes = [signal("p"), signal("q"), Node("z", "Literal", value="0"),
             cmp("phi_c", "Ge", "p", "z"), cmp("psi_c", "Ge", "q", "z"),
             Node("left", "Always", ("phi_c",), lower="0", upper="10"),
             Node("u", "Until", ("left", "psi_c"), lower="0", upper="0")]
    s = spec(nodes, "u", beta="10")
    short = Trace([0], {"p": [1], "q": [0.25]})
    assert oracle_evaluate(s, short).status == "insufficient_data"
    from clarity_dstl.backend import compile_spec, evaluate
    assert evaluate(compile_spec(s), short).status == "insufficient_data"
    tr = Trace(list(range(11)), {"p": [1]*11, "q": [0.25]*11})
    expected = oracle_evaluate(s, tr)
    assert expected.status == "ok" and expected.truth is True
    assert expected.exact_robustness == pytest.approx(.25)
    try:
        from clarity_dstl.backend import compile_spec, evaluate
    except ImportError:
        pytest.skip("DEFERRED: production backend component C is not available yet")
    actual = evaluate(compile_spec(s), tr)
    assert actual.status == expected.status and actual.truth == expected.truth
    assert actual.exact_robustness.item() == pytest.approx(expected.exact_robustness)


def test_fractional_time_window_with_integer_timestamps():
    nodes = [signal("x"), Node("z", "Literal", value="0"), cmp("c", "Ge", "x", "z"),
             Node("f", "Eventually", ("c",), lower="0.4", upper="1.6")]
    s = spec(nodes, "f", h="1")
    # ceil(0.4/1)=1 and floor(1.6/1)=1; integer timestamps stay valid.
    tr = Trace([0, 1, 2], {"x": [-2, .75, -3]})
    r = oracle_evaluate(s, tr)
    assert r.status == "ok" and r.truth is True
    assert r.exact_robustness == pytest.approx(.75)


def test_bad_parameter_override_and_division_by_zero_are_errors():
    nodes = [signal("x"), Node("p", "Parameter", value="2", tunable=True, source_path="fixture.p"),
             Node("z", "Literal", value="0"), Node("ratio", "Div", ("x", "z")),
             cmp("c", "Le", "ratio", "p")]
    s = spec(nodes, "c")
    tr = Trace([0], {"x": [1]})
    for bad in (float("nan"), [1, 2]):
        with pytest.raises(ValueError):
            oracle_evaluate(s, tr, {"p": bad})
    with pytest.raises(ValueError, match="division by zero"):
        oracle_evaluate(s, tr)
    try:
        from clarity_dstl.backend import compile_spec, evaluate
    except ImportError:
        pytest.skip("DEFERRED: production backend component C is not available yet")
    compiled = compile_spec(s)
    for bad in (float("nan"), [1, 2]):
        with pytest.raises(ValueError):
            evaluate(compiled, tr, {"p": bad})
    with pytest.raises(ValueError):
        evaluate(compiled, tr)


def test_exact_and_smooth_sign_are_distinct():
    s = spec([signal("x"), Node("z", "Literal", value="0"), cmp("c", "Ge", "x", "z"),
              Node("f", "Eventually", ("c",), lower="0", upper="1")], "f", beta="1")
    r = oracle_evaluate(s, Trace([0, 1], {"x": [-.1, -.1]}))
    assert r.truth is False and r.exact_robustness == pytest.approx(-.1)
    assert r.smooth_robustness > 0  # log-mean-exp can cross zero; truth stays exact.


def test_deterministic_random_until_against_independent_hand_loop():
    rng = random.Random(82401)
    for _ in range(40):
        phi = [rng.choice([-1.0, 0.25, 1.0]) for _ in range(4)]
        psi = [rng.choice([-1.0, 0.5, 1.0]) for _ in range(4)]
        nodes = [signal("p"), signal("q"), Node("z", "Literal", value="0"),
                 cmp("a", "Ge", "p", "z"), cmp("b", "Ge", "q", "z"),
                 Node("u", "Until", ("a", "b"), lower="0", upper="3")]
        r = oracle_evaluate(spec(nodes, "u", beta="1000"), Trace([0, 1, 2, 3], {"p": phi, "q": psi}))
        candidates = []
        for j in range(4):
            candidates.append(min([psi[j], *phi[:j+1]]))
        assert r.exact_robustness == pytest.approx(max(candidates))


def test_backend_differential_when_component_c_is_available():
    try:
        from clarity_dstl.backend import compile_spec, evaluate
    except ImportError:
        pytest.skip("DEFERRED: production backend component C is not available yet")
    # Bootstrap covers nested G, abs, tunable parameter, comparison scaling.
    s = FormulaSpec.from_dict(json.loads((ROOT / "tests/fixtures/canonical.json").read_text()))
    tr = Trace([0, .1, .2], {"theta": [0, .1, .2]})
    expected = oracle_evaluate(s, tr)
    actual = evaluate(compile_spec(s), tr)
    assert actual.status == expected.status
    assert actual.truth == expected.truth
    assert actual.exact_robustness.item() == pytest.approx(expected.exact_robustness)


def test_randomized_until_differential_when_component_c_is_available():
    try:
        from clarity_dstl.backend import compile_spec, evaluate
    except ImportError:
        pytest.skip("DEFERRED: production backend component C is not available yet")
    rng = random.Random(1937)
    nodes = [signal("p"), signal("q"), Node("z", "Literal", value="0"),
             cmp("a", "Ge", "p", "z"), cmp("b", "Gt", "q", "z", scale="2"),
             Node("u", "Until", ("a", "b"), lower="0.1", upper="0.3")]
    s = spec(nodes, "u", h="0.1", beta="4")
    for _ in range(30):
        p = [rng.uniform(-1, 1) for _ in range(5)]
        q = [rng.uniform(-1, 1) for _ in range(5)]
        tr = Trace([0, .1, .2, .3, .4], {"p": p, "q": q})
        expected = oracle_evaluate(s, tr)
        actual = evaluate(compile_spec(s), tr)
        assert (actual.status, actual.truth) == (expected.status, expected.truth)
        assert actual.exact_robustness.item() == pytest.approx(expected.exact_robustness, abs=1e-6)
        assert actual.smooth_robustness.item() == pytest.approx(expected.smooth_robustness, abs=1e-6)
