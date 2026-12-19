"""The verifier reads nuXmv's verdict on a property it prints over several lines
(a case expression, as the STL observers write), not only on one-line ones."""
from pathlib import Path

import pytest

from clarity.paths import ROOT
from clarity.verification.formal import _invariant_obligations, _run_obligation

NUXMV = ROOT / "tools/nuxmv/bin/nuXmv"
MODEL = """MODULE main
VAR
  c : 0..3;
ASSIGN
  init(c) := 0;
  next(c) := case c >= 3 : 3; TRUE : c + 1; esac;
-- Requirement: R
INVARSPEC (case c >= 3 : 3; TRUE : c + 1; esac) {relation}
"""


@pytest.mark.skipif(not (ROOT / "tools/nuxmv/libexec/nuXmv").exists(), reason="pinned nuXmv not installed")
@pytest.mark.parametrize("relation, status", [("<= 3", "proved"), ("<= 2", "disproved")])
def test_multiline_verdict(tmp_path: Path, relation, status):
    source = MODEL.format(relation=relation)
    (obligation,) = _invariant_obligations(source)
    result = _run_obligation(obligation, source, tmp_path / "run", NUXMV, timeout_seconds=60)
    assert "\n" in (tmp_path / "run" / "nuxmv.txt").read_text().split("-- invariant", 1)[1].split(" is ", 1)[0]
    assert result["status"] == status
