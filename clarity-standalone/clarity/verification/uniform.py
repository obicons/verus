"""The same verification for every uniform model, read solely from its SysML.

1. Extract the model into SMV and prove every obligation with nuXmv
   (clarity.verification.formal.verify, the discrete models' path). The
   extractor builds the model's STL IR (the DSTL companion) with the generic
   SysML binding and translates every requirement property from it.
2. Check the IR resolves against the model and is the one the binding builds,
   and validate the model and the IR with the official SysML v2 validator
   (sysml-models/sysml_validation.py).
The model is verified only when every obligation is proved and the companion
resolves and passes the validator.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from clarity.paths import ROOT, shown
from clarity.verification.formal import verify

UNIFORM = ROOT / "sysml-models" / "uniform"
# The continuous models the pipeline runs: every model folder that has a SysML model and a design
# file (a verification-only variant such as reactor-excursion has no design file).
MODELS = {p.parent.name: p for p in sorted(UNIFORM.glob("*/model.sysml")) if (p.parent / "design.json").exists()}
DSTL = ROOT / "tools" / "dstl"
STL_LIBRARY = DSTL / "sysml" / "STL.sysml"   # the STL operators a requirement may use


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step_seconds(model: Path) -> float:
    """The control step the model declares (its system stepDurationSeconds)."""
    sys.path.insert(0, str(ROOT / "sysml-models"))
    from sysml_parser import SysMLParser
    parser = SysMLParser(str(model))
    parser.parse()
    key = f"{parser.system_part}::stepDurationSeconds"
    values = {d.qualified_name: d.expression for d in parser.derived_attributes}
    values.update({p.qualified_name: p for p in parser.parameters})
    if key not in values:
        raise ValueError(f"{model} declares no system stepDurationSeconds")
    entry = values[key]
    return float(entry.value)


def dstl_companion(model: Path, output: Path) -> dict:
    """Generate, resolve and officially validate the DSTL companion (the STL IR)."""
    sys.path.insert(0, str(DSTL / "src"))
    from clarity_dstl import bindings
    from clarity_dstl.emit import emit_companion
    facts = bindings.extract_model(model, model_kind=bindings.GENERIC)
    emit_companion(bindings.get_binding(bindings.GENERIC).build_spec(facts), output)
    return check_companion(model, output)


def check_companion(model: Path, output: Path) -> dict:
    """Resolve and officially validate an existing DSTL companion (the STL IR the
    extractor wrote); it must be the one the generic binding builds from the model."""
    sys.path.insert(0, str(DSTL / "src"))
    from clarity_dstl import bindings
    from clarity_dstl.bindings.common import resolve_bindings
    from clarity_dstl.parse import parse_companion
    library = (DSTL / "sysml" / "DSTL.sysml",)
    resolved = resolve_bindings(parse_companion(output, library), model, bindings.GENERIC)
    spec = resolved.spec
    if spec != bindings.get_binding(bindings.GENERIC).build_spec(resolved.facts):
        raise ValueError(f"{output} is not the IR the SysML binding builds from {model}")
    record = dict(companion=shown(output), companion_sha256=_sha256(output),
                  source_sha256=resolved.facts.source_sha256, specification=spec.name,
                  bindings_resolved=True, nodes=len(spec.nodes))
    record["_spec"] = resolved.spec   # the companion as parsed back from its SysML text
    # The official SysML v2 validator (in the repository, sysml-models/sysml_validation.py)
    # on the model and on the companion with the DSTL library; a failure stops here.
    sys.path.insert(0, str(ROOT / "sysml-models"))
    from sysml_validation import validate
    # A model that uses the STL operators imports the STL library (tools/dstl/sysml/STL.sysml).
    import re
    uses_stl = re.search(r"\bimport\s+STL::", Path(model).read_text()) is not None
    model_messages = validate(*([STL_LIBRARY] if uses_stl else []), model)
    companion_messages = validate(library[0], output)
    record.update(official_validator="passed",
                  validator_warnings=dict(model=sum(":WARNING:" in m for m in model_messages),
                                          companion=sum(":WARNING:" in m for m in companion_messages)))
    return record


def companion_hold_bounds(spec) -> dict:
    """{state source path: [low, high]} from the companion's throughout-each-hold
    comparisons (holdMin(x) >= c, holdMax(x) <= c), exact rationals."""
    from decimal import Decimal
    from fractions import Fraction
    nodes = spec.node_map()

    def const(i):
        n = nodes[i]
        if n.kind in ("Parameter", "Literal"):
            return Fraction(Decimal(n.value))
        a = [const(o) for o in n.operands]
        if None in a or n.kind not in ("Add", "Sub", "Mul", "Div", "Abs"):
            return None
        return {"Add": lambda: a[0]+a[1], "Sub": lambda: a[0]-a[1], "Mul": lambda: a[0]*a[1],
                "Div": lambda: a[0]/a[1], "Abs": lambda: abs(a[0])}[n.kind]()
    bounds = {}
    for n in spec.nodes:
        if n.kind not in ("Le", "Ge", "Lt", "Gt"):
            continue
        a, b = (nodes[o] for o in n.operands)
        for sig, other, sig_left in ((a, b, True), (b, a, False)):
            if sig.kind == "Signal" and "@hold" in sig.source_path:
                c = const(other.id)
                if c is None:
                    continue
                path, suffix = sig.source_path.split("@")
                lower = (n.kind in ("Ge", "Gt")) == sig_left
                entry = bounds.setdefault(path, [None, None])
                if lower and suffix == "holdMin":
                    entry[0] = c if entry[0] is None else max(entry[0], c)
                if not lower and suffix == "holdMax":
                    entry[1] = c if entry[1] is None else min(entry[1], c)
    return bounds


def shield_limits_check(name: str, spec) -> dict:
    """The Taylor table's state limits lie within the companion's hold bounds."""
    from fractions import Fraction
    from clarity.uniform_model import load
    table = json.loads((ROOT / "clarity/taylor_lookup/inputs" / f"{name}.json").read_text())
    keys = [k.replace("::", ".") for k in load(MODELS[name]).state_keys]
    bounds = companion_hold_bounds(spec)
    rows = []
    for k, (lo, hi) in enumerate(table["limits"]):
        lo, hi = Fraction(lo), Fraction(hi)
        if table["n"] == len(keys):
            candidates = [keys[table["yi"][k]]]
        else:   # a reduced table state: the companion state whose bounds contain the limit
            candidates = [p for p, (a, b) in bounds.items() if a is not None and b is not None and a <= lo and hi <= b]
        ok = len(candidates) == 1 and candidates[0] in bounds and None not in bounds[candidates[0]] \
            and bounds[candidates[0]][0] <= lo and hi <= bounds[candidates[0]][1]
        rows.append(dict(table_limit=[str(lo), str(hi)], state=candidates[0] if len(candidates) == 1 else candidates,
                         companion_bounds=[str(x) for x in bounds.get(candidates[0], [])] if len(candidates) == 1 else None,
                         within=bool(ok)))
    return dict(within=all(r["within"] for r in rows), limits=rows)


def verify_model(name: str, directory: Path, *, nuxmv: Path, timeout_seconds: int = 300) -> dict:
    model = MODELS[name]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    import time as _time
    # The extractor builds the STL IR and every requirement property from it.
    ir = directory / f"{name}.dstl.sysml"
    proof = verify(model, directory / "nuxmv", dt=step_seconds(model), nuxmv=Path(nuxmv),
                   timeout_seconds=timeout_seconds, ir_path=ir)
    _t = _time.perf_counter()
    companion = check_companion(model, ir)
    dstl_seconds = _time.perf_counter() - _t
    spec = companion.pop("_spec")
    shield = shield_limits_check(name, spec)
    verified = bool(proof["verified"]) and shield["within"] and companion["bindings_resolved"] and \
        companion["official_validator"] != "failed"
    report = dict(verified=verified, status="proved" if verified else "failed",
                  scope="uniform: SMV extracted from the SysML model and proved by nuXmv; "
                        "its requirement properties translated from the model's STL IR (DSTL companion)",
                  model=shown(model), model_sha256=_sha256(model),
                  obligations=[dict(name=o["name"], status=o["status"]) for o in proof["obligations"]],
                  dstl_requirements=proof.get("dstl_requirements"), shield_limits=shield,
                  proof=shown(directory / "nuxmv" / "verification.json"), dstl=companion,
                  seconds=dict(extract=proof.get("extract_seconds"), verify=proof.get("verify_seconds"),
                               dstl=dstl_seconds))
    (directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
