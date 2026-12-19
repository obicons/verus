"""SysML-to-SMV extraction and isolated nuXmv proof execution."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable


from clarity.paths import ROOT, shown
EXTRACTOR = ROOT / "sysml-models" / "mc-extract.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return value or "invariant"


@dataclass(frozen=True)
class Obligation:
    index: int
    name: str
    kind: str
    line_index: int
    source_line: str


def _invariant_obligations(source: str) -> list[Obligation]:
    """Identify every single-line INVARSPEC and its source requirement."""
    obligations: list[Obligation] = []
    pending_requirement: str | None = None
    for line_index, line in enumerate(source.splitlines()):
        stripped = line.strip()
        if stripped.startswith("-- Requirement:"):
            pending_requirement = stripped.split(":", 1)[1].strip()
            continue
        if stripped.startswith("INVARSPEC"):
            index = len(obligations) + 1
            if pending_requirement is None:
                name = f"Auxiliary invariant {index}"
                kind = "auxiliary"
            else:
                name = pending_requirement
                kind = "requirement"
            obligations.append(Obligation(
                index=index,
                name=name,
                kind=kind,
                line_index=line_index,
                source_line=line,
            ))
            pending_requirement = None
            continue
        if stripped and not stripped.startswith("--"):
            pending_requirement = None
    return obligations


def _isolated_source(source: str, selected: Obligation) -> str:
    """Return the same transition system with exactly one INVARSPEC."""
    lines = source.splitlines()
    for obligation in _invariant_obligations(source):
        if obligation.line_index != selected.line_index:
            lines[obligation.line_index] = (
                f"-- isolated-out obligation {obligation.index}")
    isolated = "\n".join(lines) + "\n"
    if len(re.findall(r"^INVARSPEC\b", isolated, re.MULTILINE)) != 1:
        raise RuntimeError("failed to isolate exactly one invariant")
    return isolated


def _run_obligation(obligation: Obligation, source: str, directory: Path,
                    nuxmv: Path, timeout_seconds: int,
                    engine: str = "ic3") -> dict:
    commands_by_engine = {
        "ic3": "check_invar_ic3",
        "induction": "msat_check_invar_bmc -a classic",
        "falsification": "msat_check_invar_bmc -a falsification -k 1",
        # k-induction (the dual algorithm) up to bound 20: a "true" verdict is a proof, like IC3's
        "k-induction": "msat_check_invar_bmc -a dual -k 20",
    }
    check_command = commands_by_engine[engine]
    directory.mkdir(parents=True, exist_ok=False)
    smv = directory / "model.smv"
    smv.write_text(_isolated_source(source, obligation))
    commands = directory / f"check_{engine}.cmd"
    commands.write_text(
        "set on_failure_script_quits 1\n"
        f"read_model -i {smv.name}\n"   # nuXmv runs in the directory
        "go_msat\n"
        f"{check_command}\n"
        "quit\n")
    try:
        checked = subprocess.run(
            [str(nuxmv.resolve()), "-source", str(commands.resolve())],
            cwd=directory, text=True, capture_output=True,
            timeout=timeout_seconds,
        )
        transcript = checked.stdout + checked.stderr
        returncode = checked.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(
            exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(
            exc.stderr, bytes) else (exc.stderr or "")
        transcript = stdout + stderr + "\nTIMEOUT\n"
        returncode = 124

    transcript_path = directory / "nuxmv.txt"
    transcript_path.write_text(transcript)
    # nuXmv prints a property with a case expression over several lines.
    outcomes = re.findall(
        r"^-- invariant .*? is (true|false)(?:, a counter-example of size \d+ exists)?[ \t]*$",
        transcript, re.MULTILINE | re.DOTALL)
    tool_errors = re.findall(
        r"(?:^|\n)(?:file .*?: line \d+: .* undefined|"
        r".*syntax error.*|.*aborting ['\"]source .*|Error: .*)",
        transcript,
        re.IGNORECASE,
    )
    if returncode == 124:
        status = "timeout"
    elif tool_errors:
        status = "error"
    elif outcomes == ["true"] and returncode == 0:
        status = "proved"
    elif outcomes == ["false"]:
        status = "disproved"
    elif returncode != 0:
        status = "error"
    else:
        status = "inconclusive"

    return {
        "index": obligation.index,
        "name": obligation.name,
        "kind": obligation.kind,
        "status": status,
        "nuXmv_returncode": returncode,
        "nuXmv_results": outcomes,
        "nuXmv_errors": tool_errors,
        "smv": shown(smv),
        "smv_sha256": _sha256(smv),
        "transcript": shown(transcript_path),
    }


def _run_direct_certificate(
    obligation: Obligation,
    smv: Path,
    directory: Path,
    certifier: Callable[[Path], dict],
) -> dict:
    """Run a fail-closed analytical certifier on the full emitted model."""
    directory.mkdir(parents=True, exist_ok=False)
    try:
        certificate = certifier(smv)
        proved = certificate.get("proved") is True
        status = "proved" if proved else "inconclusive"
        error = None
    except Exception as exc:  # certificate failures are evidence, not crashes
        certificate = None
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
    certificate_path = directory / "certificate.json"
    certificate_path.write_text(
        json.dumps(certificate, indent=2, sort_keys=True) + "\n"
        if certificate is not None else "null\n")
    return {
        "index": obligation.index,
        "name": obligation.name,
        "kind": obligation.kind,
        "status": status,
        "method": "direct-analytical-certificate",
        "error": error,
        "certificate": shown(certificate_path),
        "smv": shown(smv),
        "smv_sha256": _sha256(smv),
    }


def verify(model: Path, out_dir: Path, *, dt: float, nuxmv: Path,
           timeout_seconds: int = 300, ir_path: Path | None = None,
           obligation_certifiers: dict[
               str, Callable[[Path], dict]] | None = None) -> dict:
    """Extract once and check every invariant in a separate nuXmv process.

    A timeout, counterexample, or tool error is recorded for that obligation
    and does not prevent the remaining obligations from running.  The return
    value is a certificate only when every emitted obligation is proved.
    The extractor writes the model's STL IR (the DSTL companion) to ir_path
    (default out_dir/model.dstl.sysml); every requirement property comes from it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.resolve()
    smv = out_dir / "model.smv"
    import time as _time
    _t0 = _time.perf_counter()
    ir = Path(ir_path) if ir_path is not None else out_dir / "model.dstl.sysml"
    extract = subprocess.run(
        [sys.executable, str(EXTRACTOR), str(model), "--dt", str(dt),
         "-o", str(smv), "--ir", str(ir)],
        cwd=ROOT, text=True, capture_output=True, timeout=timeout_seconds,
    )
    extract_seconds = _time.perf_counter() - _t0
    (out_dir / "extract.log").write_text(extract.stdout + extract.stderr)
    if extract.returncode != 0 or not smv.is_file():
        raise RuntimeError(
            f"SysML-to-SMV extraction failed; see {out_dir / 'extract.log'}")

    source = smv.read_text()
    # The requirement properties come from the STL IR (mc-extract.py); the
    # record gives each one's IR and direct translations.
    dstl_records = json.loads(ir.with_suffix(".json").read_text())
    obligations = _invariant_obligations(source)
    if not obligations:
        raise RuntimeError("extractor emitted no checkable invariant obligations")

    obligation_root = out_dir / "obligations"
    obligation_root.mkdir(exist_ok=False)
    results = []
    _t1 = _time.perf_counter()
    obligation_certifiers = obligation_certifiers or {}
    for obligation in obligations:
        directory = obligation_root / (
            f"{obligation.index:03d}-{_slug(obligation.name)}")
        if obligation.name in obligation_certifiers:
            results.append(_run_direct_certificate(
                obligation, smv, directory,
                obligation_certifiers[obligation.name]))
        else:
            # IC3 first. Where IC3 ends without a verdict (a timeout or inconclusive), k-induction,
            # a second complete method, checks the same isolated model: the nuXmv builds differ by
            # platform, and the macOS build's IC3 misses some proofs that the Linux build finds.
            result = _run_obligation(obligation, source, directory, nuxmv, timeout_seconds)
            if result["status"] in ("timeout", "inconclusive"):
                second = _run_obligation(obligation, source, directory / "k-induction", nuxmv,
                                         timeout_seconds, engine="k-induction")
                result = dict(second, engine="k-induction", ic3_attempt=result)
            else:
                result = dict(result, engine="ic3")
            results.append(result)

    requirement_results = [
        result for result in results if result["kind"] == "requirement"]
    verified = bool(results) and all(
        result["status"] == "proved" for result in results)
    report = {
        "model": shown(model),
        "model_sha256": _sha256(model),
        "smv": shown(smv),
        "smv_sha256": _sha256(smv),
        "method": ("hybrid-isolated-ic3-and-direct-certificate"
                   if obligation_certifiers else "isolated-check_invar_ic3")
                  + ("; k-induction where IC3 gave no verdict"
                     if any(r.get("engine") == "k-induction" for r in results) else ""),
        "timeout_seconds_per_obligation": timeout_seconds,
        "emitted_invarspec_count": len(obligations),
        "requirement_count": len(requirement_results),
        "obligations": results,
        "verified": verified,
        "extract_seconds": extract_seconds,
        "dstl_requirements": dstl_records,
        "ir": shown(ir),
        "ir_sha256": _sha256(ir),
        "verify_seconds": _time.perf_counter() - _t1,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
