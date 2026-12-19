"""The nuXmv job runner of the combined Case B proof (case-b/proof): Job, one proof obligation,
and run_job, which runs nuXmv on it and records the result."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import json, hashlib, re, subprocess, time
from dataclasses import dataclass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Job:
    name: str
    source: str
    expected: str = "proved"
    dependencies: tuple = ()
    statement: str = ""
    engine: str = "ic3"
    selected_property: str = ""


def run_job(job, out, nuxmv, timeout):
    directory = out / job.name
    directory.mkdir()
    source = job.source
    if job.expected == "counterexample":
        selected = (
            job.selected_property
            or {
                "dispatch-reachability": "reachable_dispatch",
                "negative-ignored-alarm": "dispatched_hold_safe",
                "negative-stale-estimate": "checked_current_estimate",
                "negative-changed-action": "dispatched_hold_safe",
                "negative-omitted-case": "unknown_truthful_case_checked",
                "negative-shield-upper-guard": "full_hold_point_safe",
                "negative-untrusted-voltage": "error_recurrence_0",
                "negative-insufficient-envelope": "published_margin_covers_certificate",
                "negative-detector-budget": "accepted_energy_cap",
            }[job.name]
        )
        source = (
            "\n".join(
                line
                for line in source.splitlines()
                if not line.startswith("INVARSPEC")
                or ("NAME " + selected + " :=" in line)
            )
            + "\n"
        )
    smv = directory / "model.smv"
    smv.write_text(source)
    command = directory / "check.cmd"
    # "kind": dual k-induction (MathSAT), sound like IC3 and faster (15 s vs 66 s) on
    # finite case-table invariants (nuXmv manual, check_invar_bmc).
    checking = (
        "check_invar_ic3"
        if job.engine == "ic3"
        else "msat_check_invar_bmc -a dual -k 4"
        if job.engine == "kind"
        else "msat_check_invar_bmc -a falsification -k 8"
    )
    command.write_text(
        "set on_failure_script_quits 1\nread_model -i "
        + smv.name   # nuXmv runs in the directory
        + "\ngo_msat\n"
        + checking
        + "\nquit\n"
    )
    started = time.monotonic()
    try:
        result = subprocess.run(
            [str(nuxmv), "-source", str(command.resolve())],
            cwd=directory,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        transcript = result.stdout + result.stderr
        returncode = result.returncode
    except subprocess.TimeoutExpired as exc:
        transcript = (
            (exc.stdout or b"").decode()
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        transcript += "\nTIMEOUT\n"
        returncode = 124
    (directory / "nuxmv.txt").write_text(transcript)
    outcomes = re.findall(
        r"^-- invariant .*? is (true|false)(?:,.*)?$", transcript, re.M
    )
    errors = bool(
        re.search(
            r"(?im)^.*(?:syntax error|aborting|type error|not supported|Error:).*$",
            transcript,
        )
    )
    expected_count = len(re.findall(r"^INVARSPEC", source, re.M))
    actual = (
        "proved"
        if returncode == 0
        and not errors
        and len(outcomes) == expected_count
        and all(v == "true" for v in outcomes)
        else (
            "counterexample"
            if returncode == 0 and not errors and "false" in outcomes
            else "failed"
        )
    )
    row = dict(
        name=job.name,
        expected=job.expected,
        status=actual,
        passed=actual == job.expected,
        statement=job.statement,
        dependencies=list(job.dependencies),
        invariants=expected_count,
        true=outcomes.count("true"),
        false=outcomes.count("false"),
        returncode=returncode,
        smv_sha256=digest(smv),
        seconds=time.monotonic() - started,
    )
    (directory / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)
    return row
