"""Adapter for the official SysML pilot validator."""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from .contracts import ValidationResult


def validate_sysml(path: str | Path, library_paths: tuple[Path, ...] = ()) -> ValidationResult:
    """Run the configured validator, returning its diagnostics and exact command."""
    raw = os.environ.get("CLARITY_SYSML_VALIDATE_COMMAND", "")
    if not raw.strip():
        # The repository's validator (sysml-models/sysml_validation.py): the OMG pilot
        # implementation kept in tools/sysml_validate/, Java from jdk4py.
        import sys
        repo = Path(__file__).resolve().parents[4]
        sys.path.insert(0, str(repo / "sysml-models"))
        from sysml_validation import validate
        files = (*library_paths, path)
        try:
            return ValidationResult(True, tuple(validate(*files)), tuple(str(f) for f in files), 0)
        except RuntimeError as exc:
            return ValidationResult(False, (str(exc),), tuple(str(f) for f in files), 1)
    try:
        command = shlex.split(raw)
    except ValueError as exc:
        return ValidationResult(False, (f"invalid validator command: {exc}",), (), 127)
    if not command:
        return ValidationResult(False, ("CLARITY_SYSML_VALIDATE_COMMAND is empty",), (), 127)
    # The configured command's final argument is the installed base library;
    # additional libraries follow it, before the companion being checked.
    args = [*command, *(str(Path(p)) for p in library_paths), str(Path(path))]
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
        output = "\n".join(x.strip() for x in (result.stdout, result.stderr) if x.strip())
        diagnostics = tuple(output.splitlines())
        return ValidationResult(result.returncode == 0, diagnostics, tuple(args), result.returncode)
    except OSError as exc:
        return ValidationResult(False, (f"could not run SysML validator: {exc}",), tuple(args), 127)
