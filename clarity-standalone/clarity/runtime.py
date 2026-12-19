"""Validate the repository-owned environment and native tools."""
import importlib
from pathlib import Path
import subprocess

from .paths import ROOT


def bundled_nuxmv():
    return ROOT/'tools/nuxmv/bin/nuXmv'


def check_environment():
    failures=[]
    for name in ('numpy','scipy','gmpy2'):
        try:
            module=importlib.import_module(name)
            print(f'{name}: {getattr(module,"__version__","installed")}')
        except (ImportError,OSError) as error:
            failures.append(f'{name}: {error}')
    try:
        tool=bundled_nuxmv()
        result=subprocess.run([str(tool),'-h'],capture_output=True,text=True,timeout=15)
        transcript=result.stdout+result.stderr
        if 'This is nuXmv' not in transcript:
            raise RuntimeError(transcript.strip() or f'exit status {result.returncode}')
        print(f'nuXmv: {tool.relative_to(ROOT)}')
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
        failures.append(f'nuXmv: {error}')
    for failure in failures:print('ERROR: '+failure)
    return 1 if failures else 0
