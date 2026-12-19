"""Source-bound Case B certificate composition: the obligations of the combined proof (verify_case_b.py).

The obligations name models by their SysML-detected methods (clarity.methods), so the source the
proof is bound to is importable from the start: CASE_B_PROOF_SOURCE (the run's source snapshot,
as verify_case_b.py and the tests' fixtures use it), else this repository."""
import os as _os
import sys as _sys
from pathlib import Path as _Path

_SOURCE = _Path(_os.environ.get('CASE_B_PROOF_SOURCE', str(_Path(__file__).resolve().parents[3])))
for _p in (_SOURCE, _SOURCE/'rl', _SOURCE/'sysml-models'):
    if str(_p) not in _sys.path:
        _sys.path.append(str(_p))
