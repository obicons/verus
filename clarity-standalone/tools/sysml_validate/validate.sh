#!/bin/bash
# Validate every SysML v2 model and the DSTL library and companions with the OMG SysML v2 Pilot
# Implementation, release 2026-09 (jupyter-sysml-kernel 0.63.0): sysml.library/ and Validate.class
# are in tools/sysml_validate/; the jar is downloaded into pilot/ on first use from the release
# address in pilot.json and checked against its checksums. Each model is checked in its own engine; a DSTL companion
# with the DSTL library. Needs the Python environment from ./setup.sh (its Java comes from jdk4py).
# usage: tools/sysml_validate/validate.sh
set -u
R=$(cd "$(dirname "$0")/../.." && pwd)
"$R/.venv/bin/python" - "$R" <<'PY'
import sys
from pathlib import Path
R = Path(sys.argv[1]); sys.path.insert(0, str(R/'sysml-models'))
from sysml_validation import validate
stl = R/'tools/dstl/sysml/STL.sysml'   # the STL operators, for a model that imports them
uses_stl = lambda p: 'import STL::' in p.read_text()
checks = [(f'uniform/{p.parent.name}', [stl, p] if uses_stl(p) else [p])
          for p in sorted((R/'sysml-models/uniform').glob('*/model.sysml'))]
checks += [('dstl/STL.sysml', [stl])]
checks += [(d, [R/'sysml-models'/d/'model.sysml']) for d in ('thermostat', 'cruise-controller-model', 'mixing-sysml-model')]
library = R/'tools/dstl/sysml/DSTL.sysml'
checks += [('dstl/DSTL.sysml', [library])] + [(f'dstl/{p.name}', [library, p]) for p in sorted((R/'tools/dstl/companions').glob('*.dstl.sysml'))]
failed = 0
for name, files in checks:
    try:
        messages = validate(*files); print(f'{name:34s} valid  warnings {sum(":WARNING:" in m for m in messages)}')
    except RuntimeError as exc:
        failed += 1; print(f'{name:34s} INVALID  {exc}')
sys.exit(1 if failed else 0)
PY
