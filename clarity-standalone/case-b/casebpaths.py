"""Repository paths for the Case B programs.

Every program in case-b/<folder>/ starts with

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import casebpaths

which puts the repository, rl/, sysml-models/ and the Case B folders on the import path.

REPO          the repository root
CASE_B        case-b/
PROOF         case-b/proof/
CERTIFICATES  case-b/certificates/ (the certificates of record)
RUNS          the working folder for runs and certificate-chain outputs, outside the
              checkout (the proof and certificate programs refuse outputs inside the
              source they check): <repository>-runs, next to the repository. Programs
              that write take an --output (or --runs) argument; RUNS is the default.
radius_file(model)  the estimation radius file the tanks and reactor runtime reads: the
              pipeline radius stage's file, which the stage runner passes (CLARITY_RADIUS_FILE);
              no committed radius is read.
"""
import os
import sys
from pathlib import Path

CASE_B = Path(__file__).resolve().parent
REPO = CASE_B.parent
PROOF = CASE_B/'proof'
CERTIFICATES = CASE_B/'certificates'
RUNS = REPO.parent/(REPO.name+'-runs')


def radius_file(model):
    f = os.environ.get('CLARITY_RADIUS_FILE')
    if not f:
        raise RuntimeError(f'{model}: no radius file (CLARITY_RADIUS_FILE: the radius stage\'s envelope.json)')
    return Path(f)

for _p in (REPO, REPO/'rl', REPO/'sysml-models', CASE_B/'attacks', CASE_B/'certificate', CASE_B/'tables', CASE_B/'results', PROOF):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
