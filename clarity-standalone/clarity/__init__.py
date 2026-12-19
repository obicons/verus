"""The CLARITY pipeline's implementation; run it through pipeline.py at the repository root."""
import sys
from .paths import ROOT

# Existing shared policy and SysML modules keep their established import names.
for directory in (ROOT/'rl', ROOT/'sysml-models'):
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))
