#!/usr/bin/env python3
"""Witness (lower bound): every behavior (STL) requirement of the SWaT model holds, yet T301
overflows (DEPENDENCY-ANALYSIS.md, section 6).

Stage 1/2 adversary: above T301's H level the transfer pump is stopped 1 s in every 6 and MV201
reports closed 1 s in every 7 (a reversal mid-travel); all other PLCs are the model's own.
With --attack, only the listed PLCs (1, 2 or both) misbehave; the other keeps its own logic.
Usage, from sysml-models/: ../.venv/bin/python swat/witness_t301_overflow.py [--attack 1,2]"""
import sys
sys.modules.setdefault("pysysml2", None)
from pathlib import Path
SM = str(Path(__file__).resolve().parents[1])
sys.path[:0] = [SM, SM + "/swat"]
import argparse
import numpy as np
from simulator import SysMLParser, SimulationEngine
from compare import LEVELS, ANALOG, ACTUATORS, read, signals
from stl_eval import report

ap = argparse.ArgumentParser()
ap.add_argument("--attack", default="1,2", help="compromised PLCs among 1 and 2")
attacked = {int(i) for i in ap.parse_args().attack.split(",")}
p = SysMLParser(SM + "/swat/model.sysml"); p.parse()
e = SimulationEngine(p)
# PLC1 and PLC2 never stop the transfer or close MV201 themselves; the adversary does.
overrides = {}
if 1 in attacked:
    overrides["system::PLC1::lit301High"] = 1e9
if 2 in attacked:
    overrides["system::PLC2::lit301High"] = 1e9
e.initialize(overrides)
S = e.state
k = lambda part, a: f"system::{part}::{a}"
rows, hours = [read(e)], 3
for t in range(hours * 3600):
    high = S[k("LIT301", "value")] >= 999.5
    if 1 in attacked:
        off = high and t % 6 == 0
        S[k("P101", "faulted")] = off      # PLC1 commands; a 'fault' sample stops both pumps
        S[k("P102", "faulted")] = off
    if 2 not in attacked:
        e.step(1.0); rows.append(read(e)); continue
    st, el = S[k("MV201", "status")], S[k("MV201", "travelElapsed")]
    if high:
        if st == 2:
            S[k("MV201", "cmdOpen")] = False       # first close
        elif st == 1:
            S[k("MV201", "cmdOpen")] = True
        elif st == 0 and S[k("MV201", "cmdOpen")] and el >= 5:
            S[k("MV201", "cmdOpen")] = False       # reverse before it opens: closed again at 7 s
    elif st != 2:
        S[k("MV201", "cmdOpen")] = True
    e.step(1.0)
    rows.append(read(e))
trace = np.array(rows)
sig = signals(trace)
lit301 = sig["LIT301.value"]
over = np.flatnonzero(lit301 >= 1200)
print(f"attacked PLCs {sorted(attacked)}: max LIT301 {lit301.max():.1f} mm; first at HH (1200 mm): "
      f"{over[0] if len(over) else None} s")
fails = [r for r in report(p, sig) if r["failed"]]
print("behavior requirements failing:", fails or "none (all 25 hold)")
sig.update({f"{tank}.levelMm": sig[f"{tag}.value"] for tag, tank in LEVELS.items()})
prot = report(p, sig, kinds=("Prohibition",))
print("safety:", {r["requirement"]: r["failed"] for r in prot})
