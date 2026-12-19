#!/usr/bin/env python3
"""Compare the SWaT SysML model (swat/model.sysml), run by the CLARITY simulator, with the
2015 SWaT dataset.

Two checks, over one contiguous 1 Hz window of the data:
  closed  the whole model runs from the window's first recorded state; compared are per-tag
          statistics (mean, range, on-fraction, switch rate) and the cycle structure, since
          a free-running loop drifts out of phase with the record.
  replay  the PLCs and actuators are replaced by the recorded actuator status at every
          second; the process, instruments and tanks run, and every analog tag is compared
          point by point (RMSE, worst error) with the record.
With --stl, the model's #Obligation (behavior, STL) requirements are also evaluated over the
closed-loop trace and over the record (stl_eval.py).

Prints a compact report; writes nothing unless --json is given (one small metrics file).

usage: compare.py [--data PATH] [--start TIME] [--hours H] [--mode closed|replay|both]
                  [--stl] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# CLARITY's environment (setup.sh) has no pysysml2, so its parser reads models with its own
# regex reader alone; keep it so where pysysml2 happens to be installed.
sys.modules.setdefault("pysysml2", None)
from simulator import SimulationEngine, SysMLParser  # noqa: E402
from stl_eval import report as stl_report  # noqa: E402

MODEL = HERE / "model.sysml"
DEFAULT_DATA = HERE.parents[2] / "data" / "SWaT" / "normal.csv"

PUMPS = ["P101", "P102", "P201", "P202", "P203", "P204", "P205", "P206", "P301", "P302",
         "P401", "P402", "P403", "P404", "P501", "P502", "P601", "P602", "P603"]
VALVES = ["MV101", "MV201", "MV301", "MV302", "MV303", "MV304"]
ACTUATORS = PUMPS + VALVES + ["UV401"]
LEVELS = {"LIT101": "T101", "LIT301": "T301", "LIT401": "T401"}
ANALOG = ["FIT101", "FIT201", "AIT201", "AIT202", "AIT203", "FIT301", "DPIT301", "FIT401",
          "AIT401", "AIT402", "FIT501", "FIT502", "FIT503", "FIT504", "PIT501", "PIT502",
          "PIT503", "AIT501", "AIT502", "AIT503", "AIT504", "FIT601"]
TAGS = list(LEVELS) + ANALOG + ACTUATORS


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def load(path: Path) -> pd.DataFrame:
    """The dataset as one time-sorted frame without duplicate timestamps. normal.csv holds the
    attack-period record with its attacks cut out (complete columns) followed by two copies of
    the 2015 normal record (some columns empty); a timestamp's complete row is kept."""
    df = pd.read_csv(path, skipinitialspace=True, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["Timestamp"] = pd.to_datetime(df["Timestamp"].str.strip(),
                                     format="%d/%m/%Y %I:%M:%S %p")
    df["_complete"] = df[TAGS].notna().all(axis=1)
    df = (df.sort_values(["Timestamp", "_complete"], ascending=[True, False])
            .drop_duplicates("Timestamp").reset_index(drop=True))
    return df


def window(df: pd.DataFrame, start: str | None, hours: float) -> pd.DataFrame:
    """A contiguous 1 Hz window of the given length; the first one long enough if no start."""
    n = int(hours * 3600)
    gap = df["Timestamp"].diff() != pd.Timedelta(seconds=1)
    seg = gap.cumsum()
    if start is not None:
        i0 = int(df.index[df["Timestamp"] >= pd.Timestamp(start)][0])
    else:
        sizes = seg.value_counts()
        long_enough = sizes[sizes >= n].index
        if len(long_enough) == 0:
            raise SystemExit(f"no contiguous {hours} h window in the data")
        i0 = int(df.index[seg == sorted(long_enough)[0]][0])
    w = df.iloc[i0:i0 + n]
    if len(w) < n or (seg.iloc[i0:i0 + n] != seg.iloc[i0]).any():
        raise SystemExit(f"the {hours} h from {df['Timestamp'][i0]} are not contiguous")
    return fill_missing(w.reset_index(drop=True))


def fill_missing(w: pd.DataFrame) -> pd.DataFrame:
    """Infer the actuator columns the normal record lacks (MV101, MV201, MV303, P201, P202,
    P204) and AIT201 from what the record has. Inferred columns are listed in w.attrs."""
    w = w.copy()
    inferred = []
    rules = {
        "MV101": lambda: np.where(w["FIT101"] > 0.5, 2, 1),
        "MV201": lambda: np.where(w["P101"] == 2, 2, 1),
        "MV303": lambda: np.where(w["P602"] == 2, 2, 1),
        "P201": lambda: np.ones(len(w)),
        "P202": lambda: np.ones(len(w)),
        "P204": lambda: np.ones(len(w)),
        "AIT201": lambda: np.full(len(w), np.nan),
    }
    for tag, rule in rules.items():
        if w[tag].isna().any():
            w[tag] = w[tag].fillna(pd.Series(rule(), index=w.index))
            inferred.append(tag)
    w.attrs["inferred"] = inferred
    return w


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

def key(part: str, attr: str) -> str:
    return f"system::{part}::{attr}"


def initial_overrides(row: pd.Series) -> dict:
    """Parameter values that start the model in the recorded state of one row."""
    o = {}
    for tag, tank in LEVELS.items():
        o[key(tank, "levelMm")] = float(row[tag])
        o[key(tag, "value")] = float(row[tag])
    for tag in ANALOG:
        if not np.isnan(row[tag]):
            o[key(tag, "value")] = float(row[tag])
    if not np.isnan(row["AIT201"]):
        o[key("RAW", "conductivity")] = float(row["AIT201"])
    o[key("RAW", "roFeedHardness")] = float(row["AIT401"])
    for tag in PUMPS:
        o[key(tag, "status")] = int(row[tag])
        o[key(tag, "cmdRun")] = bool(row[tag] == 2)
    for tag in VALVES:
        status = int(row[tag])
        o[key(tag, "status")] = status if status in (1, 2) else 1
        o[key(tag, "cmdOpen")] = bool(status == 2)
    o[key("UV401", "status")] = int(row["UV401"])
    o[key("UV401", "cmdOn")] = bool(row["UV401"] == 2)
    o[key("PLC1", "transferDemand")] = bool(row["P101"] == 2 or row["P102"] == 2)
    uf_on = row["P302"] == 2 or row["P301"] == 2
    o[key("PLC3", "ufPumpOn")] = bool(uf_on and row["MV302"] == 2)
    o[key("PLC3", "ufStep")] = 4 if (uf_on and row["MV302"] == 2) else 0
    o[key("PLC2", "naclDosingEnabled")] = bool(row["P201"] == 2)
    return o


def engine(overrides: dict) -> SimulationEngine:
    parser = SysMLParser(str(MODEL))
    parser.parse()
    e = SimulationEngine(parser)
    e.initialize(overrides)
    return e


def read(e: SimulationEngine) -> np.ndarray:
    s = e.state
    out = [s[key(t, "value")] for t in LEVELS]
    out += [s[key(t, "value")] for t in ANALOG]
    out += [s[key(t, "status")] for t in ACTUATORS]
    return np.array(out, dtype=float)


def run_closed(w: pd.DataFrame) -> np.ndarray:
    e = engine(initial_overrides(w.iloc[0]))
    rows = [read(e)]
    for _ in range(len(w) - 1):
        e.step(1.0)
        rows.append(read(e))
    return np.array(rows)


def run_replay(w: pd.DataFrame, reanchor: int) -> np.ndarray:
    """The plant driven by the recorded actuator status: PLC and actuator steps removed.
    Every `reanchor` seconds the tank levels are reset to the record, so level errors measure
    prediction over that horizon rather than a whole window's integrated drift."""
    e = engine(initial_overrides(w.iloc[0]))
    controlled = {f"system::{t}" for t in ACTUATORS} | {f"system::PLC{i}" for i in range(1, 7)}
    e.parser.step_action_bodies = [(fqn, body) for fqn, body in e.parser.step_action_bodies
                                   if fqn not in controlled]
    status = w[ACTUATORS].to_numpy(dtype=float)
    rows = [read(e)]
    levels = w[list(LEVELS)].to_numpy(dtype=float)
    for i in range(len(w) - 1):
        for j, tag in enumerate(ACTUATORS):
            e.state[key(tag, "status")] = status[i + 1, j]
        if reanchor and i > 0 and i % reanchor == 0:
            for j, tank in enumerate(LEVELS.values()):
                e.state[key(tank, "levelMm")] = levels[i, j]
        e.step(1.0)
        rows.append(read(e))
    return np.array(rows)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------

def switches_per_hour(x: np.ndarray) -> float:
    return float((np.diff(x) != 0).sum() / (len(x) / 3600))


def phase_durations(x: np.ndarray, on: float = 2) -> tuple[float | None, float | None]:
    """Median length (s) of complete on-phases and of complete off-phases."""
    edges = np.flatnonzero(np.diff(x == on)) + 1
    runs = np.split(x == on, edges)[1:-1]
    on_runs = [len(r) for r in runs if r[0]]
    off_runs = [len(r) for r in runs if not r[0]]
    med = lambda v: float(np.median(v)) if v else None
    return med(on_runs), med(off_runs)


def on_periods(x: np.ndarray, on: float = 2) -> list[int]:
    """Seconds between successive switch-ons."""
    starts = np.flatnonzero((x[1:] == on) & (x[:-1] != on)) + 1
    return np.diff(starts).tolist()


def closed_metrics(w: pd.DataFrame, sim: np.ndarray) -> dict:
    data = w[TAGS].to_numpy(dtype=float)
    out = {"levels_and_analog": {}, "actuators": {}, "cycles": {}}
    for j, tag in enumerate(list(LEVELS) + ANALOG):
        d, s = data[:, j], sim[:, j]
        if np.isnan(d).all():
            continue
        out["levels_and_analog"][tag] = {
            "data_mean": round(float(np.nanmean(d)), 3), "sim_mean": round(float(s.mean()), 3),
            "data_p5_p95": [round(float(np.nanpercentile(d, q)), 2) for q in (5, 95)],
            "sim_p5_p95": [round(float(np.percentile(s, q)), 2) for q in (5, 95)],
        }
    base = len(LEVELS) + len(ANALOG)
    for j, tag in enumerate(ACTUATORS):
        d, s = data[:, base + j], sim[:, base + j]
        open_code = 2
        out["actuators"][tag] = {
            "data_on": round(float((d == open_code).mean()), 3),
            "sim_on": round(float((s == open_code).mean()), 3),
            "data_switch_per_h": round(switches_per_hour(d), 2),
            "sim_switch_per_h": round(switches_per_hour(s), 2),
        }
    for tag in ["MV101", "P101", "P302", "P602"]:
        j = base + ACTUATORS.index(tag)
        dp, sp = on_periods(data[:, j]), on_periods(sim[:, j])
        out["cycles"][tag] = {
            "data_count": len(dp) + 1 if dp else int((data[:, j] == 2).any()),
            "sim_count": len(sp) + 1 if sp else int((sim[:, j] == 2).any()),
            "data_median_period_s": float(np.median(dp)) if dp else None,
            "sim_median_period_s": float(np.median(sp)) if sp else None,
            "data_median_on_off_s": phase_durations(data[:, j]),
            "sim_median_on_off_s": phase_durations(sim[:, j]),
        }
    return out


def signals(trace: np.ndarray) -> dict[str, np.ndarray]:
    """A trace in TAGS order as the 'TAG.value' / 'TAG.status' signals requirements read."""
    names = [f"{t}.value" for t in list(LEVELS) + ANALOG] + [f"{t}.status" for t in ACTUATORS]
    return {name: trace[:, j] for j, name in enumerate(names)}


def print_stl(title: str, rows: list[dict]) -> None:
    print(f"\n{title}: requirement  decided-s  failed-s  first-failure-s")
    for r in rows:
        mark = "ok " if r["failed"] == 0 else "FAIL"
        print(f"  {mark} {r['requirement']:45s} {r['decided']:7d} {r['failed']:7d} "
              f"{r['first_failure_s']!s:>9}")


def replay_metrics(w: pd.DataFrame, sim: np.ndarray) -> dict:
    data = w[TAGS].to_numpy(dtype=float)
    out = {}
    for j, tag in enumerate(list(LEVELS) + ANALOG):
        d, s = data[:, j], sim[:, j]
        ok = ~np.isnan(d)
        if not ok.any():
            continue
        err = s[ok] - d[ok]
        scale = float(np.nanpercentile(d, 95) - np.nanpercentile(d, 5)) or 1.0
        out[tag] = {"rmse": round(float(np.sqrt((err ** 2).mean())), 4),
                    "max_abs": round(float(np.abs(err).max()), 4),
                    "rmse_over_p5_p95_range": round(float(np.sqrt((err ** 2).mean())) / scale, 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--start", default=None, help="window start, e.g. '2015-12-23 00:00:00'")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--mode", choices=["closed", "replay", "both"], default="both")
    ap.add_argument("--reanchor", type=int, default=3600,
                    help="replay: reset tank levels to the record every this many s (0: never)")
    ap.add_argument("--stl", action="store_true",
                    help="evaluate the behavior (STL) requirements over the closed loop and data")
    ap.add_argument("--json", type=Path, default=None, help="write the metrics here")
    args = ap.parse_args(argv)

    w = window(load(args.data), args.start, args.hours)
    report = {"window": [str(w["Timestamp"].iloc[0]), str(w["Timestamp"].iloc[-1])],
              "inferred_columns": w.attrs["inferred"]}
    print(f"window {report['window'][0]} .. {report['window'][1]} "
          f"({args.hours} h); inferred: {report['inferred_columns'] or 'none'}")
    if args.mode in ("replay", "both"):
        report["replay"] = replay_metrics(w, run_replay(w, args.reanchor))
        print(f"\nREPLAY (recorded actuators drive the plant; levels re-anchored every "
              f"{args.reanchor or 'never'} s): tag  rmse  max|err|  rmse/range")
        for tag, m in report["replay"].items():
            print(f"  {tag:8s} {m['rmse']:10.4f} {m['max_abs']:10.4f} "
                  f"{m['rmse_over_p5_p95_range']:8.3f}")
    closed = None
    if args.mode in ("closed", "both") or args.stl:
        closed = run_closed(w)
    if args.stl:
        parser = SysMLParser(str(MODEL))
        parser.parse()
        report["stl_simulation"] = stl_report(parser, signals(closed))
        report["stl_data"] = stl_report(parser, signals(w[TAGS].to_numpy(dtype=float)))
        print_stl("STL, closed-loop simulation", report["stl_simulation"])
        print_stl("STL, recorded data" + (f" (inferred: {', '.join(w.attrs['inferred'])})"
                                          if w.attrs["inferred"] else ""), report["stl_data"])
    if args.mode in ("closed", "both"):
        report["closed"] = closed_metrics(w, closed)
        c = report["closed"]
        print("\nCLOSED LOOP: cycles (count, median period s, median on/off s)  data | sim")
        for tag, m in c["cycles"].items():
            print(f"  {tag:6s} {m['data_count']:4d} {m['data_median_period_s']!s:>8} "
                  f"{m['data_median_on_off_s']!s:>16} | {m['sim_count']:4d} "
                  f"{m['sim_median_period_s']!s:>8} {m['sim_median_on_off_s']!s:>16}")
        print("CLOSED LOOP: actuators (on-fraction, switches/h)  data | sim")
        for tag, m in c["actuators"].items():
            print(f"  {tag:6s} {m['data_on']:6.3f} {m['data_switch_per_h']:7.2f} | "
                  f"{m['sim_on']:6.3f} {m['sim_switch_per_h']:7.2f}")
        print("CLOSED LOOP: levels and analog tags (mean; p5..p95)  data | sim")
        for tag, m in c["levels_and_analog"].items():
            print(f"  {tag:8s} {m['data_mean']:9.3f} {m['data_p5_p95']!s:>18} | "
                  f"{m['sim_mean']:9.3f} {m['sim_p5_p95']!s:>18}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
