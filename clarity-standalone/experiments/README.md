# Results folders

This folder holds a pipeline run's recorded results: the results document, the base pipeline's
summary tables and, when the run made them, the results of the optional attack runs (the hidden-attack bounds:
bounds on how close an attack that raises no alarm can bring a model to a safety limit;
[`case-b/EXPERIMENTS.md`](../case-b/EXPERIMENTS.md) section 5). The pipeline's
`record-results` stage writes them here; the repository holds `results_payload/` and
`paper_tables/` from its reference run, a run without attack runs
([repository README, section 10](../README.md#10-reproducing-the-results)). The
[glossary](../GLOSSARY.md) collects the terms used.

| Folder | Contents | Produced by |
|---|---|---|
| [`results_payload/`](results_payload/) | **The results document** ([`README.md`](results_payload/README.md)) and `results.json`: every recorded number, with copies of the base-pipeline tables it draws on (`base-*`) and the certification method's line counts (`case-b-loc-*.json`) | the `results` stage (`case-b/results/results_payload.py`) |
| [`paper_tables/`](paper_tables/) | The base pipeline's results (the stages from a SysML model to an evaluated controller, with no attacker) in the layout of Tables 2-4 of the CLARITY paper (ASE 2026) (`tables.md`, `tables.json`), the per-seed data (`per-seed.csv`) and the selected controllers (`controllers/<model>/seed-<seed>.npz`) | the `paper-tables` stage (`tools/paper_tables.py`) |
| `attack_runs/` | Only after a run with attack runs (`--batteries`; not committed): one folder per run (`<run>/`) with its `result.json` (passed; the bound, the tests' counts, or the reason it is not established) and its programs' time files (`<step>.time`); the threshold sweep's radius run also keeps `radius-by-tau.json` | the `battery@<run>` stages (`case-b/attacks/run_attacks.py`) |

The `record-results` stage of a new run replaces `results_payload/` and `paper_tables/`, and
replaces `attack_runs/` only when the run has attack runs. It keeps no large intermediate data
(trajectories, per-step logs, the reached cells of the bounds).

The certificates of record are not here: the `record` stage writes them to
`case-b/certificates/` (generated, not committed).
