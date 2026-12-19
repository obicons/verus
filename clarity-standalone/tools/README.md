# tools

This folder holds the installation helpers, the external tools the pipeline runs (the nuXmv model
checker and the SysML v2 validator), the DSTL library, and programs that the pipeline stages
call; `setup.sh` and the pipeline call them. Apart from the optional check
`sysml_validate/validate.sh`, none needs to be run by hand. The project's terms are
collected in the [glossary](../GLOSSARY.md).

| Path | Contents |
|---|---|
| [`install_nuxmv.py`](install_nuxmv.py) | Downloads the checksum-pinned nuXmv release for this platform and installs it into `nuxmv/` (called by `setup.sh`) |
| [`nuxmv/`](nuxmv/) | `manifest.json` (the pinned releases) and the launcher `bin/nuXmv`; the release itself is installed next to them |
| [`bootstrap/`](bootstrap/) | The pip wheel that `setup.sh` installs into `.venv/` |
| [`sysml_validate/`](sysml_validate/) | The official SysML v2 validator (OMG SysML v2 Pilot Implementation, release 2026-09): the kernel jar, downloaded into `pilot/` on first use from the release in `pilot.json` and checked against its checksums, its library and the launcher (`Validate.java`, compiled as `Validate.class`); the pipeline runs it through `sysml-models/sysml_validation.py`, and `validate.sh` validates every model and the DSTL files |
| [`dstl/`](dstl/) | DSTL, the project's SysML v2 library for signal temporal logic (a logic of conditions over time), with its Python package `clarity_dstl` ([README](dstl/README.md)) |
| [`build_taylor_lookup.py`](build_taylor_lookup.py) | Builds the shield's native table evaluator and, with `--regenerate-tables`, the shield tables (called by `clarity/taylor_lookup/regenerate.py`; [README](../clarity/taylor_lookup/README.md)) |
| [`paper_tables.py`](paper_tables.py) | The summary tables of the base pipeline (the pipeline without an attacker) over the training seeds, in the layout of the ASE 2026 paper, with the per-seed data and the selected controllers (the `paper-tables` stage) |
| [`repair_kf_shields.py`](repair_kf_shields.py) | Builds the **bundles** of the linear models (pendulum, DC motor, buck converter): each model's Kalman filter (KF) and detector parameters with their exact error bounds (the `bundles` stage). It recomputes every proposed bound exactly and keeps only bounds that hold ("repair" in the file names means this step) |
| [`prove_kf_shields.py`](prove_kf_shields.py) | Runs one nuXmv proof obligation and records the result; used by the combined proof (the single proof behind the linear models' certificates, `case-b/proof/`) and by the certificate programs |
| [`prove_kf_repairs.py`](prove_kf_repairs.py) | Re-checks the pendulum and motor bundles exactly and proves their estimator, detector and shield models with nuXmv (run by `case-b/proof/verify_case_b.py`) |
| [`evaluate_repaired_kf_shields.py`](evaluate_repaired_kf_shields.py) | Runs saved controllers of the linear models, with or without sensor attacks, through the certified system (the estimator, the CUSUM (cumulative-sum) attack detector and the shield that run under sensor attack); used by the honest runs (runs without an attacker), the certificate programs and the attack programs |
| [`__init__.py`](__init__.py) | Makes the folder importable as `tools` |
