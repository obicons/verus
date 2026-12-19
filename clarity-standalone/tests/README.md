# tests

This folder holds the repository's test suite (pytest). It covers the pipeline's stages (its
named steps, each saving its outputs for later commands), the SysML simulator and extraction,
training, the shields, and the estimators, detectors and runtime of the sensor-attack setting.
Run it from the repository root:

```sh
.venv/bin/python -m pytest -q tests
```

The first run builds the generated files the tests read, and later runs reuse them: the shield
tables (with every core unless `CLARITY_WORKERS` is set), and a short-trained rotary pendulum
controller in `../<repository>-runs/test-controllers/`, next to the checkout (`<repository>` is
the checkout's folder name; see `conftest.py`). The long-running tests (`test_kf_envelope.py`)
run only with `CLARITY_LONG_TESTS=1`. Other tests live elsewhere: the DSTL library's in
[`tools/dstl/tests/`](../tools/dstl/tests/) ([README](../tools/dstl/README.md#4-tests-and-audits)),
and those of the combined proof (`case-b/proof/test_*.py`, the proof behind the linear models'
certificates) and of the episode certificate (`case-b/certificate/test_episode.py`), which run
inside the pipeline's `proof` and `certificate` stages. The project's terms are collected in the
[glossary](../GLOSSARY.md).

Terms used in the table: the **linear models** are the pendulum, the DC motor and the buck
converter (dynamics linear in the state and the input); their state estimator is a Kalman filter
(**KF**), and a **bundle** is a model's KF and detector parameters with their exact error bounds.
The coupled tanks and the reactor use a fixed-gain extended Kalman filter (**EKF**), whose
**certified radius** is a proven bound on its estimation error.

| Files | What they test |
|---|---|
| [`conftest.py`](conftest.py), [`_bootstrap.py`](_bootstrap.py) | Shared setup: builds the generated files, names the test controllers, builds KF bundles in a temporary folder; sets the import path |
| `test_stage_*.py`, `test_honest_merge.py`, `test_timing.py`, `test_paths.py`, `test_cert_loc.py` | The stage machinery: stage groups, reuse of saved stages, the merge of the honest runs' summaries (runs without an attacker), timing, file names in records, the lines-of-code count |
| `test_runtime_setup.py` | Installation: the nuXmv installer's checksum checks, `setup.sh`'s compiler checks, `pipeline.py --check` |
| `test_hold_rate_program.py`, `test_scan_clock.py` | The SysML simulator: compiled hold rates and decision timing |
| `test_spec_helper.py`, `test_response_timing.py` | The discrete models' environment and shield ([`rl/`](../rl/)) |
| `test_numpy_backend.py`, `test_numpy_faithful.py` | Proximal policy optimization (PPO) in NumPy |
| `test_continuous_*.py` | The continuous controller path and its training modes |
| `test_pendulum_*.py` | The rotary inverted pendulum: physics, scenarios, reward, its shield class, controller loading |
| `test_prepared_devices.py` | The buck converter and coupled tanks shields |
| `test_linear_*.py`, `test_shared_linear_runtime.py` | The linear models' extraction from SysML, its independent checks, the shared runtime, and classical sensor attacks |
| `test_kf_*.py` | The KF certified system (the estimator, the CUSUM (cumulative-sum) attack detector and the shield that run under sensor attack): error bounds, the nuXmv model of the runtime, detector and shield guards, evaluation |
| `test_radius_search.py` | The EKF models' certified-radius search |
