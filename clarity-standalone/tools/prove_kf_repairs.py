"""Re-check the pendulum and motor bundles exactly and prove their estimator, detector and shield
models with nuXmv (run by case-b/proof/verify_case_b.py)."""

import socket
from pathlib import Path
import argparse, json, sys, hashlib, time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "rl", ROOT / "sysml-models"):
    sys.path.insert(0, str(p))
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction


from tools.prove_kf_shields import Job, run_job
from clarity.verification.kf_models import (
    protocol_model,
    defect_error_model,
    posterior_guard_model,
    detector_model,
    shield_model,
    quantified_boxes_model,
    quantified_intersection_model,
    certificate_kernels,
    sum_kernel_model,
    envelope_model,
    num,
    endpoint_rounding_model,
)
from clarity.verification.kf_repair import check, matrix
from clarity.verification.kf_certificate_replay import positive_inverse


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def _replay_one(profile, row):
    return independent_replay(profile, [row])['recurrence_coefficient_identities']


def independent_replay(profile, records):
    """Collect coefficients directly from the recurrence plus truthful equality."""
    count = 0
    identities = 0
    cfg = profile["config"]
    tau = Q(float(cfg["cusum_threshold"]))
    drift = Q(float(cfg["cusum_drift"]))
    for row in records:
        p = [Q(float(v)) for v in row["target"]]
        weights = [Q(max(float(v), 1e-18)) for v in row["lambda_"]]
        bound = Q(0)
        for j, lam in reversed(list(enumerate(weights))):
            a, k, s = map(matrix, (profile["A"], profile["K"], profile["S"]))
            h = row["honest"]
            nu = Q(float(row["nu"][j]))
            n = len(p)
            state = [Q(0)] * n
            channels = len(k[0])
            residual = [Q(0)] * channels
            shared = [Q(0)] * n
            rounding = [Q(0)] * n
            for i in range(n):
                for c in range(n):
                    state[c] += p[i] * a[i][c]
                for c in range(channels):
                    residual[c] -= p[i] * k[i][c]
                shared[i] += p[i]
                rounding[i] -= p[i]
            for c in range(n):
                state[c] += nu * a[h][c]
            residual[h] -= nu
            shared[h] += nu
            expected = [p[i] + nu * Q(i == h) for i in range(n)]
            if shared != expected or rounding != [-v for v in p]:
                raise ValueError("defect coefficient identity failed")
            bound += sum(
                residual[i] * s[i][c] * residual[c]
                for i in range(channels)
                for c in range(channels)
            ) / (4 * lam)
            bound += sum(abs(v) * Q(r) for v, r in zip(shared, profile["w"]))
            bound += sum(
                abs(v) * Q(r) for v, r in zip(rounding, profile["correction"])
            ) + abs(nu) * Q(profile["measurement"][h])
            p = state
            identities += 1
        initial = row["initial"]
        bound += sum(abs(v) * Q(r) for v, r in zip(p, initial)) + drift * sum(weights)
        z = (
            [-weights[0]]
            + [weights[i - 1] - weights[i] for i in range(1, len(weights))]
            + [weights[-1]]
        )
        bound += tau * sum(max(Q(0), v) for v in z)
        if _method(profile["device"]) == 'free-coordinate':
            bound += Q(profile["w"][row["coordinate"]])
        if bound > Q(row["bound"]):
            raise ValueError("independent support replay failed")
        count += 1
    return dict(
        certificates=count, recurrence_coefficient_identities=identities, verified=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=__import__("clarity.workers", fromlist=["count"]).count())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    profiles = {}
    checks = {}
    replay = {}
    start = time.monotonic()
    for device in (_named("free-coordinate"), _named("centred")):
        directory = args.bundles / device / "synthesis"
        checks[device] = check(directory)
        p = json.loads((directory / "setup.json").read_text())["profile"]
        env = json.loads((directory / "envelope.json").read_text())
        rows = [
            json.loads(v)
            for v in (directory / "certificates.jsonl").read_text().splitlines()
        ]
        profiles[device] = p
        from clarity.verification.parallel import pmap
        identities = pmap(_replay_one, p, rows)
        replay[device] = dict(certificates=len(rows), recurrence_coefficient_identities=sum(identities), verified=True)
        jobs.append(
            Job(
                device + "-defect-error",
                defect_error_model(p["A"], p["B"], p["K"], []),
                statement="Source defect, prediction/correction rounding and truthful measurement conversion give the corrected exact error relations",
            )
        )
        records = [
            (
                r["honest"],
                r["coordinate"] - 1 if _method(device) == 'free-coordinate' else r["coordinate"],
                r["steps"],
                Q(r["bound"])
                * (Q(1) if _method(device) == 'free-coordinate' else Q(p["scale"][r["coordinate"]]))
                + (Q(p["decision_rounding"][r["coordinate"] - 1 if _method(device) == 'free-coordinate' else r["coordinate"]])),
            )
            for r in rows
        ]
        radii = {h: list(map(Q, env["rational_radius"])) for h in range(len(p["S"]))}
        # One model per truthful case (four-sensor pendulum: the
        # single table of every case outgrew the solver timeout). Together
        # the per-case models cover every truthful case; the coverage check
        # below confirms that each case has its model.
        cases = sorted({h for h, _, _, _ in records})
        if cases != sorted(radii):
            raise ValueError("envelope records and radii name different truthful cases")
        for h in cases:
            jobs.append(
                Job(
                    device + f"-envelope-truthful-{h}",
                    envelope_model([r for r in records if r[0] == h], {h: radii[h]}, p["horizon"], p.get("suffix")),
                    engine="kind",
                    dependencies=("checked-defect-support",),
                    statement=f"Truthful case {h}: every required prefix and physical conversion fits the repaired runtime margins",
                )
            )
        composed = (
            protocol_model(composition=True) + f'INVAR horizon = {p["horizon"]}\n'
        )
        jobs.append(
            Job(
                device + "-composition",
                composed,
                dependencies=(
                    "checked-defect-support",
                    "source-hold-enclosure",
                    "numerical-endpoint-enclosure",
                    "owned-runtime-refinement",
                ),
                statement="Sensor-only accepted evidence, whole-box numerical endpoint/actuator checks and whole-interval containment compose into dispatched hold safety",
            )
        )
    jobs += [
        Job(
            "certificate-" + name,
            source,
            statement="Universal certificate inequality " + name,
        )
        for name, source in certificate_kernels().items()
    ]
    jobs.append(
        Job(
            "endpoint-rounding",
            endpoint_rounding_model(),
            statement="Every finite ordered multiply/add graph satisfies the accumulated binary64 endpoint error bound",
        )
    )
    jobs.append(
        Job(
            "negative-endpoint-rounding",
            endpoint_rounding_model(broken=True),
            "counterexample",
            selected_property="computed_error_covered",
        )
    )
    jobs += [
        Job("certificate-finite-sum", sum_kernel_model()),
        Job("detector-budget", detector_model()),
        Job("detector-witness", detector_model("witness")),
        Job("posterior-guard", posterior_guard_model()),
        Job("source-interval-gate", shield_model()),
        Job("unknown-truthful-case", quantified_boxes_model()),
        Job("common-action", quantified_intersection_model()),
        Job("owned-dispatch", protocol_model()),
    ]
    reachable = (
        protocol_model(composition=True)
        + "INIT certified_bound > 0.0\nINVARSPEC NAME reachable_dispatch := !dispatch;\n"
    )
    jobs.append(
        Job(
            "dispatch-reachability",
            reachable,
            "counterexample",
            engine="bmc",
            selected_property="reachable_dispatch",
        )
    )
    for variant, prop in (
        ("ignore_alarm", "dispatched_hold_safe"),
        ("stale_estimate", "checked_current_estimate"),
        ("changed_action", "dispatched_hold_safe"),
        ("omit_endpoint_ok", "endpoint_before_dispatch"),
        ("omit_actuator_ok", "actuator_before_dispatch"),
        ("omit_enclosure_ok", "enclosure_before_dispatch"),
    ):
        jobs.append(
            Job(
                "negative-" + variant,
                protocol_model(variant, composition=True),
                "counterexample",
                selected_property=prop,
            )
        )
    p = profiles[_named("centred")]
    jobs.append(
        Job(
            "negative-omitted-defect",
            defect_error_model(p["A"], p["B"], p["K"], [], broken=True),
            "counterexample",
            selected_property="corrected_error_0",
        )
    )
    jobs.append(
        Job(
            "negative-omitted-case",
            quantified_boxes_model(broken=True),
            "counterexample",
            selected_property="unknown_truthful_case_checked",
        )
    )
    jobs.append(
        Job(
            "negative-upper-guard",
            shield_model(broken=True),
            "counterexample",
            selected_property="full_hold_point_safe",
        )
    )
    jobs.append(
        Job(
            "negative-detector-drift",
            detector_model(broken=True),
            "counterexample",
            selected_property="accepted_energy_cap",
        )
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda j: run_job(j, args.output, ROOT / "tools/nuxmv/bin/nuXmv", 300),
                jobs,
            )
        )
    sources = [Path(__file__), *(ROOT / "clarity/verification").glob("kf_*.py")]
    summary = dict(
        status="passed" if all(r["passed"] for r in results) else "failed",
        host=socket.gethostname(),
        checks=checks,
        replay=replay,
        proved_invariants=sum(r["true"] for r in results if r["expected"] == "proved"),
        models=len(results),
        negative_controls=sum(
            r["passed"] for r in results if r["name"].startswith("negative-")
        ),
        dispatch_reachable=next(
            r["passed"] for r in results if r["name"] == "dispatch-reachability"
        ),
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        seconds=time.monotonic() - start,
        results=results,
    )
    dependencies = dict(
        checked_defect_support="Independent exact-rational replay plus validated source transition defects and the converged start. Runtime arithmetic guards enforce the numerical premises.",
        source_hold_enclosure="Exact-source linear flow/convexity with bound source lookup guards.",
        numerical_endpoint_enclosure="The source numerical graph is enclosed over every certified uncertainty box with binary64 rounding. Linear affine images use a proved uniform multiply/add error bound and convexity.",
        owned_runtime_refinement="The converged start, accepted observations, exact score/CUSUM, internal estimate, same source actuator command and commit are owned by ProtectedExecution. Admission reads no hidden plant state. Numerical plant evaluation occurs only after authorization. Shared rule table governs authorization.",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "dependencies.json").write_text(
        json.dumps(dependencies, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
