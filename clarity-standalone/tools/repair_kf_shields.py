"""Construct and independently check the linear models' KF bundles (pendulum, motor, buck), from the
pipeline's kf-synthesis stage."""

import socket
from pathlib import Path
import sys, argparse, json

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "rl", ROOT / "sysml-models"):
    sys.path.insert(0, str(path))


from clarity.verification.kf_repair import construct, check

DEVICES = tuple(__import__("clarity.methods", fromlist=["linear_models"]).linear_models())   # the linear models (detected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", choices=[*DEVICES, "all"], default="all"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--horizon", type=int, help="attack length N; default: the synthesis's")
    parser.add_argument("--record", type=Path, help="the synthesis to build from (the pipeline's kf-synthesis stage; required to construct)")
    args = parser.parse_args()
    if not args.check and (args.record is None or args.device == "all"):
        parser.error("constructing a bundle needs one --device and its --record")
    for device in DEVICES if args.device == "all" else [args.device]:
        directory = args.output / device / "synthesis"
        result = (
            check(directory)
            if args.check
            else construct(
                device, args.record, directory, args.horizon
            )
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
