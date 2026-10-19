"""Verify downloaded nominal data against the committed SHA-256 inventory."""

import argparse
import json
from pathlib import Path

from phase_mppi.vla.dataset import verify_run_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    args = parser.parse_args()
    result = verify_run_files(Path(__file__).resolve().parents[1], args.run_id)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        print("Run 'git lfs install' and 'git lfs pull' to fetch any missing recordings.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
