"""Check the registered reference selected for an exact task/init/seed."""

import argparse
import json
from pathlib import Path

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.references import load_registered_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--init", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-provisional", action="store_true")
    args = parser.parse_args()
    reference = load_registered_reference(Path(__file__).resolve().parents[1], args.run_id,
                                          CaseKey(args.task, args.init, args.seed),
                                          allow_provisional=args.allow_provisional)
    print(json.dumps(reference.diagnostics(), indent=2))


if __name__ == "__main__":
    main()
