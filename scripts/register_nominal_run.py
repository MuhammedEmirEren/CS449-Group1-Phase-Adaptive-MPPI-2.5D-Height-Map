"""Extract, validate and register a complete Colab nominal archive."""

import argparse
import json
from pathlib import Path

from phase_mppi.vla.dataset import register_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    summary, _, manifest = register_run(args.archive, Path(__file__).resolve().parents[1],
                                        progress=lambda message: print(message, flush=True))
    print(json.dumps(summary, indent=2), flush=True)
    print("Manifest:", manifest, flush=True)


if __name__ == "__main__":
    main()
