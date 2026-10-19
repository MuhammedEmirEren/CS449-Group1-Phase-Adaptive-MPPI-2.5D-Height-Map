"""Inspect a downloaded episode without importing a simulator or model."""

import argparse
import json

from phase_mppi.vla.trajectory import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_directory")
    args = parser.parse_args()
    trace = load_trajectory(args.episode_directory)
    print(json.dumps(dict(metadata=trace.metadata,
                          array_shapes={key: list(a.shape) for key, a in trace.arrays.items()}),
                     indent=2))


if __name__ == "__main__":
    main()

