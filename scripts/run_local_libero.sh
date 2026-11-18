#!/usr/bin/env bash
# Run the evaluator or any Python command in the private WSL simulator environment.
set -euo pipefail
runtime=${CS449_SIM_HOME:-"$HOME/.local/share/cs449-sim"}
if [[ ! -x "$runtime/venv/bin/python" ]]; then
    echo "LIBERO environment missing at $runtime/venv; see docs/setup/benchmark_runs.md" >&2
    exit 1
fi
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-"$runtime/libero-config"}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-$MUJOCO_GL}
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$runtime/matplotlib"}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "$runtime/venv/bin/python" "$@"
