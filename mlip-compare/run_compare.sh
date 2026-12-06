#!/usr/bin/env bash
# Run from any job directory containing compare.yaml.
# Preview: bash /path/to/mlip-compare/run_compare.sh
# Execute: bash /path/to/mlip-compare/run_compare.sh --execute
set -Eeuo pipefail
project_dir="${MLIP_COMPARE_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}"
[[ -r "$project_dir/scripts/run_compare_job.py" ]] || {
    echo 'ERROR: cannot locate scripts/run_compare_job.py. Set MLIP_COMPARE_HOME to the full mlip-compare project directory.' >&2
    exit 2
}
if [[ -n "${MLIP_COMPARE_PYTHON:-}" ]]; then
    python_bin="$MLIP_COMPARE_PYTHON"
elif [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
else
    python_bin=python3
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$project_dir/scripts/run_compare_job.py" "$@"
