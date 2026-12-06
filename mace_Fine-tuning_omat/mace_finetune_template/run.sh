#!/usr/bin/env bash
# Default: static check only. Explicit --execute starts a new fine-tuning run.
set -Eeuo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python_bin="${MACE_FINETUNE_PYTHON:-$(tr -d '\r\n' < "$project_dir/python.path")}"
if [[ "$python_bin" != */* ]]; then
    python_bin="$(command -v "$python_bin" || true)"
fi
if [[ ! -x "$python_bin" ]]; then
    echo "ERROR: configure python.path or MACE_FINETUNE_PYTHON with a valid MACE Python: $python_bin" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$project_dir/train.py" --config "$project_dir/config.yaml" "$@"
