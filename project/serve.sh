#!/usr/bin/env bash
set -eu
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
state_dir=${SKILL_WORKBENCH_STATE:-"$HOME/.local/state/skill-workbench"}
mkdir -p -- "$state_dir"
port=${1:-8768}
args=(--port "$port")
if [[ $port == 8768 ]]; then args+=(--browser-port 8769); fi
exec env PYTHONDONTWRITEBYTECODE=1 "${SKILL_WORKBENCH_PYTHON:-python3}" -u "$project_dir/app.py" "${args[@]}" >>"$state_dir/server.log" 2>&1
