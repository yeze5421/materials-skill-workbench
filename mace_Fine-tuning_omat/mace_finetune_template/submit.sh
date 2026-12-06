#!/usr/bin/env bash
# Manual local background submission; no training starts without --execute.
set -Eeuo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
case "${1:---help}" in
    --check)
        shift
        exec bash "$project_dir/run.sh" --check "$@"
        ;;
    --execute)
        shift
        ;;
    --help|-h)
        echo 'Check: bash submit.sh --check [--config /path/config.yaml]'
        echo 'Start local background job: bash submit.sh --execute [--config /path/config.yaml]'
        exit 0
        ;;
    *)
        echo 'ERROR: use --check or explicitly --execute.' >&2
        exit 2
        ;;
esac
bash "$project_dir/run.sh" --check "$@"
mkdir -p "$project_dir/jobs"
job_dir="$(mktemp -d "$project_dir/jobs/job_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_XXXXXX")"
printf '%q ' bash "$project_dir/run.sh" --execute "$@" > "$job_dir/command.txt"
printf '\n' >> "$job_dir/command.txt"
nohup bash "$project_dir/run.sh" --execute "$@" > "$job_dir/launch.log" 2>&1 < /dev/null &
job_pid=$!
printf '%s\n' "$job_pid" > "$job_dir/pid"
printf 'Submitted PID: %s\nLaunch log: %s\n' "$job_pid" "$job_dir/launch.log"
printf 'Monitor: tail -f %q\n' "$job_dir/launch.log"
