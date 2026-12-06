#!/usr/bin/env bash
#SBATCH --job-name=MLIP_COMPARE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --output=MLIP_COMPARE_%j.out
#SBATCH --error=MLIP_COMPARE_%j.err

# The default example runs on CPU. Request a GPU with sbatch --gres=gpu:1
# only when the configured backend and device explicitly use CUDA.
# Configure MLIP_COMPARE_HOME once when this file is copied to another job folder.
set -Eeuo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
project_dir="${MLIP_COMPARE_HOME:-$PWD}"
[[ -r "$project_dir/run_compare.sh" ]] || {
    echo 'ERROR: set MLIP_COMPARE_HOME to the full mlip-compare project directory.' >&2
    exit 2
}
exec bash "$project_dir/run_compare.sh" --execute "$@"
