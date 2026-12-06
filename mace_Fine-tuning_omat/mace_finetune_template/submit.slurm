#!/usr/bin/env bash
#SBATCH --job-name=mace_finetune_efs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
# Set partition/account with sbatch flags appropriate for YOUR cluster.
set -Eeuo pipefail
project_dir="${MACE_FINETUNE_PROJECT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$project_dir" || ! -r "$project_dir/run.sh" ]]; then
    echo 'ERROR: submit from the project folder, or export MACE_FINETUNE_PROJECT=/absolute/project/path.' >&2
    exit 2
fi
srun --ntasks=1 bash "$project_dir/run.sh" --execute "$@"
