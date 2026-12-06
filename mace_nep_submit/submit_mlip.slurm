#!/usr/bin/env bash
#SBATCH --job-name=MLIP_TRAIN
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=MLIP_TRAIN_%j.out
#SBATCH --error=MLIP_TRAIN_%j.err

# Train: sbatch -p GPU submit_mlip.slurm mace all
# Check: bash submit_mlip.slurm mace all --check
# Keep mlip_scripts/ beside this file in the experiment directory.
# Training parameters: mace.yaml for MACE; nep.in for NEP.
set -Eeuo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"

program_dir="${MLIP_SCRIPT_DIR:-$PWD/mlip_scripts}"
for program in external_launcher.py prepare_benchmark.py training_config.py run_experiment.py; do
    [[ -r "$program_dir/$program" ]] || {
        echo "ERROR: missing Python program: $program_dir/$program" >&2
        echo 'Copy mlip_scripts/ into this experiment directory, or set MLIP_SCRIPT_DIR.' >&2
        exit 2
    }
done
program_dir="$(cd -- "$program_dir" && pwd -P)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
else
    python_bin=python3
fi

export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$program_dir/external_launcher.py" "$@"
