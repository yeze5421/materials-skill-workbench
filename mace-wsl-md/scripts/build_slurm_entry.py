#!/usr/bin/env python3
"""Build a self-contained MACE simulation Slurm entry from source files."""
import base64
import hashlib
import io
from pathlib import Path
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FILES = {'run_mace.py': ROOT/'scripts/run_mace.py',
         'slurm_entry.py': ROOT/'scripts/slurm_entry.py',
         'config.example.json': ROOT/'config.example.json'}

TEMPLATE = r'''#!/usr/bin/env bash
#SBATCH --job-name=MACE_SIM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=MACE_SIM_%j.out
#SBATCH --error=MACE_SIM_%j.err

# Copy this ONE file to a job folder containing config.json and its structure.
# Submit: sbatch -p GPU submit_mace_sim.slurm
# Init:   bash submit_mace_sim.slurm --init
# Check:  bash submit_mace_sim.slurm --check
# Resources can be overridden BEFORE the script name: -c 8 -t 24:00:00.
set -Eeuo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${MACE_PYTHON:-}" ]]; then
    python_bin="$MACE_PYTHON"
elif [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
else
    python_bin=python3
fi
launch=("$python_bin" -u - "$@")
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    launch=(srun --exclusive --exact --nodes=1 --ntasks=1 "--cpus-per-task=${SLURM_CPUS_PER_TASK:-2}" --gres=gpu:1 "${launch[@]}")
fi
exec "${launch[@]}" <<'MACE_SIM_EMBEDDED_20261109'
import base64
import hashlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import zipfile

if sys.version_info < (3, 10):
    raise SystemExit('ERROR: Python 3.10+ required. Set MACE_PYTHON to the MACE environment Python.')
PAYLOAD_SHA256 = '__PAYLOAD_HASH__'
PAYLOAD = """
__PAYLOAD__
"""
data = base64.b64decode(PAYLOAD)
if hashlib.sha256(data).hexdigest() != PAYLOAD_SHA256:
    raise SystemExit('ERROR: embedded code checksum mismatch; upload the complete file again.')
expected = {'run_mace.py', 'slurm_entry.py', 'config.example.json'}
with tempfile.TemporaryDirectory(prefix='mace_sim_entry_') as temporary:
    staging = Path(temporary)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if set(archive.namelist()) != expected or len(archive.infolist()) != len(expected):
            raise SystemExit('ERROR: unexpected embedded files')
        for name in sorted(expected):
            (staging/name).write_bytes(archive.read(name))
    sys.argv[0] = str(staging/'slurm_entry.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
MACE_SIM_EMBEDDED_20261109
'''


def main():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in FILES.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 9, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    data = stream.getvalue()
    payload = '\n'.join(textwrap.wrap(base64.b64encode(data).decode('ascii'), width=100))
    content = TEMPLATE.replace('__PAYLOAD_HASH__', hashlib.sha256(data).hexdigest()).replace('__PAYLOAD__', payload)
    output = ROOT/'submit_mace_sim.slurm'
    output.write_text(content, encoding='utf-8', newline='\n')
    print(f'Built {output}: {output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
