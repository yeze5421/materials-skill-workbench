#!/usr/bin/env python3
"""Create an independent, editable MACE job folder without overwriting anything."""
import argparse
import json
from pathlib import Path
import shutil
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sample', choices=('mos2-ws2', 'cu'), default='cu')
    p.add_argument('--structure', type=Path, help='Input geometry for the selected template')
    p.add_argument('--gpu-lock', type=Path, help='Reuse a lock held by existing GPU launchers')
    a = p.parse_args()
    package = Path(__file__).resolve().parents[1]
    config = json.loads((package/'assets'/f'{a.sample}.json').read_text())
    source = a.structure.expanduser() if a.structure else package/'assets'/config['structure']['file']
    if not source.is_file():
        p.error(f'Structure does not exist: {source}; supply --structure PATH')
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'inputs').mkdir()
    (out/'scripts').mkdir()
    shutil.copy2(source, out/'inputs'/source.name)
    config['structure']['file'] = f'inputs/{source.name}'
    if a.gpu_lock:
        config['runtime']['gpu_lock_file'] = str(a.gpu_lock.expanduser().resolve())
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    (out/'python.path').write_text(sys.executable+'\n')
    shutil.copy2(package/'scripts/run_mace.py', out/'scripts/run_mace.py')
    launcher = out/'run.sh'
    launcher.write_text('''#!/usr/bin/env bash
set -euo pipefail
BASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IFS= read -r DEFAULT_PYTHON < "$BASE/python.path"
exec "${MACE_PYTHON:-$DEFAULT_PYTHON}" "$BASE/scripts/run_mace.py" \\
  --config "$BASE/config.json" --background "$@"
''')
    launcher.chmod(0o755)
    print(f'Created: {out}\nEdit: {out}/config.json\nCheck: bash {out}/run.sh --check\nRun: bash {out}/run.sh')


if __name__ == '__main__':
    main()
