#!/usr/bin/env python3
"""CPU integration checks in a NEW output directory; never touches live jobs."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase.build import mx2
from ase.io import read, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--local-model', type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parents[1]
    runner = package/'scripts/run_mace.py'
    config = json.loads((package/'assets/cu.json').read_text())
    config['structure']['file'] = str(package/'assets/cu.extxyz')
    config['runtime'].update(device='cpu', output_root=str(out/'runs'), threads=2)
    config['run'].update(steps=3, log_interval=1, trajectory_interval=1)
    checks = []

    def execute(name, cfg, expected=0, check_only=False):
        cfg_path = out/f'{name}.json'
        cfg_path.write_text(json.dumps(cfg, indent=2))
        cmd = [sys.executable, str(runner), '--config', str(cfg_path)]
        if check_only:
            cmd.append('--check')
        result = subprocess.run(cmd, text=True, capture_output=True)
        (out/f'{name}.console.log').write_text(result.stdout+result.stderr)
        assert result.returncode == expected, (name, result.returncode, result.stdout, result.stderr)
        print(f'{name}: exit {result.returncode}', flush=True)
        if check_only or expected == 3:
            return None
        folder = (Path(cfg['runtime']['output_root'])/'latest').resolve()
        summary = json.loads((folder/'summary.json').read_text())
        return folder, summary

    bad = copy.deepcopy(config)
    bad['run']['typo_steps'] = 3
    execute('reject_unknown_parameter', bad, expected=2, check_only=True)
    checks.append('Unknown parameter rejected before creating a job')

    lock_root = out/'locked_runs'
    lock_root.mkdir()
    locked = copy.deepcopy(config)
    locked['runtime']['output_root'] = str(lock_root)
    with (lock_root/'.cpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute('controlled_lock', locked, expected=3)
        assert sorted(x.name for x in lock_root.iterdir()) == ['.cpu.lock']
    checks.append('Held lock rejects launch without creating/truncating job output')

    folder, summary = execute('cpu_md', config)
    assert summary['status'] == 'complete' and summary['completed_steps'] == 3
    frames = read(folder/'trajectory.traj', index=':')
    assert len(frames) == 4
    for atoms in frames:
        assert len(atoms) == 4 and atoms.pbc.all()
        assert np.isfinite(atoms.positions).all()
        assert np.isfinite(atoms.get_forces()).all()
        assert np.isfinite(atoms.get_potential_energy())
        assert atoms.has('momenta')
    assert (folder/'source/input/cu.extxyz').is_file()
    assert (folder/'run_mace.snapshot.py').is_file()
    checks.append('CPU MP-0 MD writes four complete energy/force/velocity frames and immutable inputs')

    restart = copy.deepcopy(config)
    restart['run'].update(restart=str(folder/'checkpoint.traj'), steps=2)
    resumed, summary = execute('restart', restart)
    assert summary['status'] == 'complete'
    resumed_frames = read(resumed/'trajectory.traj', index=':')
    assert np.allclose(frames[-1].positions, resumed_frames[0].positions)
    assert np.allclose(frames[-1].get_momenta(), resumed_frames[0].get_momenta())
    assert resumed_frames[-1].info['mace_runner_total_steps'] == 5
    assert frames[-1].info['mace_runner_potential'] == resumed_frames[-1].info['mace_runner_potential']
    checks.append('Restart preserves positions/momenta and tracks additional steps')

    mismatch = copy.deepcopy(restart)
    mismatch['model']['dtype'] = 'float64'
    execute('reject_changed_potential', mismatch, expected=2, check_only=True)
    checks.append('Changed potential fingerprint rejected on restart')

    slab = copy.deepcopy(config)
    slab_path = out/'mos2.vasp'
    monolayer = mx2('MoS2', size=(2, 2, 1), vacuum=10.0)
    write(slab_path, monolayer, format='vasp')
    slab['structure'].update(file=str(slab_path), pbc=[True, True, False])
    slab['run']['mode'] = 'single_point'
    folder, summary = execute('different_system_2d', slab)
    assert summary['atoms'] == len(monolayer) and summary['pbc'] == [True, True, False]
    checks.append('Different material/file: synthetic MoS2 POSCAR slab evaluates with 2D PBC')

    distorted = read(package/'assets/cu.extxyz')
    distorted.positions[0, 0] += 0.10
    write(out/'distorted.extxyz', distorted, format='extxyz')
    relax = copy.deepcopy(config)
    relax['structure']['file'] = str(out/'distorted.extxyz')
    relax['run'].update(mode='relax', relax_max_steps=2, fmax_eV_A=1e-8)
    folder, summary = execute('relax_budget', relax, expected=2)
    assert summary['status'] == 'not_converged' and not summary['relaxation_converged']
    relaxed = read(folder/'checkpoint.traj')
    assert np.allclose(distorted.cell, relaxed.cell)
    assert not np.allclose(distorted.positions, relaxed.positions)
    assert np.isfinite(relaxed.get_forces()).all()
    checks.append('FIRE moves atoms, preserves cell, and reports exhausted convergence budget honestly')

    if a.local_model:
        local = copy.deepcopy(config)
        write(out/'cu.cif', read(package/'assets/cu.extxyz'), format='cif')
        local['structure']['file'] = str(out/'cu.cif')
        local['model'].update(family='local', name=None, path=str(a.local_model.resolve()), dtype='float64')
        local['run']['mode'] = 'single_point'
        folder, summary = execute('local_model_float64_cif', local)
        assert summary['status'] == 'complete' and summary['atoms'] == 4
        checks.append('Local trusted checkpoint + float64 + CIF single-point calculation')

    (out/'validation.json').write_text(json.dumps({'status': 'passed', 'checks': checks}, indent=2)+'\n')
    print(json.dumps({'status': 'passed', 'checks': checks}, indent=2), flush=True)


if __name__ == '__main__':
    main()
