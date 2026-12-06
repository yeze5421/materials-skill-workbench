#!/usr/bin/env python3
"""Config-driven ASE/MACE jobs. Linux/WSL runtime; JSON configuration."""
import argparse
import copy
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

DEFAULTS = {
    'schema_version': 1, 'name': 'mace-job',
    'structure': {'file': None, 'format': None, 'index': -1,
                  'repeat': [1, 1, 1], 'pbc': None},
    'model': {'family': 'mp', 'name': 'small', 'path': None, 'head': None,
              'dtype': 'float32', 'trusted': False, 'dispersion': False,
              'dispersion_xc': 'pbe', 'dispersion_damping': 'bj',
              'enable_cueq': False},
    'run': {'mode': 'md', 'steps': 20, 'temperature_K': 300.0,
            'timestep_fs': 1.0, 'friction_per_fs': 0.002, 'seed': 2026,
            'log_interval': 10, 'trajectory_interval': 20, 'fix_com': True,
            'restart': None, 'fmax_eV_A': 0.05, 'relax_max_steps': 200},
    'runtime': {'device': 'cuda', 'threads': 2, 'memory_fraction': 0.8,
                'output_root': 'runs', 'gpu_lock_file': None,
                'expandable_segments': True},
}


def dump(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve(base, value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Paths must be nonempty strings')
    p = Path(value).expanduser()
    return str((p if p.is_absolute() else base / p).resolve())


def merge(default, supplied, where='config'):
    if not isinstance(supplied, dict):
        raise ValueError(f'{where} must be a JSON object')
    unknown = supplied.keys() - default.keys()
    if unknown:
        raise ValueError(f'Unknown keys in {where}: {sorted(unknown)}')
    result = copy.deepcopy(default)
    for key, value in supplied.items():
        result[key] = merge(default[key], value, f'{where}.{key}') if isinstance(default[key], dict) else value
    return result


def number(value, label, minimum=0, strict=True, integer=False):
    valid_type = type(value) is int if integer else type(value) in (int, float)
    if not valid_type or not math.isfinite(value) or (value <= minimum if strict else value < minimum):
        raise ValueError(f'{label} must be a finite {"integer" if integer else "number"} '
                         f'{">" if strict else ">="} {minimum}')


def load_config(path, args):
    path = Path(path).resolve()
    c = merge(DEFAULTS, json.loads(path.read_text(encoding='utf-8-sig')))
    if type(c['schema_version']) is not int or c['schema_version'] != 1:
        raise ValueError('Only schema_version=1 is supported')
    if not isinstance(c['name'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', c['name']):
        raise ValueError('name: use 1-64 ASCII letters, digits, underscores or hyphens')
    s, m, r, rt = (c[k] for k in ('structure', 'model', 'run', 'runtime'))
    if args.device:
        rt['device'] = args.device
    if args.steps is not None:
        r['steps'] = args.steps
    if args.output_root:
        rt['output_root'] = str(Path(args.output_root).resolve())
    if args.restart:
        r['restart'] = str(Path(args.restart).resolve())
    for d, key in ((s, 'file'), (m, 'path'), (r, 'restart'), (rt, 'output_root'), (rt, 'gpu_lock_file')):
        d[key] = resolve(path.parent, d[key])
    if not isinstance(s['repeat'], list) or len(s['repeat']) != 3:
        raise ValueError('structure.repeat needs three positive integers')
    for x in s['repeat']:
        number(x, 'structure.repeat', integer=True)
    if s['pbc'] is not None and (not isinstance(s['pbc'], list) or len(s['pbc']) != 3
                                 or any(type(x) is not bool for x in s['pbc'])):
        raise ValueError('structure.pbc must be null or three JSON booleans')
    if type(s['index']) is not int:
        raise ValueError('structure.index must be an integer frame index')
    if s['format'] is not None and not isinstance(s['format'], str):
        raise ValueError('structure.format must be null or an ASE format name')
    if r['mode'] not in ('single_point', 'relax', 'md'):
        raise ValueError('run.mode must be single_point, relax, or md')
    if m['family'] not in ('mp', 'off', 'local'):
        raise ValueError('model.family must be mp, off, or local')
    if m['dtype'] not in ('float32', 'float64'):
        raise ValueError('model.dtype must be float32 or float64')
    if m['family'] == 'local':
        if not m['path'] or not Path(m['path']).is_file():
            raise ValueError('local model requires an existing model.path file')
    elif m['path'] is not None or not isinstance(m['name'], str) or not m['name']:
        raise ValueError('Foundation models require an explicit name and path=null')
    if m['head'] is not None and not isinstance(m['head'], str):
        raise ValueError('model.head must be null or a string')
    for d, keys in ((m, ('trusted', 'dispersion', 'enable_cueq')),
                    (r, ('fix_com',)), (rt, ('expandable_segments',))):
        for key in keys:
            if type(d[key]) is not bool:
                raise ValueError(f'{key} must be a JSON boolean')
    if not m['trusted']:
        raise ValueError('MACE loads Python model objects. Use only a trusted checkpoint; '
                         'set model.trusted=true after establishing its origin.')
    if m['dispersion'] and m['family'] == 'off':
        raise ValueError('Do not add D3 to MACE-OFF models that already include dispersion')
    if m['dispersion_damping'] not in ('bj', 'zero', 'zerom', 'bjm'):
        raise ValueError('Unsupported D3 damping')
    if m['dispersion'] and importlib.util.find_spec('torch_dftd') is None:
        raise ValueError('D3 requested but torch-dftd is not installed in this environment')
    if m['enable_cueq'] and importlib.util.find_spec('cuequivariance_torch') is None:
        raise ValueError('CuEq requested but cuequivariance_torch is not installed')
    for key in ('steps', 'log_interval', 'trajectory_interval', 'relax_max_steps'):
        number(r[key], f'run.{key}', integer=True)
    number(r['seed'], 'run.seed', strict=False, integer=True)
    for key in ('temperature_K', 'timestep_fs', 'friction_per_fs', 'fmax_eV_A'):
        number(r[key], f'run.{key}')
    number(rt['threads'], 'runtime.threads', integer=True)
    number(rt['memory_fraction'], 'runtime.memory_fraction')
    if rt['memory_fraction'] > 1 or rt['device'] not in ('cuda', 'cpu'):
        raise ValueError('Use device=cuda/cpu and 0 < memory_fraction <= 1')
    if r['restart']:
        if r['mode'] != 'md' or s['repeat'] != [1, 1, 1]:
            raise ValueError('Restart is MD-only and cannot repeat the checkpoint cell')
    source = r['restart'] or s['file']
    if not source or not Path(source).is_file():
        raise ValueError(f'Structure/checkpoint file not found: {source}')
    return c, path


def potential_identity(c):
    spec = copy.deepcopy(c['model'])
    for key in ('trusted', 'enable_cueq'):
        spec.pop(key)
    if spec['family'] == 'local':
        spec['sha256'] = sha256(spec.pop('path'))
        spec.pop('name')
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def load_atoms(c, identity):
    import numpy as np
    from ase.io import read
    s, r = c['structure'], c['run']
    if r['restart']:
        atoms = read(r['restart'], index=-1)
        if not atoms.has('momenta'):
            raise ValueError('Checkpoint has no velocities/momenta')
        if atoms.info.get('mace_runner_potential') != identity:
            raise ValueError('Checkpoint model fingerprint missing or different. '
                             'For a new potential, use it as structure.file for a new run.')
        if s['pbc'] is not None and not np.array_equal(atoms.pbc, s['pbc']):
            raise ValueError('Restart boundary conditions do not match')
    else:
        atoms = read(s['file'], index=s['index'], format=s['format'])
        if s['pbc'] is not None:
            atoms.pbc = s['pbc']
        atoms = atoms.repeat(s['repeat'])
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError('Structure must contain atoms and finite coordinates/cell')
    periodic_vectors = atoms.cell.array[atoms.pbc]
    if len(periodic_vectors) and np.linalg.matrix_rank(periodic_vectors) != len(periodic_vectors):
        raise ValueError('Periodic cell vectors must be nonzero and independent')
    if r['restart'] and not np.isfinite(atoms.get_momenta()).all():
        raise ValueError('Checkpoint momenta are not finite')
    return atoms


def make_calculator(c):
    import torch
    from mace.calculators import MACECalculator, mace_mp, mace_off
    m, rt = c['model'], c['runtime']
    kw = dict(device=rt['device'], default_dtype=m['dtype'], enable_cueq=m['enable_cueq'])
    if m['head'] is not None:
        kw['head'] = m['head']
    if m['family'] == 'mp':
        # Reject URLs, arbitrary paths and unknown aliases rather than changing model family.
        from mace.calculators.foundations_models import mace_mp_names
        if m['name'] not in mace_mp_names:
            raise ValueError(f'Unknown MACE-MP alias {m["name"]}; use family=local for a model file')
        base = mace_mp(model=m['name'], dispersion=False, **kw)
    elif m['family'] == 'off':
        if m['name'] not in ('small', 'medium', 'large'):
            raise ValueError('MACE-OFF23 name must be small, medium or large')
        base = mace_off(model=m['name'], **kw)
    else:
        # Path object avoids treating user filenames as glob patterns.
        base = MACECalculator(model_paths=Path(m['path']), **kw)
    if m['head'] is not None and base.head != m['head']:
        raise ValueError(f'Requested head {m["head"]} unavailable; heads={base.available_heads}')
    if not {'energy', 'forces'}.issubset(base.implemented_properties):
        raise ValueError('This runner requires an energy-and-force model')
    result = base
    if m['dispersion']:
        from ase.calculators.mixing import SumCalculator
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        dtype = torch.float32 if m['dtype'] == 'float32' else torch.float64
        d3 = TorchDFTD3Calculator(device=rt['device'], dtype=dtype,
                                 xc=m['dispersion_xc'], damping=m['dispersion_damping'])
        result = SumCalculator([base, d3])
    return result, base


def calculate(c, out, report):
    import numpy as np
    from ase import units
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixCom
    from ase.io import write
    from ase.io.trajectory import Trajectory
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import thermalize_momenta
    from ase.optimize import FIRE
    r, rt = c['run'], c['runtime']
    identity = potential_identity(c)
    expected = json.loads((out/'provenance.json').read_text())['potential_fingerprint']
    if identity != expected:
        raise ValueError('Model configuration or local weights changed after launch')
    atoms = load_atoms(c, identity)
    report.update(atoms=len(atoms), formula=atoms.get_chemical_formula(),
                  pbc=atoms.pbc.tolist(), cell_A=atoms.cell.tolist(), potential_fingerprint=identity)
    write(out/'initial.traj', atoms, format='traj')
    print(f'Atoms: {len(atoms)}; PBC: {atoms.pbc}; mode: {r["mode"]}', flush=True)
    print('Importing PyTorch...', flush=True)
    import torch
    torch.set_num_threads(rt['threads'])
    report.update(torch_version=torch.__version__, cuda_build=torch.version.cuda)
    if rt['device'] == 'cuda':
        print('Checking CUDA...', flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no automatic CPU fallback')
        torch.cuda.set_per_process_memory_fraction(rt['memory_fraction'])
        torch.cuda.reset_peak_memory_stats()
        report['gpu'] = torch.cuda.get_device_name(0)

    def mem():
        if rt['device'] == 'cuda':
            report['peak_allocated_GiB'] = torch.cuda.max_memory_allocated()/2**30
            report['peak_reserved_GiB'] = torch.cuda.max_memory_reserved()/2**30

    try:
        print(f'Loading model: {c["model"]}', flush=True)
        atoms.calc, base = make_calculator(c)
        supported = set(int(z) for z in base.models[0].atomic_numbers.detach().cpu().tolist())
        missing = sorted(set(atoms.numbers) - supported)
        if missing:
            raise ValueError(f'Model does not support atomic numbers: {missing}')
        report['selected_head'] = base.head
        if r['mode'] == 'md' and r['fix_com'] and not any(isinstance(x, FixCom) for x in atoms.constraints):
            atoms.set_constraint(list(atoms.constraints) + [FixCom()])
        rng = np.random.default_rng(r['seed'])
        if r['mode'] == 'md' and not r['restart']:
            thermalize_momenta(atoms, r['temperature_K'], rng=rng)
        previous = int(atoms.info.get('mace_runner_total_steps', 0)) if r['restart'] else 0

        def values():
            energy = float(atoms.get_potential_energy())
            forces = atoms.get_forces(apply_constraint=False)
            if not (math.isfinite(energy) and np.isfinite(forces).all()
                    and np.isfinite(atoms.positions).all() and np.isfinite(atoms.get_momenta()).all()):
                raise FloatingPointError('Non-finite structure, momentum, energy, or forces')
            return energy, forces

        def snapshot(step):
            energy, forces = values()
            # Metadata goes on a detached snapshot, never on the calculator's live Atoms.
            frame = atoms.copy()
            frame.info.update(mace_runner_potential=identity, mace_runner_steps_this_run=step,
                              mace_runner_total_steps=previous+step)
            frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
            return frame

        def checkpoint(frame):
            write(out/'checkpoint.tmp.traj', frame, format='traj')
            os.replace(out/'checkpoint.tmp.traj', out/'checkpoint.traj')

        started = time.perf_counter()
        values()
        report['first_evaluation_seconds'] = time.perf_counter()-started
        print(f'First energy/forces completed in {report["first_evaluation_seconds"]:.3f} s', flush=True)
        started = time.perf_counter()
        final_step = 0
        if r['mode'] == 'single_point':
            frame = snapshot(0)
            write(out/'trajectory.traj', frame, format='traj')
            checkpoint(frame)
        else:
            if r['mode'] == 'md':
                driver = Langevin(atoms, r['timestep_fs']*units.fs,
                                  temperature_K=r['temperature_K'],
                                  friction=r['friction_per_fs']/units.fs,
                                  fixcm=False, rng=rng)
            else:
                driver = FIRE(atoms, logfile=str(out/'optimization.log'))
            with Trajectory(str(out/'trajectory.traj'), 'w') as traj:
                def save():
                    frame = snapshot(driver.get_number_of_steps())
                    traj.write(frame)
                    checkpoint(frame)
                def log():
                    energy, _ = values()
                    mem()
                    print(f'Step {driver.get_number_of_steps()} | Epot {energy:.8f} eV | '
                          f'T {atoms.get_temperature():.2f} K | '
                          f'elapsed {time.perf_counter()-started:.2f} s', flush=True)
                driver.attach(log, interval=r['log_interval'])
                driver.attach(save, interval=r['trajectory_interval'])
                if r['mode'] == 'md':
                    driver.run(r['steps'])
                else:
                    report['relaxation_converged'] = bool(driver.run(fmax=r['fmax_eV_A'], steps=r['relax_max_steps']))
                final_step = driver.get_number_of_steps()
                if final_step % r['trajectory_interval']:
                    save()
            checkpoint(snapshot(final_step))
        elapsed = time.perf_counter()-started
        final = snapshot(final_step)
        write(out/'final.extxyz', final, format='extxyz')
        if atoms.cell.rank == 3:
            write(out/'final.vasp', final, format='vasp', direct=True, sort=True, ignore_constraints=True)
        report.update(status='complete', completed_steps=final_step,
                      elapsed_compute_seconds=elapsed,
                      seconds_per_step=elapsed/final_step if final_step else None,
                      final_energy_eV=float(final.get_potential_energy()),
                      final_temperature_K=float(atoms.get_temperature()),
                      finite_positions_energy_forces=True)
        if r['mode'] == 'relax' and not report['relaxation_converged']:
            report['status'] = 'not_converged'
        if r['restart']:
            report['restart_note'] = 'Positions and momenta preserved; thermostat RNG reinitialized, not bitwise restart.'
        print(f'Finished: {report["status"]}', flush=True)
    finally:
        mem()


def worker(out):
    out = Path(out)
    c = json.loads((out/'config.resolved.json').read_text(encoding='utf-8'))
    report = {'status': 'running', 'started_at': datetime.now().astimezone().isoformat(),
              'configuration': c, 'run_directory': str(out)}
    dump(out/'status.json', {'status': 'running', 'pid': os.getpid()})
    code = 1
    try:
        calculate(c, out, report)
        code = 0 if report['status'] == 'complete' else 2
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    finally:
        report['finished_at'] = datetime.now().astimezone().isoformat()
        dump(out/'summary.json', report)
        dump(out/'status.json', {'status': report['status'], 'pid': os.getpid(), 'exit_code': code})
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--check', action='store_true', help='Read structure/config without loading PyTorch or starting a job')
    p.add_argument('--background', action='store_true')
    p.add_argument('--device', choices=('cuda', 'cpu'))
    p.add_argument('--steps', type=int)
    p.add_argument('--restart', type=Path)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker)
    if not args.config:
        p.error('--config is required')
    c, config_path = load_config(args.config, args)
    identity = potential_identity(c)
    atoms = load_atoms(c, identity)
    print(f'Preflight: {len(atoms)} atoms; {atoms.get_chemical_formula()}; PBC {atoms.pbc}', flush=True)
    if args.check:
        print('CHECK PASSED: configuration and structure only; model/energy not evaluated.')
        return 0
    import fcntl
    rt = c['runtime']
    root = Path(rt['output_root'])
    if rt['device'] == 'cuda':
        lock_path = Path(rt['gpu_lock_file'] or Path.home()/'.cache/mace-wsl-md/cuda-0.lock')
    else:
        lock_path = root/'.cpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Another job holds {lock_path}. No job started; no output overwritten.', file=sys.stderr)
            return 3
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_')+c['name']+'_', dir=root))
        source_dir = out/'source'
        source_dir.mkdir()
        shutil.copy2(config_path, source_dir/'config.original.json')
        input_path = Path(c['run']['restart'] or c['structure']['file'])
        input_dir = source_dir/'input'
        input_dir.mkdir()
        shutil.copy2(input_path, input_dir/input_path.name)
        if c['run']['restart']:
            c['run']['restart'] = str(input_dir/input_path.name)
        else:
            c['structure']['file'] = str(input_dir/input_path.name)
        runner = out/'run_mace.snapshot.py'
        shutil.copy2(Path(__file__), runner)
        dump(out/'config.resolved.json', c)
        dump(out/'provenance.json', {'source_config': str(config_path), 'input_sha256': sha256(input_path),
                                     'runner_sha256': sha256(runner), 'potential_fingerprint': identity})
        dump(out/'status.json', {'status': 'starting'})
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(rt['threads']), MKL_NUM_THREADS=str(rt['threads']),
                   OPENBLAS_NUM_THREADS=str(rt['threads']), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
        if rt['expandable_segments']:
            env.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        with open(out/'run.log', 'w', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', str(runner), '--worker', str(out)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, pass_fds=(lock.fileno(),), start_new_session=True)
        (out/'pid').write_text(str(child.pid)+'\n')
        temporary_link = root/('.latest-'+out.name)
        try:
            temporary_link.symlink_to(out, target_is_directory=True)
            os.replace(temporary_link, root/'latest')
        except OSError as exc:
            print(f'Job started, but latest pointer could not be updated: {exc}', file=sys.stderr)
            if temporary_link.is_symlink():
                temporary_link.unlink()
        print(f'PID: {child.pid}\nOutput: {out}\nFollow: tail -f {out}/run.log', flush=True)
        if args.background:
            return 0
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            print(f'Termination requested for PID {child.pid}; latest saved checkpoint is in {out}', file=sys.stderr)
            return 130
        print(f'Exit: {code}; summary: {out}/summary.json')
        return code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(2)
