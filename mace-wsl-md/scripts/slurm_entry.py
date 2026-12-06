#!/usr/bin/env python3
"""Foreground Slurm/local entry for the existing ASE/MACE simulation engine."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent


def load_runner():
    source = HERE / 'run_mace.py'
    if not source.is_file():
        source = HERE / 'run_mace.snapshot.py'
    spec = importlib.util.spec_from_file_location('mace_sim_core', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_runner()


def allocated_threads(configured, explicit=None, environ=None):
    env = os.environ if environ is None else environ
    if env.get('SLURM_JOB_ID'):
        for name in ('SLURM_JOB_NUM_NODES', 'SLURM_NTASKS'):
            if int(env.get(name, '1')) != 1:
                raise ValueError('This entry supports one node and one task only')
        value = int(env.get('SLURM_CPUS_PER_TASK', '2'))
        if explicit is not None and explicit != value:
            raise ValueError('--threads must match sbatch -c inside Slurm')
    else:
        value = explicit if explicit is not None else configured
    if type(value) is not int or value < 1:
        raise ValueError('CPU threads must be a positive integer')
    return value


def slurm_lock(config, environ=None):
    env = os.environ if environ is None else environ
    if config['runtime']['gpu_lock_file'] or not env.get('SLURM_JOB_ID'):
        return config['runtime']['gpu_lock_file']
    host = env.get('SLURMD_NODENAME') or socket.gethostname()
    tag = re.sub(r'[^A-Za-z0-9_-]', '_', host + '-job-' + env['SLURM_JOB_ID'])
    parent = Path(env.get('SLURM_TMPDIR') or tempfile.gettempdir()) / f'mace-sim-{os.getuid()}'
    return str(parent / (tag + '.lock'))


def run_worker(out):
    def interrupted(signum, frame):
        # Slurm may notify both parent and worker; the parent also forwards it.
        # Finish the failure summary after the first signal without interruption.
        for repeated in (signal.SIGTERM, signal.SIGINT):
            signal.signal(repeated, signal.SIG_IGN)
        raise InterruptedError('Received ' + signal.Signals(signum).name)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    original_calculate = runner.calculate

    def calculate(config, output, report):
        if config['runtime']['device'] == 'cuda':
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Expected exactly one visible CUDA GPU; keep the single-GPU allocation')
        return original_calculate(config, output, report)

    runner.calculate = calculate
    return runner.worker(out)


def wait_foreground(child):
    received = []

    def forward(signum, frame):
        received.append(signum)
        if child.poll() is None:
            child.send_signal(signum)

    previous = {signum: signal.signal(signum, forward)
                for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 128 + received[0] if received else code


def main(argv=None):
    parser = argparse.ArgumentParser(prog='submit_mace_sim.slurm', description=__doc__,
        epilog='Fixed submission command: sbatch -p GPU submit_mace_sim.slurm. Edit config.json for each material.')
    parser.add_argument('--config', type=Path, default=Path('config.json'))
    parser.add_argument('--init', action='store_true', help='Write a starter config.json only; never overwrite')
    parser.add_argument('--check', action='store_true', help='Validate configuration/structure without loading a model or starting a job')
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    parser.add_argument('--threads', type=int, help='Local thread override; Slurm uses sbatch -c')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--restart', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return run_worker(args.worker)
    config_path = args.config.expanduser().resolve()
    if args.init:
        template = HERE / 'config.example.json'
        if not template.is_file():
            template = HERE.parent / 'config.example.json'
        content = template.read_text(encoding='utf-8')
        with config_path.open('x', encoding='utf-8') as handle:
            handle.write(content)
        print(f'Created: {config_path}\nEdit the structure/model/run settings, then: sbatch -p GPU submit_mace_sim.slurm')
        return 0
    if not config_path.is_file():
        raise ValueError(f'Configuration not found: {config_path}. Create it first: bash submit_mace_sim.slurm --init')
    c, config_path = runner.load_config(config_path, args)
    rt = c['runtime']
    rt['threads'] = allocated_threads(rt['threads'], args.threads)
    if rt['device'] == 'cuda':
        rt['gpu_lock_file'] = slurm_lock(c)
    identity = runner.potential_identity(c)
    atoms = runner.load_atoms(c, identity)
    print(f'Preflight: {len(atoms)} atoms; {atoms.get_chemical_formula()}; PBC {atoms.pbc}', flush=True)
    print(f'Configuration: {config_path}\nPython: {sys.executable}\nMode: {c["run"]["mode"]}; device: {rt["device"]}; CPU threads: {rt["threads"]}', flush=True)
    if args.check:
        print('CHECK PASSED: configuration and structure only; no model load, CUDA calculation or job output.')
        return 0
    import fcntl
    root = Path(rt['output_root'])
    lock_path = Path(rt['gpu_lock_file'] or Path.home()/'.cache/mace-wsl-md/cuda-0.lock') if rt['device'] == 'cuda' else root/'.cpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Another job holds {lock_path}; no calculation started.', file=sys.stderr)
            return 3
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_')+c['name']+'_', dir=root))
        source = out/'source'
        source.mkdir()
        shutil.copy2(config_path, source/'config.original.json')
        input_path = Path(c['run']['restart'] or c['structure']['file'])
        input_dir = source/'input'
        input_dir.mkdir()
        shutil.copy2(input_path, input_dir/input_path.name)
        if c['run']['restart']:
            c['run']['restart'] = str(input_dir/input_path.name)
        else:
            c['structure']['file'] = str(input_dir/input_path.name)
        core_snapshot = out/'run_mace.snapshot.py'
        entry_snapshot = out/'slurm_entry.snapshot.py'
        shutil.copy2(Path(runner.__file__), core_snapshot)
        shutil.copy2(Path(__file__), entry_snapshot)
        example = HERE/'config.example.json'
        if example.is_file():
            shutil.copy2(example, out/'config.example.json')
        runner.dump(out/'config.resolved.json', c)
        versions = {}
        for name in ('ase', 'numpy', 'torch', 'mace-torch'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        runner.dump(out/'provenance.json', {
            'source_config': str(config_path), 'input_sha256': runner.sha256(input_path),
            'runner_sha256': runner.sha256(core_snapshot), 'entry_sha256': runner.sha256(entry_snapshot),
            'potential_fingerprint': identity, 'python': sys.executable, 'versions': versions,
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'slurm_step_id': os.environ.get('SLURM_STEP_ID'),
            'hostname': socket.gethostname(), 'cpu_threads': rt['threads'],
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        })
        runner.dump(out/'status.json', {'status': 'starting'})
        env = os.environ.copy()
        env.update({name: str(rt['threads']) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
        env.update(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONUNBUFFERED='1')
        if rt['expandable_segments']:
            env.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        with (out/'run.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', str(entry_snapshot), '--worker', str(out)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, pass_fds=(lock.fileno(),))
        (out/'pid').write_text(str(child.pid)+'\n')
        pointer = root/('.latest-'+out.name)
        try:
            pointer.symlink_to(out, target_is_directory=True)
            os.replace(pointer, root/'latest')
        except OSError as exc:
            print(f'Could not update latest pointer: {exc}', file=sys.stderr)
            if pointer.is_symlink():
                pointer.unlink()
        print(f'PID: {child.pid}\nOutput: {out}\nFollow: tail -f "{out}/run.log"', flush=True)
        code = wait_foreground(child)
        print(f'Exit: {code}; summary: {out}/summary.json', flush=True)
        return code if code >= 0 else 128-code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(2)
