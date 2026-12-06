#!/usr/bin/env python3
"""Prepare and train one MLIP using an explicitly selected external config."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

if sys.version_info < (3, 10):
    raise SystemExit('ERROR: Python 3.10+ required; select PYTHON_BIN.')

from prepare_benchmark import read_blocks, sha256
from training_config import analyze, finalize


BUNDLE = Path(__file__).resolve().parent
PROGRAMS = ('external_launcher.py', 'prepare_benchmark.py', 'run_experiment.py', 'training_config.py')


def first_existing(values):
    return next((str(Path(value).expanduser().resolve()) for value in values
                 if value and Path(value).expanduser().exists()), '')


def software_paths():
    python = str(Path(sys.executable).resolve())
    spec = importlib.util.find_spec('mace')
    return {
        'python': python,
        'mace': os.environ.get('MACE_BIN') or first_existing([
            Path(python).parent/'mace_run_train', shutil.which('mace_run_train')]),
        'mace_package': os.environ.get('MACE_PACKAGE') or (str(Path(spec.origin).parent) if spec and spec.origin else ''),
        'nep': os.environ.get('NEP_BIN') or first_existing([
            shutil.which('nep'), '/opt/software/GPUMD/src/nep']),
        'foundation_model': '',
    }


def cpu_count(local):
    raw = os.environ.get('MLIP_CPUS', '2') if local else os.environ.get('SLURM_CPUS_PER_TASK', '2')
    value = int(raw)
    if value < 1:
        raise ValueError('CPU count must be positive')
    if not local:
        if os.environ.get('MLIP_CPUS') and int(os.environ['MLIP_CPUS']) != value:
            raise ValueError('MLIP_CPUS differs from the Slurm allocation; use sbatch -c')
        if any(int(os.environ.get(key, '1')) != 1 for key in ('SLURM_NTASKS', 'SLURM_JOB_NUM_NODES')):
            raise ValueError('Only one node and one task are supported')
    return value


def run(command):
    print('  ' + shlex.join([str(value) for value in command]), flush=True)
    subprocess.run(command, check=True)


def check_runtime(paths, method, local):
    key = 'nep' if method == 'nep' else 'mace'
    value = paths[key]
    if not value or not Path(value).is_file() or not os.access(value, os.X_OK):
        raise ValueError(f'Missing executable {key}; set {key.upper()}_BIN or activate its environment')
    if method != 'nep' and not paths['mace_package']:
        raise ValueError('MACE is not installed in the selected Python environment')
    if not local and shutil.which('srun') is None:
        raise ValueError('srun is missing inside the Slurm job')


def print_analysis(report, item, root, cpus):
    print('\nCONFIGURATION ANALYSIS', flush=True)
    print(f'Method: {report["method"]}; config: {report["source_config"]}', flush=True)
    print(f'N={item["size"]}; train={item["train_count"]}; valid={item["valid_count"]}; CPU threads={cpus}', flush=True)
    print(f'Output: {root}', flush=True)
    print('Explicit training parameters:', flush=True)
    print(json.dumps(report['requested'], ensure_ascii=False, indent=2), flush=True)
    print('Derived input/output fields:', flush=True)
    print(json.dumps(report.get('derived', {}), ensure_ascii=False, indent=2), flush=True)
    defaults = report.get('backend_defaults', {})
    if report['method'] == 'nep':
        print('Backend defaults: optional NEP values were not queried; the binary was not invoked.', flush=True)
    elif not report.get('runtime_check'):
        print('Backend defaults: not resolved in this structural check; add --check-runtime to inspect the installed MACE CLI.', flush=True)
    elif isinstance(defaults, dict):
        print(f'Backend defaults: {len(defaults)} remaining fields; recorded in analysis.json when resolved.', flush=True)
    else:
        print('Backend defaults: ' + str(defaults), flush=True)
    for note in report.get('notes', []):
        print('NOTE: ' + note, flush=True)


def main():
    parser = argparse.ArgumentParser(prog='submit_mlip.slurm', description=__doc__,
        epilog='External config is mandatory: mace/mace_mp0 -> ./mace.yaml; nep -> ./nep.in. No embedded training defaults.')
    parser.add_argument('method', choices=('mace', 'nep', 'mace_mp0'))
    parser.add_argument('size', nargs='?', default='all')
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--input', type=Path, default=Path('train.xyz'))
    parser.add_argument('--valid-fraction', default='0.2')
    parser.add_argument('--mace-template', type=Path, default=Path('mace.yaml'))
    parser.add_argument('--nep-template', type=Path, default=Path('nep.in'))
    parser.add_argument('--check', '--dry-run', dest='check', action='store_true', help='Check external config and data only; no persistent output or training')
    parser.add_argument('--check-runtime', action='store_true', help='Also validate against installed MACE CLI parser, without loading a model or GPU')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.check and args.prepare_only:
        parser.error('--check and --prepare-only are mutually exclusive')
    try:
        source = args.input.expanduser().resolve()
        config = (args.nep_template if args.method == 'nep' else args.mace_template).expanduser().resolve()
        if not config.is_file():
            raise ValueError(f'Missing external configuration: {config}. Provide this file; no embedded template will be used.')
        original_config = config.read_bytes()
        if args.size.lower() == 'all':
            count = len(read_blocks(source))
        else:
            raw = args.size.removeprefix('N').removeprefix('n')
            if not raw.isascii() or not raw.isdecimal():
                raise ValueError('N must be an integer >=2 or all')
            count = int(raw)
        if count < 2:
            raise ValueError('At least two structures are required')
        local = not bool(os.environ.get('SLURM_JOB_ID'))
        cpus = cpu_count(local)
        paths = software_paths()
        root = (args.output or Path(f'benchmark_runs_{args.method.upper()}_N{count:03d}')).expanduser().resolve()
        if root.exists() and not args.check:
            raise ValueError('Output already exists; choose a fresh directory: ' + str(root))
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[name] = str(cpus)
        os.environ['MLIP_CPUS'] = str(cpus)
        os.environ['PYTHONUNBUFFERED'] = '1'
        if local:
            os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        if args.method != 'nep':
            os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
        actual_training = not args.check and not args.prepare_only
        if actual_training:
            check_runtime(paths, args.method, local)

        def prepare(destination):
            command = [paths['python'], str(BUNDLE/'prepare_benchmark.py'), '--input', str(source),
                       '--out', str(destination), '--sizes', str(count), '--methods', args.method,
                       '--valid-fraction', args.valid_fraction,
                       '--nep-template' if args.method == 'nep' else '--mace-template', str(config)]
            for key, value in paths.items():
                command.extend(['--'+key.replace('_', '-'), value])
            run(command)
            manifest_path = destination/'benchmark_manifest.json'
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if len(manifest['experiments']) != 1:
                raise ValueError('Expected exactly one experiment')
            item = manifest['experiments'][0]
            report = analyze(args.method, config, item['train_count'], item['valid_count'],
                             manifest['elements'], runtime_check=actual_training or args.check_runtime)
            if config.read_bytes() != original_config:
                raise ValueError('External configuration changed during preparation; retry with a stable file')
            run_dir = destination/item['directory']
            report = finalize(report, run_dir, item['id'])
            report['final_config'] = str(root/item['directory']/('nep.in' if args.method == 'nep' else 'mace.yaml'))
            report['experiment'] = item
            report['data'] = {'source': str(source), 'requested_valid_fraction': args.valid_fraction,
                              'actual_valid_fraction': item['valid_count']/count,
                              'elements': manifest['elements']}
            report['resources'] = {'cpu_threads': cpus, 'gpu_count': 1,
                                   'mode': 'local' if local else 'slurm', 'job_id': os.environ.get('SLURM_JOB_ID'),
                                   'partition': os.environ.get('SLURM_JOB_PARTITION'),
                                   'note': 'Slurm partition/time/memory are controlled by sbatch options; an offline check does not allocate these resources.'}
            report['configuration_sha256'] = sha256(config)
            if not args.check:
                originals = destination/'source'
                originals.mkdir()
                snapshot = originals/('nep.in' if args.method == 'nep' else 'mace.yaml')
                snapshot.write_bytes(original_config)
                report['source_snapshot'] = snapshot.relative_to(destination).as_posix()
                # Persist programs so worker paths survive bootstrap cleanup.
                programs = destination/'_runner'
                programs.mkdir()
                for name in PROGRAMS:
                    shutil.copyfile(BUNDLE/name, programs/name)
                report['effective_config'] = (run_dir/('nep.in' if args.method == 'nep' else 'mace.yaml')).relative_to(destination).as_posix()
                (destination/'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
                manifest['configuration_analysis'] = 'analysis.json'
                manifest['external_config'] = str(config)
                manifest['seed_mace'] = report['effective'].get('seed') if args.method != 'nep' else None
                for path in (run_dir/('nep.in' if args.method == 'nep' else 'mace.yaml'), snapshot):
                    manifest['input_checksums'][path.relative_to(destination).as_posix()] = sha256(path)
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            return item, report

        print(f'Working directory: {Path.cwd()}\nPython: {paths["python"]}', flush=True)
        with tempfile.TemporaryDirectory(prefix='mlip_external_check_') as temporary:
            staging = Path(temporary)/'prepared'
            item, report = prepare(staging)
            if args.check:
                print_analysis(report, item, root, cpus)
                print('CHECK PASSED: external configuration and data; no training or GPU execution.', flush=True)
                return 0
            # Reserve a fresh result directory only after every check succeeds.
            # exist_ok=False also prevents two jobs from sharing an output tree.
            root.mkdir(parents=True, exist_ok=False)
            shutil.copytree(staging, root, dirs_exist_ok=True)
        print_analysis(report, item, root, cpus)
        print('Full analysis: ' + str(root/'analysis.json'), flush=True)
        if args.prepare_only:
            print('PREPARE ONLY: no model loading or training. Use a fresh output directory for a full run.', flush=True)
            return 0
        prefix = [] if local else ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
                                   f'--cpus-per-task={cpus}', '--gres=gpu:1']
        command = prefix+[paths['python'], '-u', str(root/'_runner/run_experiment.py'),
                          '--root', str(root), '--experiment', item['id']]
        if local:
            command.append('--local')
        run(command)
        print('DONE: ' + str(root/item['directory']), flush=True)
        return 0
    except (ValueError, OSError, ImportError, RuntimeError, subprocess.CalledProcessError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
