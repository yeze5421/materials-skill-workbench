#!/usr/bin/env python3
"""One-config entry: validate -> selfcheck -> predict -> errors -> report."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import mlip_compare as core_cli
from mlip_compare_lib.config import ConfigError, load_config, resolve_paths, validate_config


def validate_job(config_path):
    import yaml
    config = load_config(config_path, check_paths=True)
    # The core supports a historical global default. A portable job must declare
    # its own output instead of writing into the tool's shared pic directory.
    raw = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if 'output_root' not in raw and 'output' not in raw and not any(k in raw for k in ('model', 'test_set', 'overrides')):
        raise ConfigError('compare.yaml must explicitly set output_root, e.g. ./compare_results')
    return validate_selected(config)


def validate_mapping(raw, config_dir):
    """Validate an in-memory batch group before any derived files are written."""
    from mlip_compare_lib.simple_config import expand
    raw = expand(raw, config_dir)
    errors = validate_config(raw, config_dir=config_dir, check_paths=True)
    if errors:
        raise ConfigError('Invalid group configuration:\n- ' + '\n- '.join(errors))
    if 'output_root' not in raw:
        raise ConfigError('Group output_root must be assigned by the batch entry')
    return validate_selected(resolve_paths(raw, config_dir))


def validate_selected(config):
    if len(config['test_sets']) != 1:
        raise ConfigError('This job entry requires exactly one physically unified test_sets entry shared by all selected models')
    if os.environ.get('SLURM_JOB_ID'):
        if any(int(os.environ.get(key, '1')) != 1 for key in ('SLURM_NTASKS', 'SLURM_JOB_NUM_NODES')):
            raise ConfigError('This entry supports one node and one task only')
        allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
        if allocated < 1 or config['analysis'].get('threads', 1) > allocated:
            raise ConfigError('analysis.threads exceeds the Slurm CPU allocation; reduce it or request more CPUs with sbatch -c')
    for model in config['models']:
        typ, backend = model['type'].lower(), model['backend']
        if config.get('analysis', {}).get('synthetic') and backend == 'synthetic_harmonic':
            continue
        if typ in ('mace', 'mace_mp0_ft', 'mace_mp0_zeroshot'):
            if backend != 'mace_torch':
                raise ConfigError(f'{model["id"]}: MACE requires backend: mace_torch')
            if model.get('trusted') is not True:
                raise ConfigError(f'{model["id"]}: declare trusted: true only for a checkpoint of known origin')
        elif typ == 'nep':
            if backend not in ('calorine', 'pynep', 'nep_exe'):
                raise ConfigError(f'{model["id"]}: choose a supported NEP backend: calorine, pynep, nep_exe')
            if backend in ('calorine', 'pynep') and model.get('device', 'cpu') != 'cpu':
                raise ConfigError(f'{model["id"]}: this {backend} adapter runs on CPU; do not label it as CUDA')
        else:
            raise ConfigError(f'{model["id"]}: unsupported real model type {typ!r}; no backend will be guessed')
    return config


def check_backends(config):
    """Load each configured backend without predicting or writing result files."""
    import tempfile
    from mlip_compare_lib.prediction import _construct_adapter
    for model in config['models']:
        try:
            with tempfile.TemporaryDirectory(prefix='mlip-compare-check-') as workdir:
                _construct_adapter(model, workdir, config)
        except Exception as exc:
            raise ConfigError(
                f"{model['id']}: backend/model loading failed: {exc}. "
                "Check the model type, backend, trusted model file, Python environment and device."
            ) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_compare.sh', description=__doc__,
        epilog='Default: preview only. --execute runs prediction, error evaluation and report; --plots also enables figures.')
    parser.add_argument('--config', type=Path, default=Path('compare.yaml'), help='Job file in the current directory; paths inside it follow that file')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--execute', action='store_true', help='Run the complete checked numerical workflow')
    actions.add_argument('--check', '--dry-run', dest='check', action='store_true', help='Preview paths/configuration only, without prediction or writes')
    actions.add_argument('--init', action='store_true', help='Create a starter compare.yaml, never overwrite an existing file')
    actions.add_argument('--init-batch', action='store_true', help='Create a starter compare.yaml containing multiple independent groups')
    parser.add_argument('--plots', action='store_true', help='Also generate validated comparison figures')
    args = parser.parse_args(argv)
    path = args.config.expanduser().resolve()
    try:
        if args.init or args.init_batch:
            template = PROJECT/('batch.example.yaml' if args.init_batch else 'compare.simple.yaml')
            with path.open('x', encoding='utf-8') as handle:
                handle.write(template.read_text(encoding='utf-8'))
            print(f'Created: {path}\nSet the model, test and training-data paths; then run the same entry with --check or --execute.')
            return 0
        if not path.is_file():
            raise ConfigError(f'Job configuration not found: {path}. Create it with run_compare.sh --init')
        from compare_batch import read_yaml, run_batch
        raw = read_yaml(path)
        if 'groups' in raw:
            return run_batch(path, raw, args, validate_mapping)
        config = validate_job(path)
        if not args.execute:
            check_backends(config)
        test = config['test_sets'][0]
        print(f'Job: {path}\nTest set: {test["id"]} -> {test["path"]}', flush=True)
        for model in config['models']:
            print(f'Model: {model["id"]} ({model["type"]}, {model["backend"]}) -> {model["file"]}', flush=True)
            print(f'  Training source: {model.get("method")}; N: {model.get("N")}; seed: {model.get("seed")}', flush=True)
        print(f'Output root: {config["output_root"]}; threads: {config["analysis"].get("threads", 1)}', flush=True)
        print('Workflow: validate -> selfcheck -> predict -> evaluate -> ' + ('plot -> ' if args.plots else '') + 'report', flush=True)
        if not args.execute:
            print('PREVIEW: backend and model loaded; data validation, finite-difference selfcheck and predictions have not run.', flush=True)
        command = ['all', '--config', str(path)]
        if not args.plots:
            command.append('--no-plots')
        command.append('--execute' if args.execute else '--dry-run')
        return core_cli.main(command)
    except (ConfigError, OSError, ImportError, ValueError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
