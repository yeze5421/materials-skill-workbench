"""Read-only end-to-end checks for the Stage B entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase import Atoms
from ase.io import write
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'mlip_compare.py'


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), 'validate', *map(str, args)],
                          text=True, capture_output=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def synthetic_config(tmp_path, overlapping=False):
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    def structure(distance, sid, converged=False):
        a = Atoms('H2', positions=[[0, 0, 0], [distance, 0, 0]], cell=[10, 10, 10], pbc=True)
        a.info.update(REF_energy=-1., REF_stress=np.eye(3), source_dir=sid,
                      electronic_converged=converged)
        a.arrays['force'] = np.zeros((2, 3))
        return a
    write(inputs / 'train.xyz', [structure(1 + i * .2, str(i)) for i in range(5)], format='extxyz')
    write(inputs / 'test.xyz', [structure(1 if overlapping else 3, 'test', True)], format='extxyz')
    (inputs / 'model').write_text('synthetic model: never loaded')
    cfg = {'output_root': str(tmp_path / 'results'),
           'test_sets': [{'id': 't', 'label': 'SYNTHETIC t', 'path': str(inputs / 'test.xyz'), 'kind': 'external'}],
           'methods': [{'id': 'm', 'label': 'SYNTHETIC m', 'train_sets': [{'N': 5, 'path': str(inputs / 'train.xyz')}]}],
           'models': [{'id': 'm5', 'type': 'custom', 'method': 'm', 'N': 5, 'seed': None,
                       'file': str(inputs / 'model'), 'backend': 'custom'}],
           'conventions': {'energy_key': 'REF_energy', 'forces_key': 'force', 'stress_key': 'REF_stress',
                           'stress_unit': 'eV/angstrom^3', 'stress_sign': 'tensile_positive',
                           'energy_reference': 'absolute'},
           'analysis': {'synthetic': True, 'bootstrap': {'n_resamples': 5, 'seed': 1, 'unit': 'structure'}}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return path, inputs


def test_dry_run_creates_nothing(tmp_path):
    config, inputs = synthetic_config(tmp_path)
    before = {str(p.relative_to(inputs)): p.read_bytes() for p in inputs.iterdir()}
    result = run_cli('--config', config, '--dry-run')
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / 'results').exists()
    assert before == {str(p.relative_to(inputs)): p.read_bytes() for p in inputs.iterdir()}


def test_dry_run_explains_separate_test_sets_are_not_premerged(tmp_path):
    config, inputs = synthetic_config(tmp_path)
    cfg = yaml.safe_load(config.read_text())
    cfg['test_sets'].append({'id': 'second', 'label': 'SYNTHETIC second',
                             'path': str(inputs / 'test.xyz'), 'kind': 'external'})
    config.write_text(yaml.safe_dump(cfg))
    result = run_cli('--config', config, '--dry-run')
    assert result.returncode == 0, result.stderr
    assert 'multiple test sets are predicted separately' in result.stdout
    assert 'merge the structures first' in result.stdout
    assert not (tmp_path / 'results').exists()


def test_validation_reports_overlap_and_keeps_synthetic_separate(tmp_path):
    config, inputs = synthetic_config(tmp_path, overlapping=True)
    before = {str(p.relative_to(inputs)): p.read_bytes() for p in inputs.iterdir()}
    result = run_cli('--config', config)
    assert result.returncode == 1, result.stdout + result.stderr
    runs = list((tmp_path / 'results' / 'SYNTHETIC').iterdir())
    assert len(runs) == 1
    run = runs[0]
    report = json.loads((run / '04_data_tables' / 'SYNTHETIC_validation.json').read_text())
    manifest = json.loads((run / 'SYNTHETIC_manifest.json').read_text())
    assert report['leakage']['exact']
    assert manifest['validation_status'] == 'failed'
    assert all('sha256' in file for file in manifest['input_files'])
    assert before == {str(p.relative_to(inputs)): p.read_bytes() for p in inputs.iterdir()}


def test_output_inside_input_directory_is_rejected(tmp_path):
    config, inputs = synthetic_config(tmp_path)
    cfg = yaml.safe_load(config.read_text())
    # A declared input directory cannot also contain result output.
    cfg['test_sets'][0]['path'] = str(inputs)
    cfg['vasp_to_train'] = str(inputs / 'model')
    cfg['conventions']['vasp_energy_kind'] = 'free'
    config.write_text(yaml.safe_dump(cfg))
    result = run_cli('--config', config, '--out', inputs / 'results', '--dry-run')
    assert result.returncode == 2
    assert 'write into an input' in result.stderr
    assert not (inputs / 'results').exists()


def test_out_override_is_saved_and_synthetic_does_not_mix_with_real(tmp_path):
    config, _ = synthetic_config(tmp_path)
    out = tmp_path / 'alternate'
    result = run_cli('--config', config, '--out', out)
    assert result.returncode == 0, result.stdout + result.stderr
    run = next((out / 'SYNTHETIC').iterdir())
    snapshot = yaml.safe_load((run / 'SYNTHETIC_config_snapshot.yaml').read_text())
    manifest = json.loads((run / 'SYNTHETIC_manifest.json').read_text())
    assert snapshot['output_root'] == str(out)
    assert manifest['effective_output_root'] == str(out / 'SYNTHETIC')
    cfg = yaml.safe_load(config.read_text())
    cfg['analysis']['synthetic'] = False
    config.write_text(yaml.safe_dump(cfg))
    result = run_cli('--config', config, '--out', out / 'SYNTHETIC', '--dry-run')
    assert result.returncode == 2 and 'SYNTHETIC' in result.stderr


def test_nested_linked_input_directory_fingerprinted_and_protected(tmp_path):
    sys.path.insert(0, str(SCRIPT.parent))
    from mlip_compare_lib.provenance import fingerprints
    config, inputs = synthetic_config(tmp_path)
    actual = tmp_path / 'target'
    actual.mkdir()
    (actual / 'OUTCAR').write_text('synthetic')
    (inputs / 'link').symlink_to(actual, target_is_directory=True)
    records = fingerprints([inputs])
    assert any(r['path'] == str(actual / 'OUTCAR') and 'sha256' in r for r in records)
    cfg = yaml.safe_load(config.read_text())
    cfg['test_sets'][0]['path'] = str(inputs)
    cfg['vasp_to_train'] = str(inputs / 'model')
    cfg['conventions']['vasp_energy_kind'] = 'free'
    config.write_text(yaml.safe_dump(cfg))
    result = run_cli('--config', config, '--out', actual / 'results', '--dry-run')
    assert result.returncode == 2 and 'write into an input' in result.stderr
