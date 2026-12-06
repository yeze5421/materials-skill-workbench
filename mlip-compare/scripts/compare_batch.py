"""Sequential, isolated comparison groups declared in one readable YAML file."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from uuid import uuid4

from mlip_compare_lib.config import ConfigError
from mlip_compare_lib.provenance import (check_output_separation, common_analysis_root,
                                         figure_roots, input_paths, sha256)

CORE = Path(__file__).resolve().with_name('mlip_compare.py')
TOP_KEYS = {'schema_version', 'output_root', 'continue_on_error', 'groups',
            'conventions', 'analysis', 'vasp_to_train', 'source_manifest'}
GROUP_KEYS = {'id', 'label', 'test_sets', 'methods', 'models', 'conventions',
              'analysis', 'vasp_to_train', 'source_manifest', 'model', 'test_set', 'overrides', 'reference_units',
              'inputs', 'parameters', 'skill'}


def read_yaml(path, content=None):
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        loader.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, (str, int)):
                raise ConfigError('YAML mapping keys must be text or integers')
            if key in result:
                raise ConfigError('Repeated YAML key: ' + str(key))
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        text = Path(path).read_text(encoding='utf-8-sig') if content is None else content.decode('utf-8-sig')
        data = yaml.load(text, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ConfigError('Invalid YAML: ' + str(exc)) from exc
    if not isinstance(data, dict):
        raise ConfigError('compare.yaml must contain a YAML mapping')
    return data


def merge_defaults(base, supplied):
    result = copy.deepcopy(base)
    for key, value in supplied.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merge_defaults(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def plan_batch(path, raw, validate_mapping, plots=False):
    unknown = set(raw)-TOP_KEYS
    if unknown:
        raise ConfigError('Unknown batch settings: ' + ', '.join(sorted(map(str, unknown))))
    if 'schema_version' in raw and (type(raw['schema_version']) is not int or raw['schema_version'] != 1):
        raise ConfigError('Only batch schema_version: 1 is supported')
    output = raw.get('output_root')
    if not isinstance(output, str) or not output.strip():
        raise ConfigError('Batch output_root must be explicitly configured')
    base = (path.parent/Path(output).expanduser()).resolve()
    if base == Path(base.anchor) or (base.exists() and not base.is_dir()):
        raise ConfigError('Batch output_root must be a safe directory, not a disk root or file')
    continuation = raw.get('continue_on_error', True)
    if type(continuation) is not bool:
        raise ConfigError('continue_on_error must be a YAML boolean')
    groups = raw.get('groups')
    if not isinstance(groups, list) or not groups:
        raise ConfigError('groups must be a nonempty list')
    common = {key: copy.deepcopy(raw[key]) for key in
              ('conventions', 'analysis', 'vasp_to_train', 'source_manifest') if key in raw}
    seen, planned = set(), []
    for item in groups:
        if not isinstance(item, dict):
            raise ConfigError('Each group must be a mapping')
        extra = set(item)-GROUP_KEYS
        if extra:
            raise ConfigError('Unsupported group keys (output_root is managed by batch): ' + ', '.join(sorted(map(str, extra))))
        identifier = item.get('id')
        if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', identifier):
            raise ConfigError('group id must use 1..64 ASCII letters, digits, underscores or hyphens')
        if identifier.casefold() in seen:
            raise ConfigError('Duplicate or case-conflicting group id: ' + identifier)
        seen.add(identifier.casefold())
        supplied = {key: value for key, value in item.items() if key not in ('id', 'label')}
        config = merge_defaults(common, supplied)
        # No model/test/source list is inherited or inferred between groups.
        for key in ('test_sets', 'methods', 'models'):
            if key not in item and not (key == 'test_sets' and ('test_set' in item or 'inputs' in item)) and not (key in ('methods', 'models') and ('model' in item or 'inputs' in item)):
                raise ConfigError(f'{identifier}: explicitly provide {key}')
        config['output_root'] = str(base/'_preview'/'groups'/identifier)
        config = validate_mapping(config, path.parent)
        planned.append({'id': identifier, 'label': str(item.get('label', identifier)), 'config': config})
    flags = {bool(item['config'].get('analysis', {}).get('synthetic', False)) for item in planned}
    if len(flags) != 1:
        raise ConfigError('Do not mix real and SYNTHETIC groups in one batch')
    synthetic = flags.pop()
    if not synthetic and any(part.upper() == 'SYNTHETIC' for part in base.parts):
        raise ConfigError('Real batch output cannot be inside a SYNTHETIC directory')
    all_inputs = [path]
    for item in planned:
        all_inputs.extend(input_paths(item['config'], path))
    # Protect every group's inputs from every possible batch write location.
    check_output_separation(base, all_inputs)
    for item in planned:
        check_output_separation(Path(item['config']['output_root']), all_inputs)
        if plots:
            _check_plot_locations(item['config'], all_inputs)
    return {'output_root': base, 'continue_on_error': continuation, 'groups': planned,
            'synthetic': synthetic, 'all_inputs': all_inputs}


def _check_plot_locations(config, protected):
    methods = {str(model['method']) for model in config['models'] if model.get('method')}
    if not methods:
        return
    roots = figure_roots(config, methods)
    parents = set(roots.values())
    for typ in {model['type'] for model in config['models']}:
        involved = {str(model['method']) for model in config['models'] if model.get('method') and model['type'] == typ}
        if involved:
            parents.add(common_analysis_root(roots[mid] for mid in involved))
    for parent in parents:
        check_output_separation(parent/'analysis', protected)


def run_core(config_path, log_path, plots=False):
    """Run one ordinary core process and propagate cancellation to its group."""
    command = [sys.executable, '-u', str(CORE), 'all', '--config', str(config_path), '--execute']
    if not plots:
        command.append('--no-plots')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    child, received = None, []

    def forward(signum, frame):
        received.append(signum)
        if child is not None and child.poll() is None:
            try:
                if os.name == 'posix':
                    os.killpg(child.pid, signum)
                else:
                    child.send_signal(signum)
            except ProcessLookupError:
                pass

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with log_path.open('w', encoding='utf-8') as log:
            options = {'start_new_session': True} if os.name == 'posix' else {}
            child = subprocess.Popen(command, cwd=config_path.parent, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env=environment, **options)
            if received:
                forward(received[0], None)
            code = child.wait()
    except OSError:
        if not received:
            raise
        code = 128+received[0]
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    interrupted = received[0] if received else (-code if code < 0 and -code in (signal.SIGTERM, signal.SIGINT)
                                               else code-128 if code in (130, 143) else None)
    return code, interrupted


def inspect_result(config, code):
    synthetic = config.get('analysis', {}).get('synthetic', False)
    prefix = 'SYNTHETIC_' if synthetic else ''
    root = Path(config['output_root'])/('SYNTHETIC' if synthetic else '')
    manifests = sorted(root.glob('*/'+prefix+'manifest.json'))
    record = {'status': 'failed', 'run_directory': None, 'report': None, 'manifest': None,
              'prediction_report': None, 'reason': ''}
    if len(manifests) != 1:
        record['reason'] = f'Expected one native run manifest, found {len(manifests)}; inspect group log'
        return record
    manifest_file = manifests[0]
    out = manifest_file.parent
    report = out/(prefix+'README_report.md')
    prediction_file = out/(prefix+'prediction_report.json')
    record.update(run_directory=str(out), manifest=str(manifest_file),
                  report=str(report) if report.is_file() else None,
                  prediction_report=str(prediction_file) if prediction_file.is_file() else None)
    try:
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        prediction = json.loads(prediction_file.read_text(encoding='utf-8')) if prediction_file.is_file() else {}
    except (OSError, ValueError) as exc:
        record['reason'] = 'Unreadable result metadata: ' + str(exc)
        return record
    valid = manifest.get('validation_status') in ('passed', 'passed_with_warnings')
    if code == 0 and valid and manifest.get('stage_status') == 'success' and report.is_file() and prediction.get('status') == 'complete':
        record['status'] = 'success'
    elif code == 1 and valid and report.is_file() and any(item.get('successful', 0) > 0 for item in prediction.get('outputs', [])):
        record['status'] = 'partial'
        record['reason'] = 'Some models or structures failed; consult the separate group report'
    else:
        record['reason'] = 'Native workflow did not complete validation, predictions and report successfully'
    return record


def _save_summary(root, prefix, summary):
    temporary = root/(prefix+'batch_summary.json.tmp')
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(root/(prefix+'batch_summary.json'))
    fields = ('group_id', 'status', 'return_code', 'report', 'run_directory', 'log', 'group_config', 'reason')
    temporary_csv = root/(prefix+'batch_summary.csv.tmp')
    with temporary_csv.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summary['groups']:
            writer.writerow({key: item.get(key) for key in fields})
    temporary_csv.replace(root/(prefix+'batch_summary.csv'))
    title = ('SYNTHETIC ' if prefix else '')+'Batch results'
    lines = ['# '+title, '', 'Status: '+summary['status'], '',
             'Groups use separate test sets and reports. No cross-test pooled metrics or ranking are produced.', '',
             '| Group | Status | Return code | Report | Log |', '| --- | --- | --- | --- | --- |']
    for item in summary['groups']:
        report = ('[report]('+Path(item['report']).relative_to(root).as_posix()+')') if item.get('report') else 'unavailable'
        log = '[log]('+Path(item['log']).relative_to(root).as_posix()+')'
        lines.append(f'| {item["group_id"]} | {item["status"]} | {item.get("return_code")} | {report} | {log} |')
    (root/(prefix+'README_batch.md')).write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run_batch(path, raw, args, validate_mapping):
    """Preview or sequentially run groups, always retaining separate native runs."""
    original = path.read_bytes()
    # Parse the very bytes that will be snapshotted. The entry may have read an
    # older version only to distinguish a single job from a batch.
    raw = read_yaml(path, original)
    plan = plan_batch(path, raw, validate_mapping, plots=args.plots)
    print(f'Batch: {path}; groups: {len(plan["groups"])}; execution: sequential', flush=True)
    for item in plan['groups']:
        config = item['config']
        test = config['test_sets'][0]
        print(f'Group {item["id"]}: {len(config["models"])} model(s) -> {test["id"]}: {test["path"]}', flush=True)
        for model in config['models']:
            print(f'  {model["id"]} ({model["type"]}/{model["backend"]}): {model["file"]}', flush=True)
    if not args.execute:
        from run_compare_job import check_backends
        for item in plan['groups']:
            check_backends(item['config'])
        print('PREVIEW: backends and models loaded; data validation, selfcheck and predictions have not run.', flush=True)
        return 0
    if path.read_bytes() != original:
        raise ConfigError('Batch configuration changed during preflight; retry with a stable file')
    base = plan['output_root']/('SYNTHETIC' if plan['synthetic'] else '')
    check_output_separation(base, plan['all_inputs'])
    base.mkdir(parents=True, exist_ok=True)
    prefix = 'SYNTHETIC_' if plan['synthetic'] else ''
    root = Path(tempfile.mkdtemp(prefix=prefix+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_batch_', dir=base))
    configs, logs = root/'group_configs', root/'logs'
    configs.mkdir()
    logs.mkdir()
    snapshot = root/(prefix+'compare.original.yaml')
    snapshot.write_bytes(original)
    source_hash = hashlib.sha256(original).hexdigest()
    summary = {'status': 'running', 'source_config': str(path), 'source_sha256': source_hash,
               'source_snapshot': str(snapshot), 'batch_directory': str(root),
               'continue_on_error': plan['continue_on_error'], 'sequential': True,
               'started_utc': datetime.now(timezone.utc).isoformat(), 'groups': []}
    import yaml
    for item in plan['groups']:
        config = copy.deepcopy(item['config'])
        config['output_root'] = str(root/'groups'/item['id'])
        config['batch_origin'] = {'group_id': item['id'], 'source_sha256': source_hash,
                                  'source_snapshot': str(snapshot)}
        check_output_separation(Path(config['output_root']), plan['all_inputs'])
        if args.plots:
            _check_plot_locations(config, plan['all_inputs'])
        config_file = configs/(prefix+item['id']+'.yaml')
        config_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
        item['run_config'] = config
        row = {'group_id': item['id'], 'label': item['label'], 'status': 'not_run', 'return_code': None,
               'group_config': str(config_file), 'group_config_sha256': sha256(config_file),
               'log': str(logs/(prefix+item['id']+'.log')), 'report': None, 'run_directory': None,
               'reason': 'Waiting for this group'}
        summary['groups'].append(row)
    _save_summary(root, prefix, summary)
    interrupted = None
    stop = False
    for item, row in zip(plan['groups'], summary['groups']):
        if stop:
            row['reason'] = 'Earlier group failed or the batch was interrupted; this group was not run'
            continue
        row['status'] = 'running'
        row['reason'] = ''
        row['started_utc'] = datetime.now(timezone.utc).isoformat()
        _save_summary(root, prefix, summary)
        print(f'START {item["id"]}; log: {row["log"]}', flush=True)
        try:
            code, received = run_core(Path(row['group_config']), Path(row['log']), plots=args.plots)
            row['return_code'] = code
            row.update(inspect_result(item['run_config'], code))
            if received:
                interrupted = received
                row['status'] = 'interrupted'
                row['reason'] = 'Batch interrupted by '+signal.Signals(received).name
                stop = True
        except OSError as exc:
            row.update(status='failed', return_code=2, reason=str(exc))
        row['finished_utc'] = datetime.now(timezone.utc).isoformat()
        if row['status'] != 'success' and not plan['continue_on_error']:
            stop = True
        print(f'END {item["id"]}: {row["status"]}; return code: {row["return_code"]}', flush=True)
        _save_summary(root, prefix, summary)
    statuses = [item['status'] for item in summary['groups']]
    summary['status'] = ('interrupted' if interrupted else 'success' if all(x == 'success' for x in statuses)
                         else 'partial' if any(x in ('success', 'partial') for x in statuses) else 'failed')
    summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
    _save_summary(root, prefix, summary)
    print(f'Batch status: {summary["status"]}\nSummary: {root/(prefix+"batch_summary.json")}\nReports: {root/(prefix+"README_batch.md")}', flush=True)
    return 128+interrupted if interrupted else (0 if summary['status'] == 'success' else 1)
