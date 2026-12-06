#!/usr/bin/env python3
"""Compare existing MLIP models using validated, isolated prediction runs.

The pipeline never trains models or downloads data. Full runs require explicit
--execute; run --dry-run first to preview configuration and resource use.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for command in ('init', 'discover', 'validate', 'selfcheck', 'predict',
                    'evaluate', 'plot', 'tables', 'report', 'all'):
        sub = subs.add_parser(command)
        sub.add_argument('--config', type=Path, required=command not in ('init', 'discover'), help='YAML configuration')
        sub.add_argument('--out', type=Path, help='Result root; every run gets a new timestamped directory')
        sub.add_argument('--dry-run', action='store_true', help='Preview only; no writes or model predictions')
        sub.add_argument('--input-run', type=Path, help='Earlier run containing inputs for this stage')
        sub.add_argument('--validation-run', type=Path, help='Earlier completed validation run')
        sub.add_argument('--selfcheck-run', type=Path, help='Earlier completed selfcheck run')
        sub.add_argument('--cache-run', type=Path, action='append', default=[], help='Earlier cache run; may repeat')
        sub.add_argument('--allow-known-overlap', action='append', default=[], metavar='TEST_ID:METHOD_ID', help='Explicitly retain only this previously observed test/method overlap; requires --approve-overlap-from')
        sub.add_argument('--approve-overlap-from', type=Path, help='Prior completed validation run containing the exact overlap evidence')
        if command == 'discover':
            sub.add_argument('--root', type=Path, required=True, help='Directory to inventory without modifying it')
        if command == 'all':
            sub.add_argument('--execute', action='store_true', help='Explicitly start the full pipeline')
            sub.add_argument('--no-plots', action='store_true', help='Skip figures while retaining prediction, numerical evaluation and the report')

    return parser


def new_run(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    base = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    for counter in range(10000):
        run = root / (base if counter == 0 else '%s_%03d' % (base, counter))
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue
    raise OSError('Could not allocate a unique timestamped output directory')


def check_output_not_in_input(output_root, paths):
    """Do not write inside any configured input directory or over an input file."""
    from mlip_compare_lib.provenance import walk_directory
    output_root = output_root.resolve()
    for path in paths:
        path = Path(path).resolve()
        if path == output_root or (path.is_dir() and output_root.is_relative_to(path)):
            raise ValueError('Output root would write into an input: %s' % path)
        if path.is_dir():
            def fail(exc):
                raise OSError('Cannot verify output separation: %s' % exc)
            for folder, _ in walk_directory(path, fail):
                if output_root.is_relative_to(folder.resolve()):
                    raise ValueError('Output root would write into an input: %s' % folder)


def _write_validation(config, config_path, sources, output_root, run=None):
    from mlip_compare_lib.data_validation import validate_data
    from mlip_compare_lib.provenance import fingerprints, runtime_metadata
    import yaml
    run = run or new_run(output_root)
    tables = run / '04_data_tables'
    tables.mkdir(exist_ok=True)
    print('Output:', run, flush=True)
    records_before = fingerprints(sources)
    try:
        result = validate_data(config, converter_path=config.get('vasp_to_train'))
    except Exception as exc:
        result = {'errors': ['Validation aborted: %s: %s' % (type(exc).__name__, exc)],
                  'warnings': [], 'open_questions': ['Data validation did not complete.']}
    records = fingerprints(sources)
    errors = result.setdefault('errors', [])
    for record in records_before + records:
        if 'error' in record:
            errors.append('Cannot fingerprint input %s: %s' % (record['path'], record['error']))
    before = {r['path']: (r.get('sha256'), r.get('size_bytes')) for r in records_before}
    after = {r['path']: (r.get('sha256'), r.get('size_bytes')) for r in records}
    changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
    if changed:
        errors.append('Inputs changed during validation: ' + ', '.join(changed))
    from mlip_compare_lib.overlap_policy import assess
    blockers, approved = assess(result, config)
    result['blocking_errors'] = blockers
    result['approved_overrides'] = approved
    if approved:
        notice = '已知训练/验证与测试结构重叠经用户明确允许保留；本结果仅供探索，不是独立测试。'
        result.setdefault('warnings', []).append(notice)
        result.setdefault('open_questions', []).append(notice)
    synthetic = config.get('analysis', {}).get('synthetic', False)
    prefix = 'SYNTHETIC_' if synthetic else ''
    (run / (prefix + 'config_snapshot.yaml')).write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    (tables / (prefix + 'validation.json')).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    questions = result.get('open_questions', [])
    (run / (prefix + 'OPEN_QUESTIONS.md')).write_text(('# SYNTHETIC open questions\n\n' if synthetic else '# Open questions\n\n') +
        ('\n'.join('- ' + str(q) for q in questions) if questions else '- No unresolved questions were reported by this stage.') + '\n', encoding='utf-8')
    manifest = {'stage': 'validation', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'runtime': runtime_metadata(), 'input_files': records,
                'input_fingerprints_before': records_before,
                'effective_output_root': str(output_root), 'synthetic': synthetic,
                'validation_status': 'failed' if blockers else 'passed_with_warnings' if result.get('warnings') or questions else 'passed',
                'approved_overrides': approved}
    (run / (prefix + 'manifest.json')).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Validation:', manifest['validation_status'], '; recorded errors:', len(errors), '; blocking errors:', len(blockers), '; warnings:', len(result.get('warnings', [])))
    for problem in blockers:
        print('Validation blocked:', problem)
    if blockers and result.get('leakage', {}).get('exact'):
        overlaps = result['leakage']['exact']
        print('Overlapping test structures:', len({(row['test_set'], row['test']) for row in overlaps}))
    if blockers:
        print('Validation details:', tables / (prefix + 'validation.json'))
    return run, result


def _copy_stage_tables(source, target, synthetic, names, optional_names=()):
    import shutil
    prefix = 'SYNTHETIC_' if synthetic else ''
    dst = target / '04_data_tables'
    dst.mkdir(exist_ok=True)
    for name in names:
        path = source / '04_data_tables' / (prefix + name + '.csv')
        if not path.is_file():
            raise ValueError('Required table missing: %s' % path)
        shutil.copyfile(path, dst / path.name)
    # Older evaluations predate virial sidecars; preserve their ability to plot
    # the other quantities, and let the plotter report absent virial explicitly.
    for name in optional_names:
        path = source / '04_data_tables' / (prefix + name + '.csv')
        if path.is_file():
            shutil.copyfile(path, dst / path.name)


def _required_run(value, option):
    if value is None:
        raise ValueError(option + ' is required for this stage')
    path = value.expanduser().resolve()
    if not path.is_dir():
        raise ValueError(option + ' is not an existing run directory: ' + str(path))
    return path



def _context_key(config):
    import hashlib
    value = dict(config)
    value.pop('output_root', None)
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def _verify_stage(run, config, prefix):
    """Check that a prior stage has matching config and unchanged saved artifacts."""
    from mlip_compare_lib.provenance import sha256
    root = Path(run).resolve()
    manifest_path = root / (prefix + 'manifest.json')
    if not manifest_path.is_file():
        raise ValueError('Missing provenance manifest in prior run: ' + str(root))
    meta = json.loads(manifest_path.read_text(encoding='utf-8'))
    if meta.get('config_key') != _context_key(config):
        raise ValueError('Prior run configuration differs: ' + str(root))
    if meta.get('stage_status') not in ('success', 'partial'):
        raise ValueError('Prior run did not finish successfully: ' + str(root))
    artifacts = meta.get('artifacts')
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError('Prior run has no artifact fingerprints: ' + str(root))
    for relative, expected in artifacts.items():
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file() or sha256(candidate) != expected:
            raise ValueError('Prior run artifact missing or modified: ' + str(candidate))
    from mlip_compare_lib.provenance import figure_artifacts
    external = figure_artifacts(config, root / '04_data_tables', synthetic=bool(prefix))
    if external != meta.get('external_artifacts', {}):
        raise ValueError('Prior run external figure provenance differs: ' + str(root))
    return meta


def _finish_stage(run, config, stage, code, prior, *, detail=None):
    from mlip_compare_lib.provenance import fingerprints, input_paths, runtime_metadata, sha256
    import yaml
    run = Path(run)
    prefix = 'SYNTHETIC_' if config.get('analysis', {}).get('synthetic', False) else ''
    manifest_path = run / (prefix + 'manifest.json')
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        meta = {'runtime': runtime_metadata(), 'input_files': []}
        # Preserve original input hashes from the nearest previous run.
        for source in prior:
            candidate = Path(source) / (prefix + 'manifest.json')
            if candidate.exists():
                old = json.loads(candidate.read_text(encoding='utf-8'))
                if old.get('input_files'):
                    meta['input_files'] = old['input_files']
                    break
        snapshot = run / (prefix + 'config_snapshot.yaml')
        if not snapshot.exists():
            snapshot.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
    questions = run / (prefix + 'OPEN_QUESTIONS.md')
    if not questions.exists():
        inherited = None
        for source in prior:
            candidate = Path(source) / (prefix + 'OPEN_QUESTIONS.md')
            if candidate.is_file():
                inherited = candidate.read_text(encoding='utf-8')
                break
        questions.write_text(inherited or ('# SYNTHETIC open questions\n\n- Review stage inputs and validation.\n' if prefix else '# Open questions\n\n- Review stage inputs and validation.\n'), encoding='utf-8')
    if code == 1:
        note = '- This run or an upstream stage is partial; inspect failed and excluded records before drawing conclusions.'
        current = questions.read_text(encoding='utf-8')
        if note not in current:
            questions.write_text(current.rstrip() + '\n' + note + '\n', encoding='utf-8')
    artifacts = {}
    for path in sorted(run.rglob('*')):
        if path.is_file() and path != manifest_path:
            artifacts[path.relative_to(run).as_posix()] = sha256(path)
    lineage = []
    for source in prior:
        source = Path(source).resolve()
        prior_manifest = source / (prefix + 'manifest.json')
        lineage.append({'path': str(source), 'manifest_sha256': sha256(prior_manifest) if prior_manifest.is_file() else None})
    from mlip_compare_lib.provenance import figure_artifacts
    external = figure_artifacts(config, run / '04_data_tables', synthetic=bool(prefix)) if code != 2 else {}
    meta.update({'external_artifacts': external, 'config_key': _context_key(config), 'last_stage': stage,
                 'stage_status': 'success' if code == 0 else 'partial' if code == 1 else 'failed',
                 'completed_utc': datetime.now(timezone.utc).isoformat(),
                 'source_runs': lineage, 'artifacts': artifacts})
    if detail: meta['stage_error'] = str(detail)
    manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return code

def main(argv=None):
    args = parser_for_cli().parse_args(argv)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    if hasattr(os, 'nice'):
        try: os.nice(10)
        except OSError: pass
    from mlip_compare_lib.config import ConfigError, load_config
    from mlip_compare_lib.provenance import input_paths
    run = None
    try:
        if args.command in ('init', 'discover'):
            import yaml
            draft_config = load_config(args.config.expanduser().resolve(), check_paths=False) if args.config else None
            synthetic = bool(draft_config and draft_config.get('analysis', {}).get('synthetic', False))
            default_root = Path(draft_config['output_root']) if draft_config else Path(__file__).resolve().parents[1] / 'pic'
            destination = args.out.expanduser().resolve() if args.out else default_root
            if not synthetic and any(part.upper() == 'SYNTHETIC' for part in destination.parts):
                raise ValueError('Real output root cannot be inside a SYNTHETIC directory')
            if synthetic: destination = destination / 'SYNTHETIC'
            prefix = 'SYNTHETIC_' if synthetic else ''
            if args.command == 'discover':
                source = args.root.expanduser().resolve()
                if not source.is_dir(): raise ValueError('Discovery root does not exist: %s' % source)
                check_output_not_in_input(destination, [source])
                print('Inventory root:', source)
            print('Result root:', destination)
            if args.dry_run:
                print('DRY RUN: no scan, file writing, prediction or training.')
                return 0
            run = new_run(destination)
            if args.command == 'init':
                example = Path(__file__).resolve().parents[1] / 'configs' / 'example.yaml'
                if synthetic:
                    sample = yaml.safe_load(example.read_text(encoding='utf-8'))
                    sample.setdefault('analysis', {})['synthetic'] = True
                    (run / (prefix + 'config_draft.yaml')).write_text(yaml.safe_dump(sample, sort_keys=False, allow_unicode=True), encoding='utf-8')
                else:
                    (run / (prefix + 'config_draft.yaml')).write_bytes(example.read_bytes())
                questions = ['Replace example paths and explicitly confirm units, model backends and source/test relationships.']
            else:
                from mlip_compare_lib.discovery import discover
                found = discover(source)
                if synthetic: found['draft_config'].setdefault('analysis', {})['synthetic'] = True
                (run / (prefix + 'config_draft.yaml')).write_text(yaml.safe_dump(found['draft_config'], sort_keys=False, allow_unicode=True), encoding='utf-8')
                (run / (prefix + 'discovery.json')).write_text(json.dumps(found, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                questions = found['open_questions']
            (run / (prefix + 'OPEN_QUESTIONS.md')).write_text(('# SYNTHETIC open questions\n\n' if synthetic else '# Open questions\n\n') + '\n'.join('- ' + str(x) for x in questions) + '\n', encoding='utf-8')
            print('Draft only; no formal configuration changed. Output:', run)
            return 0
        config_path = args.config.expanduser().resolve()
        config = load_config(config_path, check_paths=True)
        if bool(args.allow_known_overlap) != bool(args.approve_overlap_from):
            raise ValueError('--allow-known-overlap and --approve-overlap-from must be supplied together')
        approval_source = None
        if args.allow_known_overlap:
            from mlip_compare_lib.overlap_policy import overlap_digest
            from mlip_compare_lib.provenance import sha256
            pairs = []
            for pair in args.allow_known_overlap:
                pieces = pair.split(':')
                if len(pieces) != 2 or not all(pieces):
                    raise ValueError('Overlap pair must use TEST_ID:METHOD_ID')
                if pieces[0] not in {x['id'] for x in config['test_sets']} or pieces[1] not in {x['id'] for x in config['methods']}:
                    raise ValueError('Unknown test set or training method in ' + pair)
                entry = {'test_set': pieces[0], 'method': pieces[1]}
                if entry not in pairs: pairs.append(entry)
            pairs.sort(key=lambda p: (p['test_set'], p['method']))
            approval_source = _required_run(args.approve_overlap_from, '--approve-overlap-from')
            prior_prefix = 'SYNTHETIC_' if config.get('analysis', {}).get('synthetic', False) else ''
            _verify_stage(approval_source, config, prior_prefix)
            prior_report = approval_source / '04_data_tables' / (prior_prefix + 'validation.json')
            prior_data = json.loads(prior_report.read_text(encoding='utf-8'))
            all_exact = prior_data.get('leakage', {}).get('exact', [])
            pair_set = {(x['test_set'], x['method']) for x in pairs}
            selected = [x for x in all_exact if (x.get('test_set'), x.get('method')) in pair_set]
            if not selected or {(x.get('test_set'), x.get('method')) for x in selected} != pair_set:
                raise ValueError('Each approved pair must have recorded exact overlaps in the prior validation')
            config.setdefault('analysis', {})['approved_overlap_pairs'] = pairs
            config['analysis']['approved_overlap_sha256'] = overlap_digest(selected)
            config['analysis']['overlap_approval_evidence'] = {'validation_run': str(approval_source),
                'validation_sha256': sha256(prior_report), 'records': len(selected)}
            print('EXPLORATORY ONLY: explicitly retained %d previously recorded exact overlaps; test data are not independent.' % len(selected))
        threads = str(config.get('analysis', {}).get('threads', 1))
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[key] = threads
        output_root = args.out.expanduser().resolve() if args.out else Path(config['output_root'])
        synthetic = config.get('analysis', {}).get('synthetic', False)
        if not synthetic and any(part.upper() == 'SYNTHETIC' for part in output_root.parts):
            raise ValueError('Real output root cannot be inside a SYNTHETIC directory')
        config['output_root'] = str(output_root)
        if synthetic: output_root = output_root / 'SYNTHETIC'
        sources = list(input_paths(config, config_path))
        prior = [p.expanduser().resolve() for p in (args.input_run, args.validation_run, args.selfcheck_run, *args.cache_run) if p is not None]
        if approval_source is not None: prior.append(approval_source)
        check_output_not_in_input(output_root, sources + prior)
        print('Configuration:', config_path)
        print('Result root:', output_root)
        print('Tests:', len(config['test_sets']), 'methods:', len(config['methods']), 'models:', len(config['models']))
        if len(config['test_sets']) > 1:
            print('NOTICE: multiple test sets are predicted separately; pooled metrics are computed afterwards. '
                  'For one physically unified test, merge the structures first and configure one test set.')
        if args.dry_run or (args.command == 'all' and not args.execute):
            print('DRY RUN: paths checked; no structure analysis, result writing, prediction or training.')
            if args.command == 'all' and not args.execute: print('Use all --execute to start the complete pipeline.')
            return 0
        prefix = 'SYNTHETIC_' if synthetic else ''
        stage_sources = [p.expanduser().resolve() for p in (args.input_run, args.validation_run, args.selfcheck_run) if p is not None]
        source_metadata = [_verify_stage(source, config, prefix) for source in stage_sources]
        prediction_incomplete = any(meta.get('stage_status') == 'partial' for meta in source_metadata)
        if args.command in ('validate', 'all'):
            run, validation = _write_validation(config, config_path, sources, output_root)
            if validation.get('blocking_errors', validation.get('errors')): return _finish_stage(run, config, args.command, 1, prior)
            if args.command == 'validate': return _finish_stage(run, config, args.command, 0, prior)
            validation_run = run
        else:
            validation_run = None
            if args.command in ('selfcheck', 'predict', 'evaluate', 'tables', 'report') and (not synthetic or args.command not in ('evaluate', 'tables') or args.validation_run is not None):
                validation_run = _required_run(args.validation_run, '--validation-run')
        selfcheck_run = run if args.command == 'all' else None
        if args.command in ('predict', 'evaluate', 'tables') and (not synthetic or args.command == 'predict' or args.selfcheck_run is not None):
            selfcheck_run = _required_run(args.selfcheck_run, '--selfcheck-run')
        if args.command in ('evaluate', 'tables') and bool(validation_run) != bool(selfcheck_run):
            raise ValueError('Provide --validation-run and --selfcheck-run together')
        input_run = None
        if args.command in ('evaluate', 'tables', 'plot', 'report'):
            input_run = _required_run(args.input_run, '--input-run')
        if run is None:
            run = new_run(output_root)
            print('Output:', run, flush=True)
        if args.command in ('selfcheck', 'all'):
            from mlip_compare_lib.prediction import run_selfcheck
            check = run_selfcheck(config, config_path, validation_run, run)
            if check['status'] == 'failed':
                print('No model passed selfcheck; prediction blocked.', file=sys.stderr)
                return _finish_stage(run, config, args.command, 1, prior)
            if check['status'] == 'partial':
                prediction_incomplete = True
                print('PARTIAL selfcheck: only individually passed models may be predicted; failures will be recorded.', file=sys.stderr)
            if args.command == 'selfcheck': return _finish_stage(run, config, args.command, 1 if prediction_incomplete else 0, prior)
        if args.command in ('predict', 'all'):
            from mlip_compare_lib.prediction import run_predict
            pred = run_predict(config, config_path, validation_run, selfcheck_run, run, cache_dirs=args.cache_run)
            if pred['status'] != 'complete':
                prediction_incomplete = True
                print('Prediction incomplete; failures will remain visible in evaluation tables.', file=sys.stderr)
            if args.command == 'predict': return _finish_stage(run, config, args.command, 1 if prediction_incomplete else 0, prior)
            input_run = run
        if args.command in ('evaluate', 'tables', 'all'):
            from mlip_compare_lib.evaluation import write_evaluation
            prediction_run = input_run
            caches = sorted((prediction_run / 'predictions').glob('*.npz'))
            if not caches:
                raise ValueError('No prediction caches in ' + str(prediction_run / 'predictions'))
            context = {'config_path': config_path, 'validation_run': validation_run,
                       'selfcheck_run': selfcheck_run, 'prediction_run': prediction_run}
            results = write_evaluation(config, caches, run, validation_context=context if validation_run and selfcheck_run else None)
            if results.get('failed_predictions'):
                prediction_incomplete = True
                print('Evaluation has failed predictions; see failed_predictions table.', file=sys.stderr)
            if args.command in ('evaluate', 'tables'): return _finish_stage(run, config, args.command, 1 if prediction_incomplete else 0, prior)
            input_run = run
        if args.command == 'all' and args.no_plots:
            print('Plots skipped (--no-plots); numerical evaluation and report are retained.')
        if args.command in ('plot', 'all') and not getattr(args, 'no_plots', False):
            from mlip_compare_lib.plotting import plot_results
            if args.command == 'plot':
                _copy_stage_tables(input_run, run, synthetic, ['metrics', 'prediction_values', 'structure_errors', 'paired_differences', 'seed_summary', 'failed_predictions', 'stress_sign_diagnostics', 'wide_summary'], optional_names=['virial_metrics', 'virial_prediction_values', 'virial_unavailable'])
            figures = plot_results(config, run, partial=prediction_incomplete)
            print('Figures:', len(figures['figures']))
            if figures['warnings']:
                prefix = 'SYNTHETIC_' if config.get('analysis', {}).get('synthetic', False) else ''
                print('Plot warnings:', len(figures['warnings']), '; details:', run / '04_data_tables' / (prefix + 'plot_warnings.csv'))
            if args.command == 'plot': return _finish_stage(run, config, args.command, 1 if prediction_incomplete else 0, prior)
            input_run = run
        if args.command in ('report', 'all'):
            from mlip_compare_lib.report import write_report
            if args.command == 'report':
                import shutil
                src = input_run / '04_data_tables'
                if not src.is_dir(): raise ValueError('Missing tables in input run: ' + str(src))
                shutil.copytree(src, run / '04_data_tables')
                val_file = validation_run / '04_data_tables' / (prefix + 'validation.json')
                if not val_file.is_file(): raise ValueError('Missing validation report: ' + str(val_file))
                if not (run / '04_data_tables' / val_file.name).exists():
                    shutil.copyfile(val_file, run / '04_data_tables' / val_file.name)
                validation = json.loads((validation_run / '04_data_tables' / (prefix + 'validation.json')).read_text(encoding='utf-8'))
            # all already has validation and an OPEN_QUESTIONS file; report merges in CLI.
            report = write_report(config, validation, run, synthetic=synthetic)
            questions_file = run / (prefix + 'OPEN_QUESTIONS.md')
            existing = questions_file.read_text(encoding='utf-8') if questions_file.exists() else '# Open questions\n'
            extra = report.get('open_questions', [])
            if extra: existing += '\n' + '\n'.join('- ' + str(x) for x in extra) + '\n'
            questions_file.write_text(existing, encoding='utf-8')
            if prediction_incomplete:
                with Path(report['report']).open('a', encoding='utf-8') as handle:
                    handle.write('\n\n**Partial result:** an upstream stage reported failures; inspect the failure tables before drawing conclusions.\n')
            print('Report:', report['report'])
            return _finish_stage(run, config, args.command, 1 if prediction_incomplete else 0, prior)
        return _finish_stage(run, config, args.command, 0, prior)
    except (ConfigError, OSError, ValueError, ImportError, RuntimeError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        if run is not None and 'config' in locals():
            try: _finish_stage(run, config, args.command, 2, locals().get('prior', []), detail=exc)
            except Exception: pass
        return 2


if __name__ == '__main__':
    sys.exit(main())
