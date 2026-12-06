"""Find nearby prediction jobs by their actual model files and verified prior results."""
from functools import lru_cache
from itertools import islice
import json
import os
from pathlib import Path
import sys

from paths import local_path, resolve_path


SCRIPTS = Path(__file__).resolve().parent.parent / "mlip-compare" / "scripts"
LIMIT = 160
METADATA_LIMIT = 16 * 1024 * 1024
READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError)


@lru_cache(maxsize=1)
def _native():
    # The same read-only config loader and context digest as the comparison launcher.
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import run_compare_job as job
    from mlip_compare_lib import overlap_policy, provenance
    return job, overlap_policy, provenance


def _files(folder, limit=LIMIT):
    """Do not infer a unique choice from a partial directory listing."""
    if not folder.is_dir():
        return []
    with os.scandir(folder) as entries:
        rows = list(islice(entries, limit + 1))
    if len(rows) > limit:
        raise ValueError(f"{folder} 中条目较多，请直接选择预测任务目录或配置文件。")
    return sorted((Path(row.path) for row in rows if not row.name.startswith(".")), key=lambda p: p.name)


def _metadata(path):
    if not path.is_file() or path.stat().st_size > METADATA_LIMIT:
        raise ValueError("无法读取任务记录。")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("任务记录格式不符。")
    return value


@lru_cache(maxsize=512)
def _hash_version(path, device, inode, size, mtime, ctime):
    return _native()[2].sha256(path)


def _digest(path):
    info = path.stat()
    return _hash_version(path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _final_model(run):
    try:
        record = _metadata(run / "manifest.json")
        if record.get("status") == "complete":
            final = record["final_model"]
            # Archives can be moved. Bind the local copy to the manifest by content.
            path = run / "models" / Path(final["path"]).name
            if path.is_file() and _digest(path) == final["sha256"]:
                return path.resolve()
    except READ_ERRORS:
        pass
    return None


def _training_context(selected):
    """Return training root + eligible final weights. A run/model selection narrows the set."""
    folder = selected if selected.is_dir() else selected.parent
    run = folder.parent if folder.name in ("models", "inputs", "checkpoints", "results", "logs") else folder
    if (run / "manifest.json").is_file() and (run / "models").is_dir():
        final = _final_model(run)
        return run.parent.parent, {final} if final and (selected.is_dir() or selected == final) else set()
    base = folder.parent if folder.name in ("models", "runs") else folder
    # A distinct weight selected in a training root (e.g. the foundation) must
    # never lead to predicting with that root's fine-tuned model instead.
    if selected.is_file():
        return base, {selected} if selected.suffix.lower() == ".model" else set()
    runs = base / "runs"
    training = False
    train_config = base / "config.yaml"
    if train_config.is_file() and train_config.stat().st_size <= 1024 * 1024:
        import yaml
        try:
            data = yaml.safe_load(train_config.read_bytes())
            training = isinstance(data, dict) and all(isinstance(data.get(k), dict) for k in ("training", "model", "data"))
            if training:
                runs = resolve_path(data.get("output_root", "runs"), base=base)
        except (yaml.YAMLError, UnicodeError, ValueError):
            pass
    if not runs.is_dir():
        return (base, set()) if training else (folder, None)
    finals = {_final_model(run) for run in _files(runs) if run.is_dir() and not run.is_symlink()}
    finals.discard(None)
    return (base, finals) if finals or training else (folder, None)


def task_config(path):
    """Resolve a two-file task's parameter selection to its bound INPUT.

    Standalone complete jobs always keep their explicitly selected identity.
    Never select an unrelated INPUT merely because it is in the same folder.
    """
    path = Path(path).resolve()
    task = path.parent / "INPUT"
    if path == task or not task.is_file() or not path.is_file():
        return path
    if max(path.stat().st_size, task.stat().st_size) > 1024 * 1024:
        return path
    import yaml
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        bound = yaml.safe_load(task.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict) or not isinstance(bound, dict):
            return path
        if any(k in raw for k in ("skill", "inputs", "model", "test_set", "test_sets", "groups")):
            return path
        if (bound.get("skill") == "mlip-compare" and isinstance(bound.get("inputs"), dict)
                and isinstance(bound.get("parameters"), str)
                and resolve_path(bound["parameters"], base=task.parent) == path):
            return task
    except (OSError, UnicodeError, ValueError, yaml.YAMLError):
        pass
    return path


def _configs(folder):
    paths = [task_config(p) for p in _files(folder)
            if p.is_file() and (p.name == "INPUT" or p.suffix.lower() in (".yaml", ".yml"))
            and not p.name.startswith(("config_snapshot.", "mace_training.", "SYNTHETIC_"))]
    return list(dict.fromkeys(paths))


def _candidates(base, training, selected):
    if selected.is_file() and (selected.name == "INPUT" or selected.suffix.lower() in (".yml", ".yaml")):
        return [task_config(selected)]
    paths = _configs(base)
    if training and base.parent != Path(base.anchor) and not base.parent.is_mount():
        paths.extend(_configs(base.parent))
        for sibling in _files(base.parent):
            if sibling != base and sibling.is_dir() and not sibling.is_symlink():
                # Avoid traversing every unrelated sibling's files if it is very large.
                try:
                    paths.extend(_configs(sibling))
                except (PermissionError, FileNotFoundError):
                    continue
    return list(dict.fromkeys(p.resolve() for p in paths))


def _eligible(path, models):
    if path.stat().st_size > 1024 * 1024:
        return None
    cfg = _native()[0].validate_job(path)
    if models is not None and not any(Path(row["file"]).resolve() in models for row in cfg["models"]):
        return None
    return cfg


def _matches_inputs(path, cfg, manifest):
    # Directory inputs may contain newly added files. Leave these to the full
    # native validation instead of guessing their identity from old filenames.
    files = {p.resolve() for p in _native()[2].input_paths(cfg, path)}
    recorded = manifest.get("input_files", [])
    if len(recorded) != len(files) or {r["path"] for r in recorded} != {str(p) for p in files}:
        return False
    for r in recorded:
        p = Path(r["path"])
        if not p.is_file() or p.stat().st_size != r.get("size_bytes") or _digest(p) != r.get("sha256"):
            return False
    return True


def _artifact(folder, manifest, relative):
    path = (folder / relative).resolve()
    if (not path.is_relative_to(folder) or not path.is_file()
            or manifest.get("artifacts", {}).get(relative) != _digest(path)):
        raise ValueError("历史输出与记录不同。")
    return path


def _previous(folder, manifest, cfg, key, prefix):
    if manifest.get("stage_status") != "success" or manifest.get("last_stage") not in ("all", "evaluate"):
        return None
    if manifest.get("config_key") != key:
        # Native exploratory runs bind the same config plus the exact approved
        # overlaps. Remove only those three derived fields from its signed snapshot.
        import yaml
        snapshot = _artifact(folder, manifest, prefix + "config_snapshot.yaml")
        if snapshot.stat().st_size > METADATA_LIMIT:
            return None
        try:
            saved = yaml.safe_load(snapshot.read_bytes())
        except yaml.YAMLError:
            return None
        native_key = _native()[0].core_cli._context_key
        if native_key(saved) != manifest.get("config_key"):
            return None
        for field in ("approved_overlap_pairs", "approved_overlap_sha256", "overlap_approval_evidence"):
            saved["analysis"].pop(field, None)
        if native_key(saved) != key:
            return None
    prediction = _metadata(_artifact(folder, manifest, prefix + "prediction_report.json"))
    expected = {(model["id"], test["id"]) for model in cfg["models"] for test in cfg["test_sets"]}
    outputs = prediction.get("outputs", [])
    if (prediction.get("status") != "complete" or prediction.get("skipped_models")
            or len(outputs) != len(expected) or {(r["model_id"], r["test_id"]) for r in outputs} != expected
            or any(r.get("failed") != [] or not r.get("successful", 0) > 0 for r in outputs)):
        return None
    table = _artifact(folder, manifest, "04_data_tables/" + prefix + "prediction_values.csv")
    return {"folder": str(folder), "table": str(table)}


def _history(cfg, config, option):
    native, policy, _ = _native()
    key = native.core_cli._context_key(cfg)
    synthetic = cfg.get("analysis", {}).get("synthetic", False)
    prefix = "SYNTHETIC_" if synthetic else ""
    root = Path(cfg["output_root"])
    if synthetic:
        root = root / "SYNTHETIC"
    # A new job has no history. Existing runs generally have ISO-like directory names.
    if not root.is_dir():
        return
    with os.scandir(root) as entries:
        runs = sorted((Path(entry.path) for entry in islice(entries, 4096)
                       if entry.is_dir(follow_symlinks=False)), reverse=True)[:48]
    for run in runs:
        try:
            manifest = _metadata(run / (prefix + "manifest.json"))
            if (manifest.get("stage_status") not in ("success", "partial") or
                    not _matches_inputs(config, cfg, manifest)):
                continue
            if not option["previous"]:
                option["previous"] = _previous(run, manifest, cfg, key, prefix)
            if manifest.get("config_key") != key:
                continue
            validation = _artifact(run, manifest, "04_data_tables/" + prefix + "validation.json")
            report = _metadata(validation)
            for test in option["tests"]:
                record = next((r for r in report["test_sets"] if r["id"] == test["id"] and r["path"] == test["path"]), {})
                test["count"] = record.get("total")
            exact = report.get("leakage", {}).get("exact", [])
            blockers = report.get("blocking_errors", [])
            if blockers == [policy.OVERLAP_ERROR] and exact:
                pairs = {(r["test_set"], r["method"]) for r in exact}
                if len(pairs) == 1:
                    if manifest.get("last_stage") == "validate":
                        native.core_cli._verify_stage(run, cfg, prefix)
                    test_id, method_id = next(iter(pairs))
                    overlap = {"pair": test_id + ":" + method_id, "report": str(run),
                               "count": len({r["test"] for r in exact}), "validation": str(validation),
                               "sha256": _digest(validation), "records_sha256": policy.overlap_digest(exact)}
                    if option["overlap"] is None:
                        option["overlap"] = overlap
                    elif option["overlap"]["records_sha256"] != overlap["records_sha256"]:
                        option["warning"] = "历史验证报告的重合记录不同，请在完整设置中选择报告。"
                else:
                    option["warning"] = "历史报告含多组重合，请查看验证报告后选择复测范围。"
            elif blockers:
                option["warning"] = "上次验证还发现其他问题，请查看该次验证报告。"
        except READ_ERRORS:
            continue
    if option["warning"]:
        option["overlap"] = None


def discover(folder, config=None):
    """Look only in the task itself or nearby jobs referencing known local weights."""
    selected = local_path(folder, directory=False)
    chosen = resolve_path(config, base=selected if selected.is_dir() else selected.parent) if config else None
    options = []
    missing = {"status": "missing", "options": [], "message": "未找到适用的预测配置。请打开预测目录，或手动选择比较配置。"}
    try:
        base, models = _training_context(selected)
        paths = [task_config(chosen)] if chosen else _candidates(base, bool(models), selected)
    except READ_ERRORS as exc:
        return {**missing, "message": str(exc)}
    if selected.is_file() and (selected.name == "INPUT" or selected.suffix.lower() in (".yaml", ".yml")):
        models = None
    for path in paths:
        try:
            cfg = _eligible(path, models)
            if cfg is None:
                continue
            option = {"folder": str(path.parent), "config": str(path), "config_sha256": _digest(path),
                      "models": [{"id": r["id"], "name": r.get("label") or r["id"], "path": r["file"]} for r in cfg["models"]],
                      "tests": [{"id": r["id"], "name": r.get("label") or Path(r["path"]).name, "path": r["path"],
                                 "count": None} for r in cfg["test_sets"]], "overlap": None, "previous": None, "warning": ""}
            _history(cfg, path, option)
            options.append(option)
        except READ_ERRORS:
            continue
    if not options and chosen:
        return {**missing, "message": "所选配置无法通过比较技能检查，或没有引用当前目录的模型。请核对配置和输入路径。"}
    if not options:
        return missing
    if len(options) == 1 and (chosen or not models or len(models) == 1 and len(options[0]["models"]) == 1):
        return {"status": "ready", "options": options, "message": ""}
    return {"status": "choose", "options": options, "message": "当前目录涉及多份配置或多个模型，请选择要使用的预测任务。"}
