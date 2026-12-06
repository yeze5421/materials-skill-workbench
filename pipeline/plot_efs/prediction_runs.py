"""Resolve one reported prediction from a completed MLIP-Compare results directory."""
import hashlib
import json
from pathlib import Path


def _object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 需要包含 JSON 对象。")
    return data


def _records(doc, key):
    rows = doc.get(key)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"运行记录中的 {key} 列表无效。")
    return rows


def _artifact(root, relative, artifacts):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"结果目录缺少原始产物 {relative}：{root}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    if artifacts.get(relative) != sha:
        raise ValueError(f"运行清单与 {path} 的 SHA-256 不一致。")
    return path, sha


def _reported_outputs(root):
    """Read the inventory and the matching report, without loading prediction caches."""
    manifest = _object(root / "manifest.json")
    if manifest.get("stage_status") not in ("success", "partial"):
        raise ValueError(f"{root} 缺少已结束的预测任务记录。")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"{root} 的运行清单缺少产物哈希。")
    predictions = _object(_artifact(root, "prediction_report.json", artifacts)[0])
    if predictions.get("status") not in ("complete", "partial"):
        raise ValueError(f"{root} 的预测报告未完成。")
    outputs = _records(predictions, "outputs")
    skipped_ids = [entry.get("model_id") for entry in _records(predictions, "skipped_models")]
    if not all(isinstance(mid, str) and mid.strip() for mid in skipped_ids):
        raise ValueError(f"{root} 的预测报告缺少跳过模型的标识。")
    skipped = set(skipped_ids)
    pairs = [(row.get("model_id"), row.get("test_id")) for row in outputs]
    if any(not all(isinstance(x, str) and x for x in pair) for pair in pairs) or len(pairs) != len(set(pairs)):
        raise ValueError(f"{root} 的预测报告含重复或空的模型、测试集标识。")
    return manifest, predictions, outputs, skipped


def _reported_success(row, skipped):
    count = row.get("successful")
    return row["model_id"] not in skipped and row.get("failed") == [] and type(count) is int and count > 0


def prediction_choices(root):
    """List the report's successful candidates in order; the selected cache is verified on use."""
    root = Path(root).resolve()
    _, _, outputs, skipped = _reported_outputs(root)
    choices = [dict(model_id=row["model_id"], test_id=row["test_id"]) for row in outputs
               if _reported_success(row, skipped)]
    if not choices:
        raise ValueError(f"{root} 的预测报告中没有成功且无失败记录的模型和测试集组合。")
    return choices


def resolve_prediction(root, *, model_id=None, test_id=None):
    """Use a local run's hashed inventory, including when moved with all artifacts."""
    root = Path(root).resolve()
    manifest, predictions, outputs, skipped = _reported_outputs(root)
    artifacts = manifest["artifacts"]
    def report(relative):
        return _object(_artifact(root, relative, artifacts)[0])
    matches = [row for row in outputs if (model_id is None or row["model_id"] == model_id)
               and (test_id is None or row["test_id"] == test_id)]
    if skipped and model_id is None:
        available = "、".join(dict.fromkeys(r["model_id"] for r in outputs if _reported_success(r, skipped)))
        raise ValueError(f"此次运行跳过了部分模型，请用 model_id 指定成功的模型。可选：{available}")
    if len(matches) != 1:
        choices = "、".join(f"{r['model_id']}/{r['test_id']}" for r in outputs if _reported_success(r, skipped))
        raise ValueError(f"{root} 匹配到 {len(matches)} 个预测结果，请填写 model_id 和 test_id。已有组合：{choices}")
    row = matches[0]
    model_id, test_id = row["model_id"], row["test_id"]
    success = row.get("successful")
    if not _reported_success(row, skipped):
        raise ValueError(f"{model_id}/{test_id} 预测存在失败或跳过项。")
    check = report("selfcheck.json")
    checked = [x for x in _records(check, "models") if x.get("model_id") == model_id]
    if (len(checked) != 1 or checked[0].get("status") != "passed" or not check.get("validation_key")
            or check["validation_key"] != predictions.get("validation_key")):
        raise ValueError(f"{model_id} 缺少与该次预测一致的模型自检通过记录。")
    validation = report("04_data_tables/validation.json")
    subset = [t for t in _records(validation, "test_sets") if t.get("id") == test_id]
    if (validation.get("blocking_errors") != [] or len(subset) != 1
            or subset[0].get("accepted") != success or subset[0].get("total") != success
            or subset[0].get("excluded") != 0):
        raise ValueError(f"{model_id}/{test_id} 的验证或覆盖率不完整（成功 {success} 个结构）。")
    recorded = row.get("file")
    if not isinstance(recorded, str) or Path(recorded).suffix != ".npz":
        raise ValueError("预测报告缺少 NPZ 文件名。")
    relative = "predictions/" + Path(recorded).name
    cache, digest = _artifact(root, relative, artifacts)
    if row.get("sha256") != digest:
        raise ValueError(f"预测报告与 {cache} 的 SHA-256 不一致。")
    leakage = validation.get("leakage")
    if not isinstance(leakage, dict):
        raise ValueError(f"{root} 缺少测试集与训练集的重合检查记录。")
    overlaps = [x for x in _records(leakage, "exact") if x.get("test_set") == test_id]
    evidence = dict(run=str(root), model_id=model_id, test_id=test_id, file=str(cache), sha256=digest,
                    run_status=manifest["stage_status"], prediction_status=predictions["status"],
                    successful=success, total=subset[0]["total"], exact_overlaps=overlaps)
    # This snapshot supplies physical conventions to the existing test-identity
    # check when two caches record different test file hashes.
    if "config_snapshot.yaml" in artifacts:
        _artifact(root, "config_snapshot.yaml", artifacts)
    return cache, evidence
