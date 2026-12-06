"""Read coverage and physical RMSE values from the output of one approved compare job."""
import csv
import json
import math
from pathlib import Path

from paths import resolve_path


QUANTITIES = {
    "energy": ("每原子能量", 1000.0, "meV/atom"),
    "forces": ("力", 1.0, "eV/Å"),
    "stress": ("应力", 160.2176634, "GPa"),
}


def read_json(path):
    with path.open("rb") as stream:
        return json.load(stream)


def summarize(folder, config):
    manifest = read_json(folder / "manifest.json")
    if not any(Path(item["path"]) == config for item in manifest["input_files"]):
        raise ValueError("结果清单未记录本次配置文件。")
    tables = folder / "04_data_tables"
    validation = read_json(tables / "validation.json")
    blockers = validation.get("blocking_errors", [])
    if blockers:
        return {"folder": str(folder), "message": "数据检验未通过：" + "；".join(map(str, blockers[:3]))[:1200]}
    report = read_json(folder / "prediction_report.json")
    outputs = report["outputs"]
    if len(outputs) != 1 or report.get("total_models", 1) != 1:
        return {"folder": str(folder), "message": "可在此目录的预测报告和 metrics.csv 中按模型查看覆盖数和误差。"}
    model = outputs[0]
    test = next((v for v in validation["test_sets"] if v["id"] == model["test_id"]), None)
    if test is None:
        raise ValueError("预测与检验记录中的测试集不一致。")
    total, success = int(test["total"]), int(model["successful"])
    if not 0 <= success <= total:
        raise ValueError("预测覆盖数与测试集大小不一致。")
    metrics = {}
    with (tables / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            prop = row["property"]
            if row["model"] != model["model_id"] or row["test_subset"] != model["test_id"] or prop not in QUANTITIES:
                continue
            if prop in metrics:
                raise ValueError("指标表中有重复的性质记录。")
            label, scale, unit = QUANTITIES[prop]
            if row["RMSE"]:
                value = float(row["RMSE"]) * scale
                if math.isfinite(value) and value >= 0:
                    metrics[prop] = {"property": prop, "label": label, "value": value, "unit": unit}
    result = {"folder": str(folder), "total_frames": total, "successful_frames": success,
              "failed_frames": len(model["failed"]), "excluded_frames": int(test.get("excluded", 0)),
              "metrics": [metrics[prop] for prop in QUANTITIES if prop in metrics]}
    notes = []
    if any(row.get("code") == "known_exact_overlap" for row in validation.get("approved_overrides", [])):
        shared = {row["test"] for row in validation["leakage"]["exact"] if row["test_set"] == model["test_id"]}
        notes.append(f"这次复测保留了 {len(shared)} 个与训练或验证集重合的测试结构，误差仅供探索。")
    if len(metrics) != len(QUANTITIES):
        notes.append("部分性质没有可用的 RMSE，请查看结果目录中的指标表。")
    if notes:
        result["message"] = " ".join(notes)
    return result


def with_results(workflow, store):
    if workflow["skill"] != "mlip-compare" or workflow["state"] not in ("completed", "failed"):
        return workflow
    run = next((step for step in workflow["steps"] if step["id"] == "run" and step["job_id"]), None)
    if not run:
        return workflow
    try:
        # The compare runner prints its exact run directory early. Multiple different
        # directories can belong to a batch; never select another job by modification time.
        _, log = store.log(run["job_id"], from_start=True)
        folders = {Path(line[8:].strip()) for line in log.splitlines() if line.startswith("Output: ")}
        if len(folders) == 1 and next(iter(folders)).is_absolute():
            folder = next(iter(folders))
            config = resolve_path(workflow["params"]["config"], base=Path(workflow["folder"]))
            result = summarize(folder, config)
        else:
            result = {"message": "请在本次运行日志中查看结果目录和完成情况。"}
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        result = {"message": "本次运行尚无可核对的完整指标，请查看该步骤的运行日志。"}
    return {**workflow, "comparison_result": result}
