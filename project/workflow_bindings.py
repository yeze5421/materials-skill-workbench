"""Connect a completed comparison's verified prediction data to a plotting node."""
from collections import Counter
import io
import json
from pathlib import Path
import re
import runpy

from compare_context import _artifact, _metadata
from input_agent import parsed, read_input
from paths import local_path, resolve_path
from transfers import receive_file


def prediction_outputs(plan, store):
    step = next((step for step in plan["steps"] if step["id"] == "run"), {})
    if not step.get("job_id") or plan["state"] != "completed":
        raise ValueError("预测节点尚未完成。")
    job, log = store.log(step["job_id"], from_start=True)
    if (job["skill"], job["action"], job["status"]) != ("mlip-compare", "execute", "succeeded"):
        raise ValueError("上游节点还没有一次成功的预测运行。")
    locations = {line[8:].strip() for line in log.splitlines() if line.startswith("Output: ")}
    if len(locations) != 1 or not Path(next(iter(locations))).is_absolute():
        raise ValueError("无法从这次预测的日志中确定唯一的结果目录。")
    folder = local_path(next(iter(locations)))
    prefix = "" if (folder / "manifest.json").is_file() else "SYNTHETIC_"
    manifest = _metadata(folder / (prefix + "manifest.json"))
    config = resolve_path(plan["params"]["config"], base=Path(plan["folder"]))
    if manifest.get("stage_status") != "success" or str(config) not in {
            r.get("path") for r in manifest.get("input_files", [])}:
        raise ValueError("预测结果清单与该节点的实际配置不一致。")
    report = _metadata(_artifact(folder, manifest, prefix + "prediction_report.json"))
    rows = report.get("outputs", [])
    if not rows or report.get("status") != "complete" or report.get("skipped_models") or any(
            row.get("failed") or not row.get("successful", 0) for row in rows):
        raise ValueError("这次预测没有完整的预测表可供绘图。")
    if len({row["test_id"] for row in rows}) > 1:
        raise ValueError("同一张模型对比图需要使用同一个测试集，请把多个测试集分别接到各自的绘图节点。")
    overlap = next((item for item in manifest.get("approved_overrides", [])
                    if item.get("code") == "known_exact_overlap"), None)
    def model_label(row):
        name = row["model_id"]
        return f"{name}（探索性复测，含已知重合）" if overlap else name
    if len(rows) == 1 and not prefix:
        table = _artifact(folder, manifest, "04_data_tables/" + prefix + "prediction_values.csv")
        return [(model_label(rows[0]), table)]
    # Multi-model CSVs mix models. Synthetic CSVs prefix their column names.
    # In both cases the plotter can read each model's original NPZ.
    results = []
    for row in rows:
        archive = resolve_path(row["file"], base=folder)
        if not archive.is_relative_to(folder):
            raise ValueError("预测报告中的模型结果位于本次输出目录以外。")
        results.append((model_label(row), _artifact(folder, manifest, archive.relative_to(folder).as_posix())))
    return results


def toml_value(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(json.dumps(k, ensure_ascii=False) + " = " + toml_value(v) for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(x) for x in value) + "]"
    if isinstance(value, (str, bool, float, int)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    raise ValueError("原绘图 INPUT 含有绘图脚本未支持的参数类型。")


def plot_input(folder, models):
    source = folder / "INPUT"
    cfg = {}
    if source.exists():
        text, error = read_input(source)
        if error:
            raise ValueError(error["reason"])
        fmt, raw = parsed(text)
        if fmt == "toml" and ("plot" in raw or "stitch" in raw):
            cfg = raw
        elif fmt in ("yaml", "json") and raw.get("skill") == "pipeline":
            runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "pipeline" / "run_figures.py"))
            with runner["effective_config"](source) as effective:
                runner["selected_steps"](effective)
                fmt, cfg = parsed(effective.read_text(encoding="utf-8-sig"))
                if fmt != "toml":
                    raise ValueError(f"无法读取绘图任务参数：{source}")
        elif re.search(r"(?m)^\s*\[(?:plot|run|stitch)\]", text):
            raise ValueError(f"绘图 INPUT 的 TOML 格式有误，请核对后重试：{source}")
    for section in ("run", "plot", "stitch"):
        if section in cfg and not isinstance(cfg[section], dict):
            raise ValueError(f"绘图 INPUT 中的 [{section}] 需要是一个 TOML 配置段。")
    steps = cfg.get("run", {}).get("steps", [k for k in ("plot", "stitch") if k in cfg] or ["plot"])
    if steps not in (["plot"], ["plot", "stitch"]):
        raise ValueError("预测数据连线需要绘图步骤。仅拼图请使用执行顺序连线。")
    plot = dict(cfg.get("plot", {"figures": ["overview"], "formats": ["png"], "language": "zh"}))
    original_out = resolve_path(str(plot.get("out", "pic")), base=folder)
    for key in ("archive_root", "base_run", "ft_run"):
        plot.pop(key, None)
    plot.update(models=models, out="pic")
    bars = plot.get("bars", {})
    if not isinstance(bars, dict):
        raise ValueError("绘图 INPUT 的 plot.bars 应是一组柱状图设置。")
    if bars.get("source") == "table":
        if plot.get("figures") == ["bars"]:
            raise ValueError("这份 INPUT 只画外部表格。使用预测数据连线时请选预测统计柱状图或其他预测图。")
        if bars.get("file"):
            bars["file"] = str(resolve_path(bars["file"], base=folder))
    sections = {"run": {"steps": steps}, "plot": plot}
    if "stitch" in steps:
        stitch = dict(cfg.get("stitch", {}))
        images = []
        if not isinstance(stitch.get("images", []), list):
            raise ValueError("绘图 INPUT 的 stitch.images 应为图片路径列表。")
        for raw in stitch.get("images", []):
            path = resolve_path(raw, base=folder)
            images.append(str(Path("pic") / path.relative_to(original_out)) if path.is_relative_to(original_out) else str(path))
        stitch["images"] = images
        stitch["output"] = str(Path("pic") / Path(stitch.get("output", "stitched.png")).name)
        sections["stitch"] = stitch
    chunks = ["[" + name + "]\n" + "\n".join(json.dumps(k, ensure_ascii=False) + " = " + toml_value(v) for k, v in settings.items())
              for name, settings in sections.items()]
    return ("\n\n".join(chunks) + "\n").encode("utf-8")


def prepare(flow, node, parents, store):
    folder = local_path(node["folder"])
    sources = []
    for parent in parents:
        if parent["edge"]["kind"] == "prediction_table":
            for label, path in prediction_outputs(parent["plan"], store):
                sources.append((parent["node"]["id"], label, path))
    if not sources:
        return {"folder": str(folder), "params": node["params"]}
    names = Counter(label for _, label, _ in sources)
    models = [{"name": (f"{label} ({source})" if names[label] > 1 else label), "file": str(path)}
              for source, label, path in sources]
    content = plot_input(folder, models)
    destination = folder
    for part in ("workflow_runs", flow["id"], node["id"]):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", part):
            raise ValueError("工作流或节点编号无效。")
        destination = destination / part
        destination.mkdir(exist_ok=True)
        if destination.is_symlink():
            raise ValueError("工作流输出目录中出现符号链接，请换一个输出目录。")
    target = destination / "INPUT"
    try:
        receive_file(destination, "INPUT", io.BytesIO(content), len(content))
    except FileExistsError:
        if target.is_symlink() or not target.is_file() or target.stat().st_size != len(content) or target.read_bytes() != content:
            raise ValueError(f"这个节点已有不同的绘图 INPUT，请另存一份工作流：{target}") from None
    return {"folder": str(destination), "params": node["params"],
            "details": {"tables": [str(path) for _, _, path in sources], "input": str(target),
                        "output_dir": str(destination / "pic")}}
