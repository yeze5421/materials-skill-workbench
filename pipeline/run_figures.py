#!/usr/bin/env python3
"""运行当前任务目录 INPUT 中选定的绘图或拼图步骤。"""
from pathlib import Path
from contextlib import contextmanager
import json
import subprocess
import sys
import tempfile


SCRIPTS = {
    "plot": Path("plot_efs/plot_omat_comparison.py"),
    "stitch": Path("stitch_images/stitch_images.py"),
}


def _toml_value(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(json.dumps(k, ensure_ascii=False) + " = " + _toml_value(v) for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, (str, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    raise ValueError("绘图参数包含不支持的值。")


def _toml_reader():
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            try:
                from pip._vendor import tomli as tomllib
            except ImportError as exc:
                raise ValueError("读取 INPUT 需要 Python 3.11+，或在 Python 3.10 安装 tomli。") from exc
    return tomllib


@contextmanager
def effective_config(source):
    """Translate a workbench INPUT to the plotter's native TOML in isolated scratch."""
    text = source.read_text(encoding="utf-8-sig")
    tomllib = _toml_reader()
    try:
        legacy = tomllib.loads(text)
    except ValueError:
        legacy = None
    if isinstance(legacy, dict) and any(name in legacy for name in ("run", "plot", "stitch")):
        yield source
        return
    import yaml
    task = yaml.safe_load(text)
    if not isinstance(task, dict) or task.get("skill") != "pipeline":
        yield source
        return
    unknown = set(task) - {"skill", "parameters", "inputs", "output"}
    if unknown:
        raise ValueError("INPUT 不支持的字段：" + ", ".join(sorted(unknown)))
    inputs = task.get("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) - {"models", "images"}:
        raise ValueError("绘图 INPUT 的 inputs 只接受 models 和 images。")
    param = task.get("parameters")
    if "parameters" not in task:
        if set(inputs) != {"models"} or not isinstance(inputs["models"], list) or not inputs["models"]:
            raise ValueError("省略 parameters 时请在 inputs.models 中填写预测文件或结果目录；拼图需要参数文件。")
        param_path = source
        cfg = {"run": {"steps": ["plot"]},
               "plot": {"figures": ["overview", "bars"], "formats": ["png","pdf"], "dpi": 300,
                        "bars": {"source": "predictions", "group_by": "all"}}}
    else:
        if not isinstance(param, str) or not param.strip():
            raise ValueError("parameters 应为绘图参数 TOML 文件路径。")
        param_path = (source.parent / Path(param).expanduser()).resolve()
        print(f"绘图参数文件：{param_path}", flush=True)
        cfg = tomllib.loads(param_path.read_text(encoding="utf-8-sig"))
    def absolute(value, folder):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("绘图文件路径必须是非空字符串。")
        return str((folder / Path(value).expanduser()).resolve())
    plot = cfg.get("plot")
    stitch = cfg.get("stitch")
    original_plot_out = None
    if plot is not None:
        if not isinstance(plot, dict):
            raise ValueError("[plot] 应为参数段。")
        models = inputs.get("models", plot.get("models", []))
        if not isinstance(models, list) or any(not isinstance(x, dict) for x in models):
            raise ValueError("inputs.models 需要填写模型名称与预测文件列表。")
        model_base = source.parent if "models" in inputs else param_path.parent
        if "models" in inputs or "models" in plot:
            translated = []
            for model in models:
                if ("run" in model) == ("file" in model):
                    raise ValueError("每项模型应填写 file 预测文件或 run 结果目录，二选一。")
                key = "run" if "run" in model else "file"
                translated.append({**model, key: absolute(model[key], model_base)})
            plot["models"] = translated
        for key in ("archive_root", "base_run", "ft_run"):
            if plot.get(key):
                plot[key] = absolute(plot[key], param_path.parent)
        if isinstance(plot.get("bars"), dict) and plot["bars"].get("file"):
            plot["bars"]["file"] = absolute(plot["bars"]["file"], param_path.parent)
        original_plot_out = Path(absolute(plot.get("out", "pic"), param_path.parent))
        plot["out"] = absolute(task.get("output", plot.get("out", "pic")),
                               source.parent if "output" in task else param_path.parent)
    elif "models" in inputs:
        raise ValueError("inputs.models 需要参数文件包含 [plot]。")
    if stitch is not None:
        if not isinstance(stitch, dict):
            raise ValueError("[stitch] 应为参数段。")
        images = inputs.get("images", stitch.get("images", []))
        if not isinstance(images, list):
            raise ValueError("inputs.images 需要填写图片路径列表。")
        base = source.parent if "images" in inputs else param_path.parent
        resolved_images = [Path(absolute(image, base)) for image in images]
        if "output" in task and plot is not None and "images" not in inputs:
            resolved_images = [Path(plot["out"]) / image.relative_to(original_plot_out)
                               if image.is_relative_to(original_plot_out) else image for image in resolved_images]
        stitch["images"] = [str(image) for image in resolved_images]
        if stitch.get("output"):
            if "output" in task:
                stitch["output"] = str(Path(absolute(task["output"], source.parent)) / Path(stitch["output"]).name)
            else:
                stitch["output"] = absolute(stitch["output"], param_path.parent)
    elif "images" in inputs:
        raise ValueError("inputs.images 需要参数文件包含 [stitch]。")
    sections = []
    for name, values in cfg.items():
        if not isinstance(values, dict):
            raise ValueError(f"绘图参数 {name} 需要是配置段。")
        sections.append("[" + name + "]\n" + "\n".join(
            json.dumps(k, ensure_ascii=False) + " = " + _toml_value(v) for k, v in values.items()))
    with tempfile.TemporaryDirectory(prefix="skill-plot-") as temp:
        merged = Path(temp) / "INPUT"
        merged.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        yield merged


def selected_steps(path):
    config = _toml_reader().loads(path.read_text(encoding="utf-8-sig"))
    run = config.get("run", {})
    if not isinstance(run, dict) or run.keys() - {"steps"}:
        raise ValueError("[run] 只接受 steps，例如 steps = [\"plot\", \"stitch\"]。")
    steps = run.get("steps", [name for name in SCRIPTS if name in config])
    if (not isinstance(steps, list) or not steps
            or any(not isinstance(s, str) or s not in SCRIPTS for s in steps)
            or len(steps) != len(set(steps))):
        raise ValueError("steps 请填写 [\"plot\"]、[\"stitch\"] 或 [\"plot\", \"stitch\"]。")
    if len(steps) == 2 and steps[0] != "plot":
        raise ValueError("两个步骤一起运行时请先 plot，再 stitch。")
    for step in steps:
        if not isinstance(config.get(step), dict):
            raise ValueError(f"找不到 [{step}] 参数段。")
    return steps


def main():
    if len(sys.argv) != 1:
        sys.exit("请在含 INPUT 的任务目录运行本脚本；所有参数写入 INPUT。")
    path = Path.cwd() / "INPUT"
    if not path.is_file():
        sys.exit(f"找不到 {path}。请把模板 INPUT 复制到任务目录、填写参数，然后在该目录运行。")
    try:
        with effective_config(path) as effective:
            steps = selected_steps(effective)
            package = Path(__file__).resolve().parent
            scripts = [package / SCRIPTS[step] for step in steps]
            for script in scripts:
                if not script.is_file():
                    raise ValueError(f"找不到 {script}。")
            print(f"使用 {path}", flush=True)
            for step, script in zip(steps, scripts):
                print(f"运行 {step}", flush=True)
                result = subprocess.run([sys.executable, str(script), "--config", str(effective)])
                if result.returncode:
                    sys.exit(result.returncode)
    except (ValueError, OSError, ImportError) as exc:
        sys.exit(f"无法读取 {path}：{exc}")


if __name__ == "__main__":
    main()
