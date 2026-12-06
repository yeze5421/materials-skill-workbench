"""Input discovery for confirmed local skill workflows and the pipeline input check."""
import fnmatch
import hashlib
import os
from pathlib import Path

import catalog
from paths import resolve_path


MAX_SCAN = 16000
MAX_MATCHES = 300
MAX_DEPTH = 12
EXTRA_NAMES = {
    "pipeline": ("INPUT", "*.csv", "*.npz", "*.png", "*.jpg", "*.jpeg"),
    "mlip-compare": ("*.model", "*.xyz", "*.extxyz", "nep.txt"),
    "mlip-phonon": ("*.model", "phonopy_params.yaml"),
    "vasp-gpu-batch": ("frames.csv", "INCAR", "KPOINTS", "POTCAR"),
    "mace_Fine-tuning_omat": ("*.model", "*.xyz", "*.extxyz", "*split*.json"),
    "mace-wsl-md": ("POSCAR", "CONTCAR", "*.xyz", "*.extxyz", "*.cif", "*.model"),
    "vasp-to-train": ("POSCAR", "OUTCAR", "vasprun.xml", "OSZICAR"),
}


def field_inputs(skill, params):
    """Expected filename and alternatives for each selectable primary input."""
    if skill == "mace_nep_submit":
        nep = params["method"] == "nep"
        return {"data": (params["data"], ("*.xyz", "*.extxyz")),
                "config": (params["config"] or ("nep.in" if nep else "mace.yaml"),
                           ("*.in",) if nep else ("*.yaml", "*.yml"))}
    if skill == "mlip-phonon":
        return {"config": (params["config"], ("*phonon*.yaml", "*phonon*.yml"))}
    if skill == "vasp-gpu-batch":
        return {"config": (params["config"], ("INPUT",))}
    if "config" in params:
        patterns = ("*.json",) if skill == "mace-wsl-md" else (("INPUT", "*.yaml", "*.yml") if skill == "mlip-compare" else ("*.yaml", "*.yml"))
        return {"config": (params["config"], patterns)}
    return {}


def scoped_path(folder, raw):
    path = resolve_path(raw, base=folder)
    if not path.is_relative_to(folder):
        raise ValueError(f"此计划的输入和直接指定的输出需要位于 {folder} 内。请调整路径或工作目录。")
    return path


def comparison_candidate(path, preferred):
    """Identify comparison YAMLs with arbitrary names without offering training configs."""
    named = path.name == Path(preferred).name or path.stem.lower().startswith("compare")
    try:
        import yaml
    except ImportError:
        return named
    try:
        with path.open("rb") as stream:
            data = stream.read(256 * 1024 + 1)
        if len(data) > 256 * 1024:
            return named
        value = yaml.safe_load(data)
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        return named  # A named but malformed comparison file should reach its own validator.
    if isinstance(value, dict):
        if "skill" in value:
            return value["skill"] == "mlip-compare" and isinstance(value.get("inputs"), dict)
        if isinstance(value.get("model"), str) and isinstance(value.get("test_set"), str):
            return True
        if "reference" in value and "test_sets" not in value and isinstance(value.get("models"), list):
            return False
        if {"test_sets", "models", "conventions"} & value.keys():
            return True
        if "training" in value and ("model" in value or "data" in value):
            return False
    return named


def find_inputs(folder, skill, params, hints):
    fields = field_inputs(skill, params)
    patterns = list(hints) + list(EXTRA_NAMES.get(skill, ()))
    candidates = {key: [] for key in fields}
    exact = {}
    for key, (value, alternatives) in fields.items():
        preferred = scoped_path(folder, value)
        if preferred.is_file() and (skill != "mlip-compare" or comparison_candidate(preferred, value)):
            exact[key] = preferred.relative_to(folder).as_posix()
        patterns.extend((preferred.name, *alternatives))
    matches = []
    scanned = 0
    skipped = False
    stack = [(folder, 0)]
    while stack and scanned < MAX_SCAN and len(matches) < MAX_MATCHES:
        current, depth = stack.pop()
        try:
            scan = os.scandir(current)
        except (PermissionError, FileNotFoundError):
            skipped = True
            continue
        with scan:
            for item in scan:
                scanned += 1
                if scanned > MAX_SCAN or len(matches) >= MAX_MATCHES:
                    skipped = True
                    break
                if item.name.startswith("."):
                    continue
                try:
                    if item.is_dir(follow_symlinks=False):
                        limit = (1 if skill == "vasp-to-train" and params["scope"] != "递归子目录" else MAX_DEPTH)
                        if depth < limit:
                            stack.append((Path(item.path), depth + 1))
                        elif depth >= MAX_DEPTH:
                            skipped = True
                        continue
                    if not any(fnmatch.fnmatchcase(item.name, pat) for pat in patterns):
                        continue
                    path = Path(item.path)
                    if not item.is_file() or not path.resolve().is_relative_to(folder):
                        continue
                except OSError:
                    skipped = True
                    continue
                if (skill == "mlip-compare" and (path.name == "INPUT" or path.suffix.lower() in (".yaml", ".yml"))
                        and not comparison_candidate(path, params["config"])):
                    continue
                rel = path.relative_to(folder).as_posix()
                matches.append(rel)
                for key, (value, alternatives) in fields.items():
                    if (item.name == Path(value).name or
                            any(fnmatch.fnmatchcase(item.name, pat) for pat in alternatives)):
                        candidates[key].append(rel)
    for key, rel in exact.items():
        if rel not in candidates[key]:
            candidates[key].append(rel)
        if rel not in matches:
            matches.append(rel)
    return (sorted(matches), {key: sorted(values) for key, values in candidates.items()},
            bool(skipped or stack))


def choose_inputs(folder, skill, params, candidates, choices):
    if not isinstance(choices, dict) or choices.keys() - candidates.keys():
        raise ValueError("请选择本次查找所得的输入文件。")
    result = dict(params)
    for key, (value, _) in field_inputs(skill, params).items():
        path = scoped_path(folder, value)
        options = candidates[key]
        if key in choices:
            if choices[key] not in options:
                raise ValueError(f"所选 {key} 不在本次查找结果中。")
            path = scoped_path(folder, choices[key])
        elif not path.is_file():
            if len(options) != 1:
                if not options:
                    raise ValueError(f"缺少 {key} 输入 {value}。请补齐该文件后重试，或修改指令重新查找。")
                raise ValueError(f"{key} 有多个候选文件，请选择其中一个再确认检验。")
            path = scoped_path(folder, options[0])
        if not path.is_file():
            raise ValueError(f"输入已移动或不存在：{path}")
        if skill == "mlip-compare" and not comparison_candidate(path, value):
            raise ValueError(f"{path.name} 不是模型比较配置。请在含 compare.yaml 的预测目录新建计划，或选择其他比较配置。")
        result[key] = path.relative_to(folder).as_posix()
    return result


def fingerprints(folder, skill, params):
    inputs = [value for value, _ in field_inputs(skill, params).values()]
    if skill == "pipeline":
        inputs.append("INPUT")
    if skill == "vasp-to-train" and (Path(folder) / "INPUT").is_file() and catalog._unified_config(Path(folder) / "INPUT", skill):
        inputs.append("INPUT")
    result = {}
    if skill not in catalog.TOOLS:
        row = catalog.find_skill(skill)
        if not row or not row.get("custom") or row["kind"] != "runnable":
            raise ValueError("已登记的运行入口不可用，请检查 Skill 目录。")
        entry = scoped_path(Path(row["path"]), row["entry"])
        info = entry.stat()
        result["entry"] = [str(entry), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]
    for value in inputs:
        path = scoped_path(folder, value)
        if not path.is_file():
            if skill == "pipeline":
                raise ValueError(f"绘图入口读取工作目录根部的 INPUT。请在 {folder} 补齐 INPUT 后重试，或选择已找到的 INPUT 所在文件夹重新生成计划。")
            raise ValueError(f"找不到已选输入文件 {path}。")
        info = path.stat()
        result[value] = [str(path), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]
    config = params.get("config")
    candidate = Path(folder) / config if config else Path(folder) / "INPUT"
    if candidate.is_file():
        try:
            import yaml
            task = yaml.safe_load(candidate.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, yaml.YAMLError):
            task = None
        if (isinstance(task, dict) and task.get("skill") == skill and isinstance(task.get("inputs"), dict)
                and (skill in ("mlip-compare", "pipeline") or isinstance(task.get("parameters"), str))):
            if "parameters" in task:
                parameter = resolve_path(task["parameters"], base=candidate.parent)
                if not parameter.is_file():
                    raise ValueError(f"找不到参数文件：{parameter}")
                result["parameter_file"] = [str(parameter), hashlib.sha256(parameter.read_bytes()).hexdigest()]
            for key, value in task["inputs"].items():
                if isinstance(value, str):
                    path = resolve_path(value, base=candidate.parent)
                    if key == "source" and skill == "vasp-to-train" and path.is_dir():
                        records = []
                        for directory, children, files in os.walk(path, followlinks=False):
                            children.sort()
                            for name in sorted(files):
                                if name in ("POSCAR", "OUTCAR", "vasprun.xml", "OSZICAR"):
                                    entry = Path(directory) / name
                                    info = entry.stat()
                                    records.append([str(entry), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size])
                                    if len(records) > MAX_SCAN:
                                        raise ValueError("VASP 数据目录过大，无法记录所有输入文件。")
                        result["input_source"] = [str(path), records]
                        continue
                    if not path.is_file():
                        raise ValueError(f"找不到输入文件 {key}：{path}")
                    info = path.stat()
                    result["input_" + key] = [str(path), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]
                elif key in ("models", "images") and isinstance(value, list):
                    for index, row in enumerate(value):
                        if skill == "pipeline" and key == "models" and isinstance(row, dict) and "run" in row:
                            from plot_inputs import selected_cache
                            evidence = selected_cache(candidate.parent, row)
                            manifest = Path(evidence["run"]) / "manifest.json"
                            result[f"input_{key}_{index}"] = [
                                str(manifest), hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                evidence["model_id"], evidence["test_id"], evidence["file"], evidence["sha256"],
                            ]
                            continue
                        raw = row.get("file") if key == "models" and isinstance(row, dict) else row
                        if not isinstance(raw, str):
                            raise ValueError(f"inputs.{key} 第 {index + 1} 项路径无效。")
                        path = resolve_path(raw, base=candidate.parent)
                        if not path.is_file():
                            if key == "images":
                                result[f"input_{key}_{index}"] = [str(path), "尚待绘图生成"]
                                continue
                            raise ValueError(f"找不到输入文件 {key}：{path}")
                        info = path.stat()
                        result[f"input_{key}_{index}"] = [str(path), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]
    return result


def check_compare_bindings(folder, filename, requested):
    """Verify a selected YAML matches the literal sources approved for this comparison."""
    from compare_context import _native
    path = scoped_path(folder, filename)
    # Use the same duplicate-key checks and config-relative paths as the native runner.
    values = _native()[0].load_config(path, check_paths=False)
    for key, section, field in (("model", "models", "file"), ("test", "test_sets", "path")):
        if requested.get(key):
            expected = str(resolve_path(requested[key], base=folder))
            actual = list(dict.fromkeys(row[field] for row in values[section]))
            if actual != [expected]:
                label = "模型" if key == "model" else "测试集"
                raise ValueError(f"{path.name} 的{label}与指令不一致。需要 {expected}；配置列出 "
                                 f"{'、'.join(actual)[:1200]}。请选用或修正配置后重新检验。")
    for field in ("energy_key", "forces_key", "stress_key"):
        if requested.get(field) and values["conventions"].get(field) != requested[field]:
            raise ValueError(f"配置的 {field} 应为 {requested[field]}，当前为 "
                             f"{values['conventions'].get(field)}。请核对配置后重新检验。")


def check_plot_inputs(script, source):
    """Reuse the plotter's input readers; return products eligible for a later stitch."""
    import runpy
    import sys
    sys.path.insert(0, str(script.parent))
    try:
        plotter = runpy.run_path(str(script))
    finally:
        sys.path.pop(0)
    cfg = plotter["read_plot_config"](source)
    choices = plotter["choice_list"]
    figures = choices(cfg.get("figures", plotter["DEFAULT_FIGURES"]), plotter["FIGURE_TYPES"], "figures")
    props = choices(cfg.get("properties", plotter["PROPERTY_NAMES"]), plotter["PROPERTY_NAMES"], "properties")
    formats = choices(cfg["formats"], ("png", "pdf"), "formats") if "formats" in cfg else None
    folder = source.parent
    bars = plotter["validate_bar_options"](cfg.get("bars", {})) if "bars" in figures else {}
    table = bars.get("source") == "table"
    if table:
        plotter["load_table"](bars, folder)
    if not table or any(name != "bars" for name in figures):
        args = plotter["parser_for_cli"]().parse_args(["--config", str(source)])
        plotter["prediction_inputs"](args, cfg, source, folder, folder)
    stems = []
    for name, stem in (("summary", "00_rmse"), ("overview", "04_model_comparison"), ("errors", "06_error_distribution")):
        if name in figures:
            stems.append(stem)
    if "detail" in figures:
        stems.extend(plotter["STEMS"][prop] for prop in props)
    if bars:
        stems.append(bars["filename"])
    output = plotter["input_path"](folder, cfg.get("out", "pic"), "out")
    return {(output / f"{stem}.{fmt}").resolve() for stem in stems
            for fmt in (formats or (("png", "pdf") if stem == "04_model_comparison" else ("png",)))}


def check_pipeline():
    """Use the installed tools' own configuration parsers without rendering images."""
    import runpy
    folder = Path.cwd()
    source = folder / "INPUT"
    library = catalog.ROOT / "pipeline"
    runner = runpy.run_path(str(library / "run_figures.py"))
    with runner["effective_config"](source) as effective:
        steps = runner["selected_steps"](effective)
        products = set()
        for step in steps:
            script = library / runner["SCRIPTS"][step]
            if not script.is_file():
                raise ValueError(f"缺少脚本 {script}")
            if step == "plot":
                products = check_plot_inputs(script, effective)
            else:
                parser = runpy.run_path(str(script))["config_arguments"]
                arguments = parser(effective)
                for raw in arguments[:arguments.index("--output")]:
                    path = Path(raw).resolve()
                    if path.is_file():
                        continue
                    if path in products:
                        print(f"等待绘图步骤生成拼图输入：{path}")
                    else:
                        raise ValueError(f"找不到待拼接图片 {path}")
        print(f"INPUT 已解析；已核对步骤 {', '.join(steps)} 和所需输入路径。")


if __name__ == "__main__":
    try:
        check_pipeline()
    except (OSError, TypeError, KeyError, ValueError, ImportError) as error:
        raise SystemExit(str(error))

