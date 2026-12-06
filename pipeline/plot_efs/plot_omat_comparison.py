#!/usr/bin/env python3
"""从已经保存的预测文件绘制能量、力、应力对比图。"""
import argparse
import csv
from dataclasses import replace
from functools import partial
import math
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.text import Text
import numpy as np

from appearance import Appearance
from bar_data import load_table
from bar_metrics import prediction_panels
from bar_figures import bars_figure
from error_distribution import error_distribution
from figures import detail, overview, summary
from load_predictions import load_models
from metrics_tables import export_tables
from prediction_runs import resolve_prediction


PROPERTY_NAMES = ("energy", "forces", "stress")
DEFAULT_FIGURES = ("summary", "detail", "overview", "errors")
FIGURE_TYPES = (*DEFAULT_FIGURES, "bars")
STEMS = {"energy": "01_energy", "forces": "02_forces", "stress": "03_stress"}
STYLE_KEYS = ("width", "height", "colors", "cmap", "point_size", "font_size")
CONFIG_KEYS = {"models", "archive_root", "base_run", "ft_run", "properties", "figures", "formats",
               "language", "text", "dpi", "out", "bars", *STYLE_KEYS}


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def locate_run(parent, record, accepts):
    matches = [p.parent for p in sorted(parent.glob("*/" + record)) if accepts(read_json(p))]
    if len(matches) != 1:
        raise ValueError(f"{parent} 下找到 {len(matches)} 个匹配的正式作业。请用 --base-run 和 "
                         "--ft-run 指定结果目录，或用 --model 名称 文件 指定每份预测。")
    return matches[0]


def archive_pair(root, base_run, ft_run):
    """兼容历史 OMAT 工作目录，核对正式运行、测试输入和缓存的身份。"""
    base = root / base_run if base_run else locate_run(
        root / "test_om/results", "manifest.json",
        lambda row: row.get("status") == "complete" and row.get("coverage") == "FULL_TEST_SET")
    ft = root / ft_run if ft_run else locate_run(
        root / "test_om_mivs/compare_test100/results", "prediction_report.json",
        lambda row: row.get("status") == "complete")
    manifest = read_json(base/"manifest.json")
    frames = manifest["total_test_frames"]
    if (frames <= 0 or manifest["status"] != "complete" or manifest["coverage"] != "FULL_TEST_SET"
            or manifest["successful_frames"] != frames or manifest.get("failed_frames", 0)):
        raise ValueError(f"{base} 没有覆盖完整测试集。")
    dataset = manifest["dataset"]
    source_sha = dataset["sha256"]
    snapshot = base / "test_input_snapshot.xyz"
    local_file = root / "test_om/data" / Path(dataset["file"]).name
    for current in {snapshot, local_file}:
        if current.is_file() and file_hash(current) != source_sha:
            raise ValueError(f"记录中的测试文件和 {current} 的 SHA-256 不一致。")
    inputs = read_json(ft/"manifest.json")["input_files"]
    if not any(p["sha256"] == source_sha for p in inputs):
        raise ValueError("两个作业记录中的测试集不一致。")
    report = read_json(ft/"prediction_report.json")
    outputs = report["outputs"]
    if report["status"] != "complete" or len(outputs) != 1:
        raise ValueError("微调目录应包含一个完成的模型和测试集组合。多个模型请逐个用 --model 指定。")
    prediction = outputs[0]
    if prediction["successful"] != frames or prediction["failed"]:
        raise ValueError("微调结果未覆盖原始模型使用的完整测试集。")
    ft_path = ft/"predictions"/Path(prediction["file"]).name
    if file_hash(ft_path) != prediction["sha256"]:
        raise ValueError(f"预测文件与运行记录中的哈希不一致：{ft_path}")
    base_name = manifest["model"]["name"]
    ft_name = prediction["model_id"]
    labels = ["OMAT" if base_name == "MACE-OMAT-0-medium" else base_name,
              "OMAT–MIVS" if ft_name == "omat0_mivs_N100_efs" else ft_name]
    return labels, [base/"predictions.npz", ft_path], (base, ft, prediction)


def verify_archived_rmse(data, archive):
    base, ft, output = archive
    with (base/"metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = {r["property"]: r for r in csv.DictReader(stream)}
    with (ft/"04_data_tables/metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        tuned = {r["property"]: r for r in csv.DictReader(stream)
                 if r["model"] == output["model_id"] and r["test_subset"] == output["test_id"]}
    for key, prop in data.items():
        rows = (baseline["energy_per_atom" if key == "energy" else key], tuned[key])
        expected = [float(r["RMSE"]) * (160.2176634 if key == "stress" else 1) for r in rows]
        actual = [np.sqrt(np.mean((p - prop.ref)**2)) for p in prop.preds]
        if not np.allclose(expected, actual, rtol=1e-8, atol=1e-12):
            raise ValueError(f"{key} 的逐项预测与运行时保存的 RMSE 不一致。")


def parser_for_cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="例：python plot_omat_comparison.py --model 基础 base.npz "
                                       "--model 微调 tuned.npz --out pic")
    p.add_argument("--config", type=Path, help="指定 INPUT（TOML）或旧版 JSON 配置；默认在任务目录查找 INPUT")
    p.add_argument("--model", nargs=2, action="append", metavar=("名称","文件"), help="每个模型写一次，接受 NPZ 或 CSV")
    p.add_argument("--root", type=Path, help="任务目录；命令行模型路径以它为基准，默认为当前目录")
    p.add_argument("--base-run", type=Path, help="历史 OMAT 模式：原始模型正式作业目录")
    p.add_argument("--ft-run", type=Path, help="历史 OMAT 模式：微调模型正式作业目录")
    p.add_argument("--pipeline", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--properties", nargs="+", choices=PROPERTY_NAMES, help="需要绘制的性质")
    p.add_argument("--figures", nargs="+", choices=FIGURE_TYPES, help="summary 误差、detail 分图、overview 总图、errors 绝对误差累计分布、bars 柱状图")
    p.add_argument("--formats", nargs="+", choices=("png","pdf"), help="为所有选中的图指定输出格式")
    p.add_argument("--language", choices=("zh","en"), help="坐标和图例语言")
    p.add_argument("--text", choices=("minimal","none"), help="minimal 显示读图标签，none 隐藏全部文字及刻度数字")
    p.add_argument("--out", type=Path, help="输出目录，默认在任务目录下的 pic")
    p.add_argument("--dpi", type=int, help="PNG 导出分辨率，默认 600")
    p.add_argument("--colors", nargs="+", metavar="COLOR", help="按模型顺序指定颜色，每个模型一个")
    p.add_argument("--cmap", help="密度图色带，例如 viridis 或 cividis")
    p.add_argument("--width", type=float, help="画布宽度（英寸）；只指定宽度时保持原比例")
    p.add_argument("--height", type=float, help="画布高度（英寸）；只指定高度时保持原比例")
    p.add_argument("--point-size", type=float, help="普通散点面积（pt²），默认 15")
    p.add_argument("--font-size", type=float, help="基础字号（pt），默认 11")
    return p


def choice_list(value, choices, key):
    if not isinstance(value, (tuple, list)) or not value or not all(v in choices for v in value):
        raise ValueError(f"{key} 应为非空列表，可选值为 {', '.join(choices)}。")
    if len(set(value)) != len(value):
        raise ValueError(f"{key} 中出现重复选项。")
    return list(value)


def config_models(models, task=None, run_sources=None):
    if not isinstance(models, list) or not models:
        raise ValueError("models 应至少包含一个模型。")
    entries = []
    for item in models:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError('models 中每项都需要非空的 name。')
        if ("file" in item) == ("run" in item):
            raise ValueError("models 每项应填写一个 file 预测文件或一个 run 结果目录。")
        if "file" in item:
            if "model_id" in item or "test_id" in item:
                raise ValueError("model_id 和 test_id 需要搭配 run 结果目录。")
            entries.append((item["name"], item["file"]))
            continue
        for key in ("model_id", "test_id"):
            if key in item and (not isinstance(item[key], str) or not item[key].strip()):
                raise ValueError(f"models.{key} 需要非空字符串。")
        root = input_path(task or Path.cwd(), item["run"], "models.run")
        cache, source = resolve_prediction(root, model_id=item.get("model_id"), test_id=item.get("test_id"))
        with np.load(cache, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata_json"].item())
            ids = archive["ids"]
            count = source["total"]
            if (not isinstance(meta, dict) or meta.get("model_id") != source["model_id"]
                    or meta.get("test_id") != source["test_id"] or meta.get("status") != "complete"
                    or meta.get("failed") != [] or meta.get("total") != count
                    or ids.shape != (count,) or np.unique(ids).size != count):
                raise ValueError(f"缓存内部标识、覆盖率或状态与报告不一致：{cache}")
        affected = {x["test"] for x in source.pop("exact_overlaps")
                    if x.get("method") == meta.get("method") and x.get("N") == meta.get("N")}
        source.update(name=item["name"], known_exact_overlap=len(affected))
        if affected:
            print(f"{item['name']}：探索性评估，{len(affected)}/{count} 个测试结构与训练或验证集重合。")
        if source["prediction_status"] == "partial" or source["run_status"] == "partial":
            print(f"{item['name']}：批次记录为部分完成，选定模型覆盖 {count}/{count} 个测试结构。")
        if run_sources is not None:
            run_sources.append(source)
        entries.append((item["name"], str(cache)))
    return entries


def setup_fonts(language, labels, text_mode):
    plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False, "savefig.facecolor": "white"})
    if text_mode == "none" or (language == "en" and all(label.isascii() for label in labels)):
        return
    windows_fonts = Path("/mnt/c/Windows/Fonts")
    for name in ("msyh.ttc", "msyhbd.ttc"):
        path = windows_fonts/name
        if path.is_file():
            font_manager.fontManager.addfont(path)
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "PingFang SC"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = [family, "DejaVu Sans"]
        return
    if language == "zh":
        raise ValueError("缺少中文字体。可以使用 --language en 或安装 Noto Sans CJK SC。")


def export(data, labels, options, output, files, style, bar_plot=None, identity_audit=None, run_sources=None):
    output.mkdir(parents=True, exist_ok=True)
    plots = []
    if "summary" in options["figures"]:
        plots.append(("00_rmse", summary, (data,labels)))
    if "detail" in options["figures"]:
        plots.extend((STEMS[k], detail, (k,data,labels)) for k in data)
    if "overview" in options["figures"]:
        plots.append(("04_model_comparison", overview, (data,labels)))
    if "errors" in options["figures"]:
        plots.append(("06_error_distribution", error_distribution, (data, labels)))
    if bar_plot is not None:
        bar_options, panels, bar_style, bar_files = bar_plot
        draw_bars = partial(bars_figure, options=bar_options, text_mode=options["text"])
        plots.append((bar_options["filename"], draw_bars, (panels,)))
    # Render everything first. A drawing error must not overwrite the previous figures.
    with tempfile.TemporaryDirectory(prefix=".plot-", dir=output) as temp:
        stage = Path(temp)
        export_tables(data, labels, stage)
        if identity_audit is not None:
            (stage/"input_identity_audit.json").write_text(
                json.dumps({"status": "passed", "verified_equivalences": identity_audit,
                            "prediction_runs": run_sources or []},
                           ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for stem, draw, arguments in plots:
            layout_language = "en" if options["text"] == "none" else options["language"]
            use_bars = bar_plot is not None and stem == bar_options["filename"]
            fig = draw(*arguments, language=layout_language, style=bar_style if use_bars else style)
            source_files = bar_files if use_bars else files
            try:
                if options["text"] == "none":
                    for obj in fig.findobj(Text):
                        obj.set_visible(False)
                    for axis in fig.axes:
                        if getattr(axis, "_colorbar", None) is not None:
                            axis.set_visible(False)
                        if axis.get_legend() is not None:
                            axis.get_legend().remove()
                    for legend in list(fig.legends):
                        legend.remove()
                formats = options["formats"] or (["png","pdf"] if stem == "04_model_comparison" else ["png"])
                for fmt in formats:
                    key = "Subject" if fmt == "pdf" else "Description"
                    fig.savefig(stage/f"{stem}.{fmt}", dpi=options["dpi"], bbox_inches=None,
                                metadata={key: json.dumps(
                                    [str(p) for p in source_files], ensure_ascii=False)})
            finally:
                plt.close(fig)
        for generated in sorted(stage.iterdir()):
            dest = output/generated.name
            generated.replace(dest)
            print(dest)


def read_plot_config(path):
    if path.name == "INPUT" or path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib
            except ImportError as exc:
                raise ValueError("读取 INPUT 需要 Python 3.11+，或在 Python 3.10 安装 tomli。") from exc
        try:
            config = tomllib.loads(path.read_text(encoding="utf-8-sig")).get("plot")
        except ValueError as exc:
            raise ValueError(f"{path} 的 TOML 语法错误：{exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"{path} 中缺少 [plot] 段。")
    else:
        config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path} 的绘图配置应是一组参数。")
    unknown = config.keys() - CONFIG_KEYS
    if unknown:
        raise ValueError(f"{path} 中有不识别的绘图参数：{', '.join(sorted(unknown))}")
    return config


def input_path(folder, value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 应为非空路径。")
    return (folder / Path(value).expanduser()).resolve()


def default_config(folder):
    for name in ("INPUT", "plot_config.json"):
        if (folder/name).is_file():
            return folder/name
    return None


def validate_bar_options(raw):
    if not isinstance(raw, dict):
        raise ValueError("请把柱状图参数写在 [plot.bars] 中。")
    options = {"source": "predictions", "orientation": "vertical", "show_values": False,
               "show_legend": True, "decimals": 3, "bar_width": .78, "filename": "07_bars", **raw}
    common = {"source", "orientation", "categories", "series", "title", "category_label", "value_label",
              "show_values", "show_legend", "decimals", "bar_width", "colors", "filename"}
    if options["source"] == "predictions":
        allowed = common | {"metric", "group_by"}
    elif options["source"] == "table":
        allowed = common | {"file", "rows", "category_column", "series_column", "value_column", "unit"}
    else:
        raise ValueError('bars.source 应填 "predictions" 或 "table"。')
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f'柱状图输入方式 {options["source"]} 不使用这些参数：{", ".join(sorted(unknown))}')
    if options["orientation"] not in ("vertical", "horizontal"):
        raise ValueError("orientation 应填 vertical 或 horizontal。")
    for key in ("show_values", "show_legend"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} 应为 true 或 false。")
    if type(options["decimals"]) is not int or not 0 <= options["decimals"] <= 12:
        raise ValueError("decimals 应为 0 至 12 之间的整数。")
    width = options["bar_width"]
    if type(width) not in (int, float) or not math.isfinite(width) or not 0 < width <= 1:
        raise ValueError("bar_width 应大于 0 且不大于 1。")
    for key in ("title", "category_label", "value_label", "unit"):
        if key in options and not isinstance(options[key], str):
            raise ValueError(f"{key} 应为字符串。")
    name = options["filename"]
    if (not isinstance(name, str) or not name.strip() or name in (".","..") or
            any(char in name for char in '/\\\\:*?"<>|') or name.lower().endswith((".png",".pdf"))):
        raise ValueError("filename 请填不含路径和扩展名的文件名。")
    if name.casefold() in {"00_rmse", *STEMS.values(), "04_model_comparison", "05_stitched_energy_forces",
                           "06_error_distribution"}:
        raise ValueError("柱状图文件名与其他图重名，请另取 filename。")
    return options


def prediction_inputs(args, config, config_path, task, root, run_sources=None):
    archive = None
    if args.model or "models" in config:
        if {"archive_root", "base_run", "ft_run"} & config.keys():
            raise ValueError("models 与 archive_root/base_run/ft_run 是两种输入方式，请选一种。")
        entries = args.model or config_models(config["models"], task, run_sources)
        labels = [name.strip() for name, _ in entries]
        paths = [input_path(task, filename, "models.file") for _, filename in entries]
    elif config_path:
        if "archive_root" not in config:
            raise ValueError(f"{config_path} 的绘图配置需填写 models 或 archive_root。")
        archive_root = input_path(task, config["archive_root"], "archive_root")
        base_run = input_path(task, config["base_run"], "base_run") if "base_run" in config else None
        ft_run = input_path(task, config["ft_run"], "ft_run") if "ft_run" in config else None
        labels, paths, archive = archive_pair(archive_root, base_run, ft_run)
    else:
        labels, paths, archive = archive_pair(root, args.base_run, args.ft_run)
    if not all(labels) or len(set(labels)) != len(labels):
        raise ValueError("模型名不能为空，每个名称须能区分模型。")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"找不到预测文件 {path}")
    return labels, paths, archive


def run(args):
    root = (args.root or Path.cwd()).expanduser().resolve()
    archive_mode = args.base_run is not None or args.ft_run is not None
    if sum(map(bool, (args.config, args.model, archive_mode))) > 1:
        raise ValueError("--config、--model 和命令行作业目录请任选一种输入方式。")
    config_path = None
    if args.config:
        config_path = args.config.expanduser().resolve()
    elif not args.model and not archive_mode:
        config_path = default_config(root)
        if not config_path and not args.root and not (root/"test_om").is_dir():
            script_dir = Path(__file__).resolve().parent
            for folder in (script_dir, script_dir.parent):
                config_path = default_config(folder)
                if config_path or (folder/"test_om").is_dir():
                    root = folder
                    break

    task = config_path.parent if config_path else root
    config = read_plot_config(config_path) if config_path else {}
    if config_path:
        print(f"绘图参数文件：{config_path}", flush=True)
    elif args.pipeline:
        print("新版绘图工具独立运行；兼容旧命令中的 --pipeline。", file=sys.stderr)

    options = {}
    for name, default, choices in (("properties", PROPERTY_NAMES, PROPERTY_NAMES),
                                   ("figures", DEFAULT_FIGURES, FIGURE_TYPES),
                                   ("formats", None, ("png","pdf"))):
        value = getattr(args, name) or config.get(name, default)
        options[name] = choice_list(value, choices, name) if value is not None else None
    for name, default, choices in (("text","minimal",("minimal","none")),
                                   ("language","zh",("zh","en"))):
        value = getattr(args, name) or config.get(name, default)
        if value not in choices:
            raise ValueError(f"{name} 可选值为 {', '.join(choices)}。")
        options[name] = value
    dpi = args.dpi if args.dpi is not None else config.get("dpi",600)
    if type(dpi) is not int or dpi < 1:
        raise ValueError("dpi 应为正整数。")
    options["dpi"] = dpi
    style_values = {key: getattr(args, key) if getattr(args, key) is not None else config[key]
                    for key in STYLE_KEYS if getattr(args, key) is not None or key in config}
    raw_out = config.get("out", "pic")
    if not isinstance(raw_out,str) or not raw_out.strip():
        raise ValueError("out 应为目录路径。")
    output = (args.out.expanduser() if args.out else task/Path(raw_out).expanduser()).resolve()
    bar_options = validate_bar_options(config.get("bars", {})) if "bars" in options["figures"] else None
    table_mode = bar_options is not None and bar_options["source"] == "table"
    needs_predictions = not table_mode or any(f != "bars" for f in options["figures"])
    data, labels, paths = {}, [], []
    identity_audit = []
    run_sources = []
    if needs_predictions:
        labels, paths, archive = prediction_inputs(args, config, config_path, task, root, run_sources)
        data = load_models(paths, properties=options["properties"], identity_audit=identity_audit)
        if identity_audit:
            print(f"测试集等价核验通过：{len(identity_audit)} 组；原始哈希均保留，审计记录随图表导出。",
                  flush=True)
        if archive:
            verify_archived_rmse(data, archive)
    style = Appearance.for_models(len(labels), **style_values) if needs_predictions else None
    bar_plot = None
    font_labels = list(labels)
    if bar_options is not None:
        if table_mode:
            categories, series, values = load_table(bar_options, task)
            panels = [("", bar_options.get("unit", ""), categories, series, values)]
            table_style = dict(style_values)
            if "colors" in bar_options:
                table_style["colors"] = bar_options["colors"]
            elif needs_predictions:
                # In a mixed run the table can describe unrelated series.
                table_style.pop("colors", None)
            bar_style = Appearance.for_models(len(series), **table_style)
            bar_files = []
            if "file" in bar_options:
                bar_files.append(input_path(task, bar_options["file"], "bars.file"))
        else:
            panels = prediction_panels(data, labels, bar_options, options["language"])
            series = panels[0][3]
            if "colors" in bar_options:
                bar_style = Appearance.for_models(len(series), **{**style_values, "colors": bar_options["colors"]})
            else:
                # Preserve each model's assigned color when the subset/order changes.
                bar_style = replace(style, colors=tuple(style.model_color(labels.index(s)) for s in series))
            bar_files = list(paths)
        if config_path:
            bar_files.append(config_path)
        bar_plot = (bar_options, panels, bar_style, bar_files)
        if style is None:
            style = bar_style
        for title, unit, categories, series, _ in panels:
            font_labels.extend([title, unit, *categories, *series])
        font_labels.extend(bar_options.get(k,"") for k in ("title","value_label","category_label"))
    setup_fonts(options["language"], font_labels, options["text"])
    with plt.rc_context({**style.rc(), "savefig.bbox": None}):
        export(data, labels, options, output, paths, style, bar_plot, identity_audit, run_sources)


def main():
    parser = parser_for_cli()
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.exit(2, f"绘图失败：{exc}\n")


if __name__ == "__main__":
    main()
