"""Discover the skill folders and build WSL commands for their existing entry points."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import skill_registry

from jobs import child_env
from paths import local_path, resolve_path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = sys.executable


def field(key, label, default="", options=None):
    spec = {"key": key, "label": label, "default": default, "type": "text"}
    if options is not None:
        spec.update(type="select", options=list(options))
    return spec


def action(key, name, *fields):
    return {"id": key, "name": name, "fields": list(fields)}

CUSTOM_RUN = action("run", "运行脚本", field("args", "脚本参数（可留空，含空格的参数用引号括起）"))

MD_CONFIG = field("config", "模拟配置 JSON", "config.json")
FT_CONFIG = field("config", "微调配置 YAML", "config.yaml")
COMPARE_CONFIG = field("config", "预测任务配置（INPUT 或 YAML）", "compare.yaml")
PHONON_CONFIG = field("config", "声子谱任务配置 YAML", "phonon.yaml")
VASP_BATCH_CONFIG = field("config", "VASP 批次配置", "INPUT")
MD_DEVICE = field("device", "计算设备", "配置文件指定", ["配置文件指定", "cpu", "cuda"])
VASP_FIELDS = (
    field("scope", "搜索计算目录", "本目录及直属子目录", ["本目录及直属子目录", "递归子目录"]),
    field("energy", "参考能量", "free", ["free", "sigma0"]),
    field("output", "输出 XYZ 文件名（同时决定核对表名称）", "train.xyz"),
)
TRAIN_FIELDS = (
    field("method", "训练方法", "mace", ["mace", "nep", "mace_mp0"]),
    field("data", "训练数据", "train.xyz"),
    field("config", "参数文件（留空使用 mace.yaml 或 nep.in）"),
    field("size", "结构数（all 或至少 2 的整数）", "all"),
)
TRAIN_OUTPUT = field("output", "新结果目录（留空使用原程序默认名称）")

# skill ID -> (display name, task inputs, original executable script, exposed operations)
TOOLS = {
    "pipeline": (
        "绘图与拼图", "读取任务目录中的 INPUT，按照 [run] 执行 [plot]、[stitch] 中选定的步骤。",
        "run_figures.py", [action("run", "按 INPUT 绘图或拼图"), action("check", "检验绘图与拼图输入")]),
    "mlip-compare": (
        "模型测试与误差比较", "选择模型权重和参考测试集，预测能量、力、应力并生成误差表。",
        "scripts/run_compare_job.py", [
            action("check", "预览配置与路径", COMPARE_CONFIG),
            action("execute", "预测并计算误差", COMPARE_CONFIG,
                   field("plots", "同时生成图表", "否", ["否", "是"]),
                   field("approval_run", "上次验证报告所在的运行目录（可选）"),
                   field("overlap_pair", "同意保留重合的测试集 ID:训练方法 ID（仅供探索）"))]),
    "mlip-phonon": (
        "声子谱与 DFT 对照", "读取 Phonopy 位移和 DFT 参考数据，比较各 MACE 模型的声子色散与频率误差。",
        "scripts/run_phonon.py", [
            action("execute", "计算并比较声子谱", PHONON_CONFIG),
            action("check", "核对声子参考数据和模型", PHONON_CONFIG)]),
    "mace-wsl-md": (
        "MACE 模拟", "config.json 指定结构、模型和操作，可做单点计算、固定晶胞弛豫或分子动力学。",
        "scripts/run_mace.py", [
            action("check", "核对配置与结构", MD_CONFIG, MD_DEVICE),
            action("run", "运行配置中的模拟", MD_CONFIG, MD_DEVICE)]),
    "vasp-gpu-batch": (
        "VASP 单卡批量单点", "按清单逐帧计算能量、力和应力，续算时跳过已核验完成的帧。",
        "scripts/run_batch.py", [
            action("run", "开始或继续逐帧计算", VASP_BATCH_CONFIG),
            action("check", "核对结构清单与 VASP 输入", VASP_BATCH_CONFIG)]),
    "vasp-to-train": (
        "VASP 数据转换", "选择 VASP 计算目录或其父目录。每个算例需要 POSCAR 与 OUTCAR，使用 vasprun.xml 时还需 OSZICAR。",
        "scripts/vasp_to_train.py", [
            action("check", "核对计算并写 CSV", *VASP_FIELDS),
            action("convert", "生成训练数据与核对表", *VASP_FIELDS)]),
    "mace_Fine-tuning_omat": (
        "MACE 模型微调", "config.yaml 指向可信基础模型、训练与验证结构及划分记录。微调结果写入配置的输出目录。",
        "mace_finetune_template/train.py", [
            action("check", "核对微调输入", FT_CONFIG),
            action("train", "开始微调", FT_CONFIG)]),
    "mace_nep_submit": (
        "MACE 与 NEP 训练", "train.xyz 提供结构。MACE 使用 mace.yaml，NEP 使用 nep.in。选择 mace_mp0 时需配置基础模型。",
        "mlip_scripts/external_launcher.py", [
            action("check", "核对训练参数与数据", *TRAIN_FIELDS),
            action("prepare", "准备训练目录", *TRAIN_FIELDS, TRAIN_OUTPUT),
            action("train", "在本机运行训练", *TRAIN_FIELDS, TRAIN_OUTPUT)]),
}

REFERENCES = {
    "model": ("模型与预测结果", "保存模型文件和分类后的预测结果。"),
    "omat_mace": ("OMAT 旧目录", "原 OMAT 工具位置，现用微调工具在 mace_Fine-tuning_omat。"),
    "mlip_merged100_20261101T051145Z": ("merged100 历史比较", "保存该批次测试的指标表、图片和运行记录。"),
}


def _skill_info(folder):
    """Read the first front-matter name/description from a newly discovered SKILL.md."""
    info = {}
    with (folder / "SKILL.md").open("rb") as stream:
        lines = stream.read(16384).decode("utf-8-sig", "replace").splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            key, sep, value = line.partition(":")
            if sep and key in {"name", "description"}:
                info[key] = value.strip().strip("'\"")
    return info.get("name") or folder.name, info.get("description") or "查看目录内的 SKILL.md 和使用说明。"


def _registered_info(record):
    folder, entry = Path(record["path"]), record["entry"]
    name, description = folder.name, ""
    guide, actions = "", []
    try:
        guide = skill_registry.guide_name(folder)
        if guide == "SKILL.md":
            name, description = _skill_info(folder)
        if entry:
            skill_registry.entry_file(folder, entry)
            actions = [CUSTOM_RUN]
            description = description or f"在所选工作目录运行 {entry}。"
        elif guide:
            description = description or f"打开目录中的 {guide} 查看使用说明。"
        else:
            description = "原目录或说明文件已移动，请核对路径。"
    except (OSError, ValueError, RuntimeError) as exc:
        description = str(exc)
    return {**record, "name": record["name"] or name or str(folder), "description": description,
            "custom": True, "guide": guide, "actions": actions, "kind": "runnable" if actions else "reference"}


def add_skill(data):
    folder = local_path(data.get("path"))
    entry = data.get("entry", "")
    if folder.parent == ROOT and folder.name in TOOLS:
        builtin = TOOLS[folder.name][2]
        if entry and skill_registry.entry_file(folder, entry) == (folder / builtin).resolve():
            raise ValueError(f"这个运行入口已在 Skill 库中：{TOOLS[folder.name][0]}。")
    return _registered_info(skill_registry.register(folder, entry, data.get("name", "")))


def catalog():
    result = []
    registered = skill_registry.records()
    registered_folders = {row["path"] for row in registered}
    for folder in sorted(ROOT.iterdir(), key=lambda p: p.name.casefold()):
        key = folder.name
        if key.startswith(".") or key == "project" or not folder.is_dir():
            continue
        if key in TOOLS:
            name, description, script, actions = TOOLS[key]
            if not (folder / script).is_file():
                actions = []
                description += f" 当前目录缺少入口 {script}。"
        elif key in REFERENCES:
            name, description = REFERENCES[key]
            actions = []
        elif (folder / "SKILL.md").is_file():
            if str(folder.resolve()) in registered_folders:
                continue
            name, description = _skill_info(folder)
            actions = []
        else:
            continue
        result.append({"id": key, "name": name, "description": description, "path": str(folder),
                       "kind": "runnable" if actions else "reference", "actions": actions})
    result.extend(_registered_info(row) for row in registered)
    return result


def find_skill(skill_id):
    return next((row for row in catalog() if row["id"] == skill_id), None)


def _task_path(folder, value):
    return resolve_path(value, base=folder)


def _task_file(folder, value):
    path = _task_path(folder, value)
    if not path.is_file():
        raise ValueError(f"找不到任务输入文件 {path}。请核对任务目录和参数。")
    return str(path)


def _params(spec, params):
    if not isinstance(params, dict):
        raise ValueError("操作参数需要是对象。")
    fields = {f["key"]: f for f in spec["fields"]}
    unknown = params.keys() - fields.keys()
    if unknown:
        raise ValueError(f"未识别的参数：{', '.join(sorted(unknown))}")
    result = {}
    for key, f in fields.items():
        value = params.get(key, f["default"])
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"{f['label']} 需要填写文本。")
        value = value.strip()
        if f["type"] == "select" and value not in f["options"]:
            raise ValueError(f"{f['label']} 请选择：{', '.join(f['options'])}")
        result[key] = value
    return result


def _has_vasp_inputs(folder, recursive):
    names = {"POSCAR", "OUTCAR", "vasprun.xml"}
    for directory, children, files in os.walk(folder, followlinks=False):
        if names.intersection(files):
            return True
        if not recursive and Path(directory) != folder:
            children.clear()
    return False


def _python():
    python = Path(os.environ.get("SKILL_PROJECT_PYTHON") or DEFAULT_PYTHON).expanduser()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"找不到可执行的 Python：{python}，请设置 SKILL_PROJECT_PYTHON 为解释器绝对路径。")
    return str(python)


def _compare_command(python, script, folder, action_id, options):
    selected = options["config"]
    if (selected == "compare.yaml" and not (folder / selected).exists()
            and _unified_config(folder / "INPUT", "mlip-compare")):
        selected = "INPUT"
    config = _task_file(folder, selected)
    from compare_context import task_config
    config = str(task_config(config))
    wrapper = [python, "-u", str(script), "--config", config]
    pair, report = options.get("overlap_pair", ""), options.get("approval_run", "")
    plots = options.get("plots") == "是"
    if not (pair or report):
        return [*wrapper, "--" + action_id, *(["--plots"] if plots else [])]
    if not report or pair.count(":") != 1 or not all(pair.split(":")):
        raise ValueError("保留已知重合需要填写验证报告目录及对应的 测试集ID:训练方法ID。")
    source = resolve_path(report, base=Path(config).parent)
    if not source.is_dir():
        raise ValueError(f"找不到上次验证的运行目录：{source}")
    native = [python, "-u", str(script.with_name("mlip_compare.py")), "all",
              "--config", config, "--allow-known-overlap", pair, "--approve-overlap-from", str(source)]
    if not plots:
        native.append("--no-plots")
    # Keep the one-job wrapper's configuration requirements. The native preview also
    # verifies the prior manifest, artifact hashes and the named overlap pair.
    env = child_env({"PYTHONDONTWRITEBYTECODE": "1"})
    for check in ([*wrapper, "--check"], [*native, "--dry-run"]):
        result = subprocess.run(check, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
        if result.returncode:
            raise ValueError("比较配置或重合记录检查失败：" + result.stderr.strip()[-3000:])
    return [*native, "--execute"]


def _unified_config(path, skill):
    import yaml
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            data = yaml.safe_load(stream)
    except (OSError, UnicodeError, yaml.YAMLError):
        return False
    return (isinstance(data, dict) and data.get("skill") == skill
            and isinstance(data.get("inputs"), dict)
            and (isinstance(data.get("parameters"), str)
                 or ("parameters" not in data and skill in {"mlip-compare", "pipeline"})))


def build(skill_id, action_id, folder, params):
    """Return a foreground argv and its environment overrides; caller sets cwd=folder."""
    folder = local_path(folder)
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    if skill_id not in TOOLS:
        record = skill_registry.get(skill_id)
        if not record or not record["entry"] or action_id != CUSTOM_RUN["id"]:
            raise ValueError("该操作没有已登记的可运行脚本。")
        script = skill_registry.entry_file(Path(record["path"]), record["entry"])
        options = _params(CUSTOM_RUN, params)
        try:
            args = shlex.split(options["args"])
        except ValueError as exc:
            raise ValueError("脚本参数的引号或转义不完整，请核对后重试。") from exc
        prefix = [_python(), "-u"] if script.suffix.lower() == ".py" else ["/bin/bash"]
        return [*prefix, str(script), *args], env
    _, _, script, actions = TOOLS[skill_id]
    spec = next((a for a in actions if a["id"] == action_id), None)
    if spec is None:
        raise ValueError(f"{skill_id} 没有操作 {action_id}。")
    script = ROOT / skill_id / script
    if not script.is_file():
        raise ValueError(f"工具入口不存在：{script}")
    python = _python()
    options = _params(spec, params)
    argv = [str(python), "-u", str(script)]
    if skill_id == "pipeline":
        _task_file(folder, "INPUT")
        if action_id == "check":
            argv = [str(python), "-B", "-u", str(Path(__file__).with_name("guided_checks.py"))]
    elif skill_id == "mlip-compare":
        argv = _compare_command(python, script, folder, action_id, options)
    elif skill_id == "mlip-phonon":
        argv.extend(["--config", _task_file(folder, options["config"]), "--" + action_id])
    elif skill_id == "vasp-gpu-batch":
        argv.extend([action_id, "--config", _task_file(folder, options["config"])])
    elif skill_id == "mace-wsl-md":
        config_path = _task_file(folder, options["config"])
        if _unified_config(config_path, skill_id):
            argv = [str(python), "-u", str(Path(__file__).with_name("unified_runner.py")), "--skill", skill_id]
        argv.extend(["--config", config_path])
        if options["device"] in ("cpu", "cuda"):
            argv.extend(["--device", options["device"]])
        if action_id == "check":
            argv.append("--check")
    elif skill_id == "mace_Fine-tuning_omat":
        config_path = _task_file(folder, options["config"])
        if _unified_config(config_path, skill_id):
            argv = [str(python), "-u", str(Path(__file__).with_name("unified_runner.py")), "--skill", skill_id]
        argv.extend(["--config", config_path,
                     "--check" if action_id == "check" else "--execute"])
    elif skill_id == "vasp-to-train":
        unified_input = folder / "INPUT"
        if unified_input.is_file() and _unified_config(unified_input, skill_id):
            command = [str(python), "-u", str(Path(__file__).with_name("unified_runner.py")),
                       "--skill", skill_id, "--config", str(unified_input)]
            command.append("--check" if action_id == "check" else "--execute")
            return command, env
        recursive = options["scope"] == "递归子目录"
        output = _task_path(folder, options["output"])
        if output.suffix.lower() not in (".xyz", ".extxyz"):
            raise ValueError("VASP 转换的输出文件请使用 .xyz 或 .extxyz 后缀。")
        if not _has_vasp_inputs(folder, recursive):
            raise ValueError("在所选范围找不到 POSCAR、OUTCAR 或 vasprun.xml。多层目录可选择递归搜索。")
        argv.extend(["--root", str(folder), "--energy", options["energy"], "--output", str(output)])
        if recursive:
            argv.append("--recursive")
        if action_id == "check":
            argv.append("--check-only")
    elif skill_id == "mace_nep_submit":
        config_path = _task_file(folder, options["config"]) if options["config"] else None
        if config_path and _unified_config(config_path, skill_id):
            command = [str(python), "-u", str(Path(__file__).with_name("unified_runner.py")),
                       "--skill", skill_id, "--config", config_path]
            if action_id == "check":
                command.append("--check")
            elif action_id == "prepare":
                command.append("--prepare-only")
            else:
                command.append("--execute")
            return command, env
        method, size = options["method"], options["size"].lower()
        number = size.removeprefix("n")
        if size != "all" and (not number.isascii() or not number.isdecimal() or int(number) < 2):
            raise ValueError("结构数请填 all 或不小于 2 的整数。")
        is_nep = method == "nep"
        config = options["config"] or ("nep.in" if is_nep else "mace.yaml")
        argv.extend([method, size])
        if options.get("output"):
            output = _task_path(folder, options["output"])
            if output.exists():
                raise ValueError(f"结果目录已存在，请填写新的目录名：{output}")
            argv.append(str(output))
        argv.extend(["--input", _task_file(folder, options["data"]),
                     "--nep-template" if is_nep else "--mace-template", _task_file(folder, config)])
        if action_id == "check":
            argv.append("--check")
        elif action_id == "prepare":
            argv.append("--prepare-only")
    return argv, env
