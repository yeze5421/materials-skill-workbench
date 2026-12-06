"""Run existing MD and fine-tuning entries from a two-file workbench task."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = {
    "mace-wsl-md": ROOT / "mace-wsl-md/scripts/run_mace.py",
    "mace_Fine-tuning_omat": ROOT / "mace_Fine-tuning_omat/mace_finetune_template/train.py",
    "mace_nep_submit": ROOT / "mace_nep_submit/mlip_scripts/external_launcher.py",
    "vasp-to-train": ROOT / "vasp-to-train/scripts/vasp_to_train.py",
}


def absolute(raw, base):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("路径必须是非空文字。")
    path = Path(raw).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def read_task(path, skill):
    path = Path(path).resolve()
    input_bytes = path.read_bytes()
    task = yaml.safe_load(input_bytes.decode("utf-8-sig"))
    if not isinstance(task, dict) or task.get("skill") != skill:
        raise ValueError(f"INPUT 的 skill 应为 {skill}。")
    unknown = set(task) - {"skill", "parameters", "inputs", "output"}
    if unknown:
        raise ValueError("INPUT 不认识以下字段：" + ", ".join(sorted(unknown)))
    inputs = task.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("INPUT 需要 inputs 文件路径列表。")
    parameter = Path(absolute(task.get("parameters"), path.parent))
    if not parameter.is_file():
        raise ValueError(f"找不到参数文件：{parameter}")
    return path, task, parameter, inputs, input_bytes


def prepare(path, skill):
    path, task, parameter, inputs, input_bytes = read_task(path, skill)
    parameter_bytes = parameter.read_bytes()
    if len(parameter_bytes) > 1024 * 1024:
        raise ValueError("参数文件超过 1 MiB。")
    text = parameter_bytes.decode("utf-8-sig")
    config = json.loads(text) if skill == "mace-wsl-md" else yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("参数文件应为对象。")
    if skill == "mace-wsl-md":
        unknown = set(inputs) - {"structure", "model", "restart"}
        if unknown:
            raise ValueError("模拟 INPUT 不支持：" + ", ".join(sorted(unknown)))
        for section, key in (("structure", "file"), ("model", "path"), ("run", "restart"),
                             ("runtime", "output_root"), ("runtime", "gpu_lock_file")):
            if isinstance(config.get(section), dict) and config[section].get(key):
                config[section][key] = absolute(config[section][key], parameter.parent)
        config.setdefault("runtime", {}).setdefault("output_root", absolute("runs", parameter.parent))
        for source, section, key in (("structure", "structure", "file"), ("model", "model", "path"),
                                      ("restart", "run", "restart")):
            if source in inputs:
                config.setdefault(section, {})[key] = absolute(inputs[source], path.parent)
        if "model" in inputs:
            config.setdefault("model", {})["family"] = "local"
        if task.get("output"):
            config.setdefault("runtime", {})["output_root"] = absolute(task["output"], path.parent)
        suffix, contents = ".json", json.dumps(config, ensure_ascii=False, indent=2)
    else:
        unknown = set(inputs) - {"model", "pool", "train", "valid", "frame_map"}
        if unknown:
            raise ValueError("微调 INPUT 不支持：" + ", ".join(sorted(unknown)))
        config["output_root"] = absolute(config.get("output_root", "runs"), parameter.parent)
        for section, keys in (("model", ("file",)), ("data", ("pool", "train", "valid", "frame_map")),
                              ("runtime", ("gpu_lock",))):
            if isinstance(config.get(section), dict):
                for key in keys:
                    if config[section].get(key):
                        config[section][key] = absolute(config[section][key], parameter.parent)
        if "model" in inputs:
            config.setdefault("model", {})["file"] = absolute(inputs["model"], path.parent)
        for key in ("pool", "train", "valid", "frame_map"):
            if key in inputs:
                config.setdefault("data", {})[key] = absolute(inputs[key], path.parent)
        if task.get("output"):
            config["output_root"] = absolute(task["output"], path.parent)
        suffix, contents = ".yaml", yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    output_root = config.get("runtime", {}).get("output_root") if skill == "mace-wsl-md" else config.get("output_root")
    return path, parameter, input_bytes, parameter_bytes, suffix, contents, Path(output_root)


def retain_snapshot(path, parameter, original, parameter_bytes, suffix, contents, output_root):
    payload = contents.encode("utf-8")
    digest = hashlib.sha256(original + b"\0" + parameter_bytes + b"\0" + payload).hexdigest()
    folder = output_root / ".workbench_inputs" / digest
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("INPUT", original), ("parameters" + parameter.suffix, parameter_bytes),
                       ("effective" + suffix, payload)):
        target = folder / name
        try:
            with target.open("xb") as stream:
                stream.write(data)
        except FileExistsError:
            if not target.is_file() or target.read_bytes() != data:
                raise ValueError(f"快照文件冲突，请核对：{target}")
    return folder / ("effective" + suffix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", required=True, choices=sorted(SCRIPTS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    try:
        if args.skill in ("mace_nep_submit", "vasp-to-train"):
            return run_direct(args)
        path, parameter, input_bytes, original, suffix, contents, output_root = prepare(args.config, args.skill)
        print(f"任务 INPUT: {path}\n参数文件: {parameter}\n参数 SHA-256: {hashlib.sha256(original).hexdigest()}", flush=True)
        with tempfile.TemporaryDirectory(prefix="skill-workbench-input-") as temporary:
            if args.check:
                effective = Path(temporary) / ("effective" + suffix)
                effective.write_text(contents, encoding="utf-8")
            else:
                effective = retain_snapshot(path, parameter, input_bytes, original, suffix, contents, output_root)
                print(f"任务与参数快照：{effective.parent}", flush=True)
            command = [sys.executable, "-u", str(SCRIPTS[args.skill]), "--config", str(effective)]
            if args.skill == "mace-wsl-md":
                if args.check:
                    command.append("--check")
                if args.device:
                    command.extend(["--device", args.device])
            else:
                command.append("--check" if args.check else "--execute")
            return subprocess.run(command).returncode
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        print(f"任务配置错误：{exc}", file=sys.stderr)
        return 2


def run_direct(args):
    path, task, parameter, inputs, input_bytes = read_task(args.config, args.skill)
    raw = parameter.read_bytes()
    if len(raw) > 1024 * 1024:
        raise ValueError("参数文件超过 1 MiB。")
    print(f"任务 INPUT: {path}\n参数文件: {parameter}\n参数 SHA-256: {hashlib.sha256(raw).hexdigest()}", flush=True)
    if args.skill == "mace_nep_submit":
        if set(inputs) != {"data"}:
            raise ValueError("训练 INPUT 请在 inputs.data 填写训练数据路径。")
        data = absolute(inputs["data"], path.parent)
        if not Path(data).is_file():
            raise ValueError(f"找不到训练数据：{data}")
        if parameter.suffix.lower() == ".in":
            method = "nep"
        elif parameter.suffix.lower() in (".yaml", ".yml"):
            params = yaml.safe_load(raw)
            if not isinstance(params, dict):
                raise ValueError("MACE 训练参数需要 YAML 对象。")
            method = "mace_mp0" if params.get("foundation_model") else "mace"
        else:
            raise ValueError("训练参数文件请使用 MACE 的 .yaml 或 NEP 的 .in。")
        command = [sys.executable, "-u", str(SCRIPTS[args.skill]), method, "all"]
        used_parameter = parameter
        if not args.check:
            root = Path(absolute(task["output"], path.parent)).parent if task.get("output") else path.parent
            contents = raw.decode("utf-8-sig")
            if method == "mace_mp0":
                params["foundation_model"] = absolute(params["foundation_model"], parameter.parent)
                contents = yaml.safe_dump(params, allow_unicode=True, sort_keys=False)
            snapshot = retain_snapshot(path, parameter, input_bytes, raw, parameter.suffix, contents, root)
            used_parameter = snapshot
            print(f"任务与参数快照：{snapshot.parent}", flush=True)
        if task.get("output"):
            command.append(absolute(task["output"], path.parent))
        command += ["--input", data, "--nep-template" if method == "nep" else "--mace-template", str(used_parameter)]
        if args.check:
            command.append("--check")
        elif args.prepare_only:
            command.append("--prepare-only")
        return subprocess.run(command).returncode
    if set(inputs) != {"source"}:
        raise ValueError("VASP INPUT 请在 inputs.source 填写计算目录。")
    source = Path(absolute(inputs["source"], path.parent))
    if not source.is_dir():
        raise ValueError(f"找不到 VASP 计算目录：{source}")
    params = yaml.safe_load(raw)
    allowed = {"energy", "recursive", "allow_partial", "position_tolerance"}
    if not isinstance(params, dict) or set(params) - allowed:
        raise ValueError("VASP 参数仅支持 energy、recursive、allow_partial、position_tolerance。")
    if any(key in params and type(params[key]) is not bool for key in ("recursive", "allow_partial")):
        raise ValueError("recursive 与 allow_partial 必须为布尔值。")
    output = absolute(task.get("output", "train.xyz"), path.parent)
    if Path(output).suffix.lower() not in (".xyz", ".extxyz"):
        raise ValueError("VASP 输出需要 .xyz 或 .extxyz 文件名。")
    command = [sys.executable, "-u", str(SCRIPTS[args.skill]), "--root", str(source),
               "--energy", str(params.get("energy", "free"))]
    for key in ("recursive", "allow_partial"):
        if params.get(key):
            command.append("--" + key.replace("_", "-"))
    if "position_tolerance" in params:
        command.extend(["--position-tolerance", str(params["position_tolerance"])])
    if args.check:
        with tempfile.TemporaryDirectory(prefix="vasp-input-check-") as temp:
            return subprocess.run(command + ["--output", str(Path(temp) / "check.xyz"), "--check-only"]).returncode
    snapshot = retain_snapshot(path, parameter, input_bytes, raw, parameter.suffix, raw.decode("utf-8-sig"), Path(output).parent)
    print(f"任务与参数快照：{snapshot.parent}", flush=True)
    return subprocess.run(command + ["--output", output]).returncode


if __name__ == "__main__":
    sys.exit(main())
