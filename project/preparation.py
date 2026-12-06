"""Prepare MACE E/F/stress inputs using the installed scientific environment."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# The isolated worker imports only code from the workbench and the trusted template.
HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from catalog import DEFAULT_PYTHON
from paths import local_path, resolve_path
from transfers import check_upload, receive_file

TEMPLATE = HERE.parent / "mace_Fine-tuning_omat" / "mace_finetune_template"
OMAT = Path.home() / ".cache/mace/maceomat0mediummodel"
OMAT_SHA = "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"
DATA_KEYS = ("pool", "train", "valid", "frame_map")


def _worker(payload, publish):
    python = str(Path(os.environ.get("SKILL_PROJECT_PYTHON") or DEFAULT_PYTHON).expanduser())
    env = dict(os.environ)
    env.pop("DEEPSEEK_API_KEY", None)
    p = subprocess.run([python, "-I", "-B", str(Path(__file__).resolve())],
                       input=json.dumps([payload, publish]), text=True, capture_output=True, env=env)
    if p.returncode:
        reason = p.stderr.strip().splitlines()[-1:] or ["无法运行微调检查，请核对科研 Python 环境。"]
        raise ValueError(reason[0][:1200])
    result = json.loads(p.stdout)
    if "error" in result:
        raise ValueError(result["error"])
    return result


def preview(payload):
    return _worker(payload, False)


def create(payload):
    if not isinstance(payload.get("token"), str) or not payload["token"]:
        raise ValueError("请先预览并核对本次配置。")
    return _worker(payload, True)


def _split_files(source):
    layouts = [
        ("标准划分", ("pool.xyz", "train.xyz", "valid.xyz", "frame_map.csv")),
        ("benchmark 划分", ("train.xyz", "fit_train.xyz", "valid.xyz", "frame_map.csv")),
    ]
    # The historical MIVS task named its three files after their frame counts.
    historical = [list(source.glob(pattern)) for pattern in
                  ("train_pool_[0-9]*.xyz", "train_[0-9]*.xyz", "valid_[0-9]*.xyz")]
    if all(len(paths) == 1 for paths in historical):
        layouts.append(("按数量命名的划分", tuple(paths[0].name for paths in historical) + ("frame_map.csv",)))
    matches = [(label, dict(zip(DATA_KEYS, (source / n for n in names)))) for label, names in layouts
               if all((source / n).is_file() for n in names)]
    if len(matches) != 1:
        raise ValueError("数据目录需包含唯一一套完整划分，请选择含四个数据文件的目录。"
                         "标准格式为 pool.xyz、train.xyz、valid.xyz、frame_map.csv；"
                         "benchmark 格式为 train.xyz、fit_train.xyz、valid.xyz、frame_map.csv。")
    return matches[0]


def _publish(folder, config_name, text, split_dir, generated, provenance):
    # Publish the config last so training cannot discover incomplete inputs.
    owned = []
    directory_stat = None
    try:
        if generated is not None:
            split_dir.mkdir()
            directory_stat = split_dir.lstat()
            for k in ("train", "valid", "frame_map"):
                path = generated[k]
                with path.open("rb") as src:
                    receive_file(split_dir, path.name, src, path.stat().st_size)
                f = split_dir / path.name
                owned.append((f, f.stat()))
            src = json.dumps(provenance, ensure_ascii=False, indent=2).encode()
            receive_file(split_dir, "provenance.json", io.BytesIO(src), len(src))
            f = split_dir / "provenance.json"
            owned.append((f, f.stat()))
        data = text.encode("utf-8")
        receive_file(folder, config_name, io.BytesIO(data), len(data))
    except BaseException:
        for f, stat in reversed(owned):
            if f.exists() and os.path.samestat(f.lstat(), stat):
                f.unlink()
        if directory_stat is not None:
            try:
                if os.path.samestat(split_dir.lstat(), directory_stat):
                    split_dir.rmdir()
            except OSError:
                pass
        raise


def _prepare(payload, publish):
    import yaml
    sys.path.insert(0, str(TEMPLATE))
    import prepare_data
    import train

    folder = local_path(payload.get("folder"))
    name = payload.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("任务名使用英文字母、数字、点、下划线或短横线，且以字母或数字开头。")
    config_name = payload.get("config_name", "config.yaml")
    if not isinstance(config_name, str) or Path(config_name).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("配置文件名须以 .yaml 或 .yml 结尾。")
    check_upload(folder, config_name)
    model = resolve_path(payload.get("model") or str(OMAT), base=folder, strict=True)
    source = resolve_path(payload.get("source"), base=folder, strict=True)
    mode = payload.get("mode", "existing")
    if not model.is_file():
        raise ValueError("请选择本机已下载的基础模型文件。")
    cfg = yaml.safe_load((TEMPLATE / "config.yaml").read_text(encoding="utf-8"))
    cfg["name"] = name
    cfg["model"].update(file=str(model), head=payload.get("head") or ("default" if model == OMAT else None),
                        sha256=OMAT_SHA if model == OMAT else None)
    lock = os.environ.get("SKILL_PROJECT_GPU_LOCK")
    if lock:
        cfg["runtime"]["gpu_lock"] = str(Path(lock).expanduser())
    cfg["output_root"] = str(folder / "runs")
    for key, default in (("energy_key", "REF_energy"), ("forces_key", "force"), ("stress_key", "REF_stress")):
        cfg["data"][key] = payload.get(key, default)
    train.configure_threads(cfg)
    with tempfile.TemporaryDirectory(prefix="skill-prepare-") as scratch:
        provenance = None
        generated = None
        split_dir = None
        if mode == "existing" and source.is_dir():
            layout, inputs = _split_files(source)
            final = dict(inputs)
        elif mode == "pool" and source.is_file():
            layout = "从完整池随机划分"
            subdir = payload.get("split_dir", "data")
            check_upload(folder, subdir)
            if subdir == config_name:
                raise ValueError("划分文件夹与配置文件需使用不同名称。")
            split_dir = folder / subdir
            split = Path(scratch) / "data"
            fraction = str(payload.get("valid_fraction", "0.2"))
            seed = int(str(payload.get("seed", "123")))
            provenance = prepare_data.prepare(str(source), None, seed, str(split), valid_fraction=fraction)
            _, generated = _split_files(split)
            inputs = generated
            final = {k: (source if k == "pool" else split_dir / generated[k].name) for k in DATA_KEYS}
            provenance["output_directory"] = str(split_dir)
            provenance["cwd"] = str(folder)
            provenance["outputs"].pop("pool.xyz")
            provenance["pool_reference"] = str(source)
        else:
            raise ValueError("已有划分请选择包含数据的目录，新划分请选择完整 XYZ 文件。")
        output_dir = (folder / "runs").resolve()
        if any(p.resolve().is_relative_to(output_dir) for p in final.values()):
            raise ValueError("数据输入不能放在本任务的 runs 输出目录中。")
        cfg["data"].update({k: str(v) for k, v in inputs.items()})
        audit = train.static_check(cfg)
        if audit["errors"]:
            details = list(audit["errors"])
            for k, item in audit["datasets"].items():
                if item["issues"]:
                    reason = item["issues"][0]
                    details.append(f"{k} 第 {reason['index'] + 1} 帧：{reason['error']}")
            raise ValueError("输入检查失败。\n" + "\n".join(details[:10]))
        counts = {k: v["frames"] for k, v in audit["datasets"].items()}
        hashes = {k: v["sha256"] for k, v in audit["datasets"].items()}
        hashes["frame_map"] = audit["frame_map"]["sha256"]
        cfg["model"]["sha256"] = audit["foundation_model"]["sha256"]
        cfg["data"].update({f"expected_{k}": n for k, n in counts.items()})
        cfg["data"].update({k: str(v) for k, v in final.items()})
        cfg["output_root"] = "runs"
        text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        fingerprint = json.dumps([str(folder / config_name), text, hashes, layout,
                                  provenance["seed"] if provenance else None], sort_keys=True)
        token = hashlib.sha256(fingerprint.encode()).hexdigest()
        if publish:
            if payload.get("token") != token:
                raise ValueError("所选数据、模型或配置与预览不一致，请重新预览。")
            if provenance and train.sha256(source) != hashes["pool"]:
                raise ValueError("完整数据池在准备期间发生变化，请重新预览。")
            _publish(folder, config_name, text, split_dir, generated, provenance)
        return {"token": token, "written": publish, "config": str(folder / config_name),
                "folder": str(folder), "config_name": config_name, "layout": layout, "counts": counts,
                "model": str(model), "model_sha256": cfg["model"]["sha256"], "hashes": hashes,
                "files": {k: str(v) for k, v in final.items()}, "yaml": text,
                "warnings": audit["warnings"], "status": audit["status"]}


if __name__ == "__main__":
    try:
        args, publish = json.load(sys.stdin)
        result = _prepare(args, publish)
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        result = {"error": str(exc)}
    print(json.dumps(result, ensure_ascii=False))
