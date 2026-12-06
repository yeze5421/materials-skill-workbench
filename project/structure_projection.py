"""Submit a local structure projection to the workbench's persistent job queue."""
from datetime import datetime
import json
import os
from pathlib import Path
import uuid
import sys

from paths import local_path, resolve_path


SKILL = "structure-projection"
RUNNER = Path(__file__).with_name("structure_projection_runner.py")
ARTIFACTS = {"projection.png": "image/png", "projection.html": "text/html; charset=utf-8",
             "coordinates.csv": "text/csv; charset=utf-8", "summary.json": "application/json"}


def input_file(raw):
    path = local_path(raw, directory=False)
    if path.is_dir():
        choices = [path / name for name in ("train.xyz", "train.extxyz") if (path / name).is_file()]
        if len(choices) != 1:
            raise ValueError(f"请直接选结构文件，或选只含一个 train.xyz / train.extxyz 的数据目录：{path}")
        path = choices[0].resolve()
    if not path.is_file():
        raise ValueError(f"输入路径应为普通结构文件：{path}")
    return path


def label(value, field):
    if not isinstance(value, str) or not value.strip() or any(ord(ch) < 32 for ch in value):
        raise ValueError(f"请填写有效的{field}。")
    return value.strip()


def submit(store, data):
    material = label(data.get("material"), "材料名")
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("请至少添加一种方法和对应的结构文件。")
    groups = []
    names = set()
    for row in raw_groups:
        if not isinstance(row, dict):
            raise ValueError("每种方法须填写方法名和结构路径。")
        name = label(row.get("name"), "方法名")
        if name.casefold() in names:
            raise ValueError(f"方法名重复：{name}")
        names.add(name.casefold())
        groups.append({"name": name, "path": str(input_file(row.get("path")))})

    output = resolve_path(data.get("output_dir"))
    if len(output.parts) >= 3 and output.parts[1] == "mnt" and len(output.parts[2]) == 1:
        drive = Path(*output.parts[:3])
        if not drive.is_mount():
            raise ValueError(f"输出盘尚未挂载到 WSL：{drive}")
    if output.exists() and not output.is_dir():
        raise ValueError(f"输出目录指向了文件：{output}")
    python = Path(os.environ.get("STRUCTURE_PROJECTION_PYTHON")
                  or os.environ.get("SKILL_PROJECT_PYTHON") or sys.executable).expanduser()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"找不到结构指纹计算环境的 Python：{python}")
    if not RUNNER.is_file():
        raise ValueError(f"找不到结构二维图脚本：{RUNNER}")

    job_id = uuid.uuid4().hex
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = output / f"structure_projection_{stamp}_{job_id[:12]}"
    configs = store.root / "projection-inputs"
    configs.mkdir(exist_ok=True)
    config = configs / f"{job_id}.json"
    result.mkdir(parents=True)
    entry = None
    try:
        with config.open("x", encoding="utf-8") as stream:
            json.dump({"material": material, "groups": groups, "output_dir": str(result)}, stream,
                      ensure_ascii=False, indent=2)
        params = {"material": material, "groups": groups, "output_dir": str(output), "result_dir": str(result)}
        entry = store.connect(result, SKILL, "run", params)
        argv = [str(python), "-u", str(RUNNER), str(config)]
        env = {"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
        job = store.run(entry["id"], lambda *_: (argv, env), job_id=job_id)
    except Exception:
        if entry is not None:
            store.remove(entry["id"])
        config.unlink(missing_ok=True)
        result.rmdir()
        raise
    return {"job": job, "entry": entry, "result_dir": str(result)}


def artifact(store, job_id, name):
    if name not in ARTIFACTS:
        raise ValueError("请选择当前作业生成的图或数据。")
    job, _ = store.log(job_id)
    if job["skill"] != SKILL or job["status"] != "succeeded":
        raise ValueError("此作业尚无可打开的结构二维图结果。")
    folder = Path(job["folder"])
    path = (folder / name).resolve(strict=True)
    if path.parent != folder or not path.is_file():
        raise ValueError("请选择该作业结果目录中的文件。")
    return path, ARTIFACTS[name]
