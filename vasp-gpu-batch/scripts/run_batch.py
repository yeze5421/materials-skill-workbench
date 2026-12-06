#!/usr/bin/env python3
"""Validate or serially run an explicit manifest of fixed-geometry GPU VASP jobs."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vasp-to-train"))
import vasp_to_train as converter

TEMPLATES = ("INCAR", "KPOINTS", "POTCAR")
OUTPUTS = ("OUTCAR", "frame.extxyz")
GPU_LINE = re.compile(rb"(?:Offloading|OpenACC runtime) initialized.*?\b1\s+GPUs?\s+detected", re.I)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def vasp_poscar_bytes(source):
    # The Linux NVIDIA build counts the CR in CRLF as another item on the scale line.
    return source.replace(b"\r\n", b"\n")


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_plan(config_path):
    base = config_path.resolve().parent
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if cfg["skill"] != "vasp-gpu-batch":
        raise ValueError("INPUT 必须指定 skill=vasp-gpu-batch")
    expected = cfg["expected_frames"]
    if type(expected) is not int or expected < 1:
        raise ValueError("expected_frames 必须是正整数")
    template = (base / cfg["template_dir"]).resolve(strict=True)
    manifest = (base / cfg["manifest"]).resolve(strict=True)
    launcher = (base / cfg["launcher"]).resolve(strict=True)
    output = (base / cfg["output_dir"]).resolve()
    if not launcher.is_file() or output == template or output in template.parents or output in (base, *base.parents):
        raise ValueError("请选用有效启动脚本和独立的结果目录")
    template_data = {name: (template / name).read_bytes() for name in TEMPLATES}
    if not all(value.strip() for value in template_data.values()):
        raise ValueError("INCAR、KPOINTS、POTCAR 都必须有内容")
    tags = {}
    for line in template_data["INCAR"].decode("utf-8-sig").splitlines():
        for entry in re.split(r"[!#]", line, maxsplit=1)[0].split(";"):
            if "=" in entry:
                key, value = entry.split("=", 1)
                # VASPKIT writes descriptions after scalar values, e.g. ICHARG = 2 (initial charge).
                tags[key.strip().upper()] = re.sub(r"\s+\(.*\)\s*$", "", value).strip()
    if (int(tags.get("NSW", "0")) != 0 or int(tags.get("IBRION", "-1")) != -1
            or int(tags.get("ISIF", "2")) not in range(2, 9)
            or int(tags.get("ICHARG", "2")) not in range(10)):
        raise ValueError("批量标注需要固定结构、自洽电子计算及完整应力张量，请核对 NSW、IBRION、ISIF、ICHARG")
    potential = {}
    for line in template_data["POTCAR"].decode("utf-8", errors="replace").splitlines():
        if "TITEL" in line or "VRHFIN" in line:
            converter.metadata_line(line, potential)
    manifest_data = manifest.read_bytes()
    reader = csv.DictReader(io.StringIO(manifest_data.decode("utf-8-sig")))
    columns = ("frame_id", "method", "poscar", "sha256")
    if not reader.fieldnames or not set(columns) <= set(reader.fieldnames):
        raise ValueError("帧清单需要 " + ", ".join(columns))
    rows, seen_ids, seen_sha = [], set(), set()
    for index, row in enumerate(reader, 2):
        if any(row[k] is None for k in columns):
            raise ValueError(f"清单第 {index} 行缺少字段")
        fid, method, name, sha = (row[k].strip() for k in columns)
        if not re.fullmatch(r"\d+", fid, flags=re.ASCII) or not method or not method.isprintable():
            raise ValueError(f"清单第 {index} 行的帧号或来源无效")
        if int(fid) in seen_ids or sha in seen_sha:
            raise ValueError(f"清单第 {index} 行的帧号或结构 SHA256 重复")
        if Path(name).is_absolute():
            raise ValueError(f"{fid} 的 POSCAR 路径应相对于任务目录")
        poscar = (base / name).resolve(strict=True)
        if not poscar.is_relative_to(base) or poscar.is_relative_to(output):
            raise ValueError(f"{fid} 的 POSCAR 需位于任务输入目录中")
        source = poscar.read_bytes()
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or digest(source) != sha:
            raise ValueError(f"{fid} POSCAR SHA256 不符")
        try:
            converter.verify_species(converter.read_poscar(poscar), potential, "模板 POTCAR")
        except ValueError as exc:
            raise ValueError(f"{fid}: {exc}") from exc
        seen_ids.add(int(fid))
        seen_sha.add(sha)
        rows.append({"id": fid, "method": method, "path": poscar, "sha256": sha,
                     "working_sha256": digest(vasp_poscar_bytes(source))})
    if len(rows) != expected:
        raise ValueError(f"清单有 {len(rows)} 帧，INPUT 要求 {expected} 帧")
    identity = {"schema": 1, "frames": len(rows), "manifest_sha256": digest(manifest_data),
                "template_sha256": {k: digest(v) for k, v in template_data.items()},
                "launcher": str(launcher), "launcher_sha256": file_digest(launcher), "energy_kind": "free"}
    return output, rows, template_data, identity


def check_destination(output, identity):
    planfile = output / "batch.json"
    if planfile.is_file():
        if json.loads(planfile.read_text(encoding="utf-8")) != identity:
            raise ValueError("结果目录属于其他输入或配置版本。请为新配置选择单独的结果目录。")
    elif output.exists() and any(p.name != ".batch.lock" for p in output.iterdir()):
        raise ValueError("结果目录已含其他文件。请指定本批次专用的结果目录。")


def read_labels(work, row):
    with (work / "OUTCAR").open("rb") as stream:
        if not any(GPU_LINE.search(line) for line in stream):
            raise RuntimeError("OUTCAR 未确认单卡 GPU offloading，已暂停批次")
    frame = converter.load_frame(work, "free")
    if frame["stress"] is None:
        raise ValueError("OUTCAR 缺少完整应力张量")
    buf = io.StringIO()
    converter.write_frame(buf, row["id"], frame)
    lines = buf.getvalue().splitlines(keepends=True)
    method = json.dumps(row["method"], ensure_ascii=False)
    lines[1] = lines[1].rstrip("\n") + f' frame_id={row["id"]} method={method}\n'
    return "".join(lines).encode("utf-8")


def validate_existing(folder, plan_sha, row, identity):
    marker = folder / "complete.json"
    if not marker.is_file():
        raise ValueError(f"{folder} 缺少本程序的完成记录，无法采用已有文件。")
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record.get("batch_sha256") != plan_sha or record.get("id") != row["id"]:
        raise ValueError(f"{folder} 的完成记录与本批次不符")
    # Completed frames from before LF staging kept an exact copy of the source.
    poscar_sha = row["sha256"]
    if "POSCAR" in record["sha256"]:
        poscar_sha = row["working_sha256"]
        if record["sha256"]["POSCAR"] != poscar_sha:
            raise ValueError(f"{folder} 的运行 POSCAR 校验记录与源结构不符")
    expected = dict(identity["template_sha256"], POSCAR=poscar_sha)
    for name in OUTPUTS:
        expected[name] = record["sha256"][name]
    for name, sha in expected.items():
        if not (folder/name).is_file() or file_digest(folder/name) != sha:
            raise ValueError(f"已完成帧 {row['id']} 的 {name} 校验失败，请检查或移开该帧目录后续跑。")


def run_frames(output, rows, template_data, identity, lock_fds):
    check_destination(output, identity)
    identity_bytes = json_bytes(identity)
    plan_sha = digest(identity_bytes)
    if not (output / "batch.json").exists():
        publish(output / "batch.json", identity_bytes)
    attempts = output / ".attempts"
    attempts.mkdir(exist_ok=True)
    status_file = output / "progress.json"
    status = {"batch_sha256": plan_sha, "frames": {row["id"]: {"state": "pending"} for row in rows}}
    def status_update():
        states = Counter(x["state"] for x in status["frames"].values())
        status.update(updated=now(), counts=dict(states))
        publish(status_file, json_bytes(status))
    # Revalidate all committed frames before touching the GPU or trusting an older combined set.
    aggregate = output / "test.extxyz"
    try:
        for row in rows:
            folder = output / row["id"]
            if folder.exists():
                validate_existing(folder, plan_sha, row, identity)
                status["frames"][row["id"]] = {"state": "complete"}
    except Exception as exc:
        status["frames"][row["id"]] = {"state": "invalid", "error": str(exc)}
        status_update()
        if aggregate.exists():
            os.replace(aggregate, attempts / f"previous-{uuid.uuid4().hex}.extxyz")
        raise
    if aggregate.exists() and any(x["state"] != "complete" for x in status["frames"].values()):
        os.replace(aggregate, attempts / f"previous-{uuid.uuid4().hex}.extxyz")
    status_update()
    for index, row in enumerate(rows, 1):
        fid = row["id"]
        if status["frames"][fid]["state"] == "complete":
            continue
        work = Path(tempfile.mkdtemp(prefix=f"{fid}-", dir=attempts))
        state = {"state": "running", "attempt": str(work.relative_to(output)), "method": row["method"]}
        status["frames"][fid] = state
        status_update()
        print(f"[{index}/{len(rows)}] {fid} {row['method']}  {work}", flush=True)
        try:
            geom = row["path"].read_bytes()
            if digest(geom) != row["sha256"] or file_digest(Path(identity["launcher"])) != identity["launcher_sha256"]:
                raise RuntimeError("运行期间输入结构或启动脚本发生变化")
            (work / "POSCAR").write_bytes(vasp_poscar_bytes(geom))
            for name, data in template_data.items():
                (work / name).write_bytes(data)
            with (work / "vasp_run.log").open("wb") as log:
                code = subprocess.run(["/bin/bash", identity["launcher"]], cwd=work, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, pass_fds=lock_fds).returncode
            if code != 0:
                raise RuntimeError(f"VASP 启动脚本退出码 {code}，请查看本帧 vasp_run.log")
            for name, sha in dict(identity["template_sha256"], POSCAR=row["working_sha256"]).items():
                if file_digest(work/name) != sha:
                    raise RuntimeError(f"运行后 {name} 与核对过的输入不符")
            (work / "frame.extxyz").write_bytes(read_labels(work, row))
            hashes = {name: file_digest(work/name) for name in OUTPUTS}
            hashes["POSCAR"] = row["working_sha256"]
            publish(work / "complete.json", json_bytes({"id": fid, "batch_sha256": plan_sha, "sha256": hashes}))
            work.rename(output / fid)
        except ValueError as exc:
            state.update(state="failed", error=str(exc))
            print(f"帧 {fid} 未通过结果核验: {exc}", file=sys.stderr, flush=True)
        except BaseException as exc:
            state.update(state="stopped", error=str(exc))
            raise
        else:
            status["frames"][fid] = {"state": "complete"}
        finally:
            status_update()
    failed = [fid for fid, result in status["frames"].items() if result["state"] != "complete"]
    if failed:
        raise RuntimeError("以下帧需续跑: " + ", ".join(failed))
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
        combined = Path(stream.name)
        try:
            for row in rows:
                stream.write((output/row["id"]/"frame.extxyz").read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            combined.unlink(missing_ok=True)
            raise
    try:
        os.replace(combined, aggregate)
    finally:
        combined.unlink(missing_ok=True)
    status["dataset"] = {"file": aggregate.name, "sha256": file_digest(aggregate), "frames": len(rows)}
    status_update()
    print(f"已完成 {len(rows)} 帧: {aggregate}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument("--config", type=Path, default=Path("INPUT"))
    args = parser.parse_args()
    output, rows, template_data, identity = load_plan(args.config)
    print(f"{len(rows)} 帧 | {dict(Counter(row['method'] for row in rows))} | {output}", flush=True)
    if args.action == "check":
        check_destination(output, identity)
        print("清单、结构、静态输入和启动脚本核对通过。")
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("已经有进程正在运行这份批次") from exc
        check_destination(output, identity)
        gpu_state = Path.home() / ".local/state/vasp-gpu-batch"
        gpu_state.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (gpu_state / "gpu-0.lock").open("a+b") as gpu_lock:
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("等待其他 VASP 批次释放 GPU 0。", flush=True)
                fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            print("已取得 GPU 0，开始处理批次。", flush=True)
            run_frames(output, rows, template_data, identity, (lock.fileno(), gpu_lock.fileno()))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error) as error:
        print(f"批量标注: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
