"""Read live WSL training processes, their logs and NVIDIA device counters."""
from collections import deque
import csv
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import stat
from statistics import median
import subprocess
import threading
import time


LOG_BYTES = 96 * 1024
_lock = threading.Lock()
_cache = None
_nep_samples = {}
_epoch = re.compile(r"^(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?)\s+.*?\bEpoch\s+(\d+)\s*:", re.M)
_launchers = {
    "run_experiment.py": "训练任务", "original_run_experiment.py": "训练任务",
    "run_compare_job.py": "模型预测比较", "run_mace.py": "MACE 模拟",
}


def read_regular(path, *, tail=False, limit=LOG_BYTES):
    """Read a bounded portion of a regular file, without waiting on a named pipe."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return "", 0
            if tail and info.st_size > limit:
                stream.seek(info.st_size - limit)
                stream.readline(limit)
            return stream.read(limit).decode("utf-8", "replace"), info.st_mtime
    except (OSError, ValueError):
        return "", 0


def numeric(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def gpu_status():
    binary = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    devices, processes = [], {}
    def query(option, fields):
        result = subprocess.run([binary, f"--query-{option}={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, errors="replace", timeout=2, check=True)
        return csv.reader(result.stdout.splitlines(), skipinitialspace=True)
    try:
        for row in query("gpu", "index,name,uuid,utilization.gpu,memory.used,memory.total"):
            if len(row) == 6:
                idx, name, uuid, util, used, total = row
                devices.append(dict(index=idx, name=name, uuid=uuid, utilization=numeric(util),
                                    used_mib=numeric(used), total_mib=numeric(total)))
    except (OSError, subprocess.SubprocessError):
        return [], {}, "未能读取 NVIDIA GPU 状态。"
    try:
        for row in query("compute-apps", "pid,gpu_uuid"):
            if len(row) == 2 and row[0].isdecimal():
                processes.setdefault(int(row[0]), []).append(row[1])
    except (OSError, subprocess.SubprocessError):
        pass
    return devices, processes, "" if devices else "未检测到 NVIDIA GPU。"


def program(argv):
    if not argv:
        return ""
    executable = Path(argv[0]).name
    if not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", executable):
        return executable
    for i, arg in enumerate(argv[1:], 1):
        if arg == "-m" and i + 1 < len(argv):
            return argv[i + 1]
        if not arg.startswith("-"):
            return Path(arg).name
    return ""


def arg_value(argv, key):
    for i, arg in enumerate(argv):
        if arg.startswith(key + "="):
            return arg[len(key) + 1:]
        if arg == key and i + 1 < len(argv):
            return argv[i + 1]
    return ""


def processes():
    result = {}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            fields = (directory / "stat").read_bytes().rsplit(b")", 1)[-1].split()
            if fields[0] in (b"Z", b"X"):
                continue
            with (directory / "cmdline").open("rb") as f:
                argv = [os.fsdecode(arg) for arg in f.read(16384).split(b"\0") if arg]
            pid = int(directory.name)
            result[pid] = (int(fields[1]), fields[19], program(argv), argv)
        except (OSError, IndexError, ValueError):
            continue
    return result


def parents(pid, table):
    seen = set()
    while pid in table and pid not in seen:
        yield pid
        seen.add(pid)
        pid = table[pid][0]


def device_open(pid):
    directory = Path(f"/proc/{pid}/fd")
    try:
        with os.scandir(directory) as entries:
            for entry in itertools.islice(entries, 1024):
                try:
                    link = os.readlink(entry.path)
                except OSError:
                    continue
                if link == "/dev/dxg" or re.fullmatch(r"/dev/nvidia\d+", link):
                    return True
    except OSError:
        pass
    return False


def folder_of(pid):
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None


def mace_cfg(cwd, argv):
    filename = arg_value(argv, "--config")
    cfg = {}
    if filename:
        text, _ = read_regular(cwd / filename)
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                cfg = obj
        except ValueError:
            for key, val in re.findall(r"^(name|log_dir|max_num_epochs|seed):\s*([^\n#]+)", text, flags=re.M):
                cfg[key] = val.strip().strip("'\x22")
    for key in ("name", "log_dir", "max_num_epochs", "seed"):
        value = arg_value(argv, "--" + key)
        if value:
            cfg[key] = value
    return cfg


def estimate(progress, samples, now):
    """Successive end-of-epoch times include evaluation and checkpoint overhead."""
    if len(samples) < 3 or not progress["total"]:
        return
    rates = [(right_t - left_t) / (right_n - left_n)
             for (left_n, left_t), (right_n, right_t) in zip(samples, samples[1:])
             if right_n > left_n and right_t > left_t]
    if len(rates) < 2:
        return
    speed = median(rates)
    gap = now - samples[-1][1]
    expected_interval = speed * max(samples[-1][0] - samples[-2][0], 1)
    if gap > max(300, 4 * expected_interval) or gap < -30:
        progress["note"] = "最近的进度时间未更新，暂不估算。"
        return
    remaining = (progress["total"] - progress["done"]) * speed
    if remaining > 0:
        progress.update(eta_seconds=round(remaining), sample_count=len(rates))


def progress_record(done, total, unit, closing=False):
    if total is None or total < done or total < 1:
        total = None
    return dict(done=done, total=total, unit=unit, closing=closing, eta_seconds=None,
                sample_count=0, note="")


def mace_progress(text, total, now):
    samples = deque(maxlen=13)
    for stamp, epoch in _epoch.findall(text):
        try:
            ts = datetime.fromisoformat(stamp.replace(",", ".")).timestamp()
        except (ValueError, OSError, OverflowError):
            continue
        count = int(epoch) + 1  # MACE logs Epoch 0 after the first completed epoch.
        if samples and (count < samples[-1][0] or ts < samples[-1][1]):
            samples.clear()
        if not samples or count != samples[-1][0]:
            samples.append((count, ts))
    if not samples:
        return None
    closing = "training complete" in text.lower().rsplit("epoch " + str(samples[-1][0]-1) + ":", 1)[-1]
    item = progress_record(samples[-1][0], total, "轮", closing or samples[-1][0] == total)
    if not item["closing"]:
        estimate(item, list(samples), now)
    return item


def nep_progress(cwd, key, now, started):
    config = read_regular(cwd / "nep.in", limit=32768)[0]
    match = re.search(r"^\s*generation\s+(\d+)\b", config, re.M | re.I)
    if not match:
        header = read_regular(cwd / "training.log", limit=49152)[0]
        match = re.search(r"maximum number of generations\s*=\s*(\d+)", header, re.I)
    total = int(match.group(1)) if match else None
    loss, ts = read_regular(cwd / "loss.out", tail=True, limit=24576)
    if ts < started - 2:
        return None
    for line in reversed(loss.splitlines()):
        fields = line.split()
        if len(fields) < 2 or not fields[0].isdecimal():
            continue
        try:
            float(fields[1])
        except ValueError:
            continue
        done = int(fields[0])
        samples = _nep_samples.setdefault(key, deque(maxlen=13))
        if samples and (done < samples[-1][0] or ts < samples[-1][1]):
            samples.clear()
        if not samples or done > samples[-1][0]:
            samples.append((done, ts))
        item = progress_record(done, total, "代", done == total)
        if not item["closing"]:
            estimate(item, list(samples), now)
        return item
    return None


def mace_log(pid, cwd, cfg, started):
    paths = []
    try:
        dest = Path(os.readlink(f"/proc/{pid}/fd/1"))
        if dest.is_absolute() and dest.suffix in (".log", ".out"):
            paths.append(dest)
    except OSError:
        pass
    name = cfg.get("name")
    if name and Path(str(name)).name == name:
        paths.append(cwd / str(cfg.get("log_dir") or "logs") / f"{name}_run-{cfg.get('seed',123)}.log")
    paths.append(cwd / "training.log")
    for path in dict.fromkeys(paths):
        text, ts = read_regular(path, tail=True)
        if ts >= started - 2 and _epoch.search(text):
            return path, text
    return None, ""


def scan(store):
    now = time.time()
    boot = now - float(Path("/proc/uptime").read_text().split()[0])
    ticks = os.sysconf("SC_CLK_TCK")
    devices, gpu_pids, gpu_note = gpu_status()
    table = processes()
    jobs = {row["id"]: row for row in store.active_jobs()}
    supervisors, trainers, launchers = {}, {}, {}
    for pid, (_, _, name, argv) in table.items():
        if name == "jobs.py" and "--worker" in argv and argv[-1] in jobs:
            supervisors[pid] = argv[-1]
        if name in ("mace_run_train", "mace.cli.run_train"):
            trainers[pid] = "MACE"
        elif name in ("nep", "nep.exe"):
            trainers[pid] = "NEP"
        elif (name in _launchers and "--check" not in argv) or (name == "train.py" and "--execute" in argv):
            launchers[pid] = _launchers.get(name, "MACE 微调")

    # A forked PyTorch loader inherits the trainer's arguments. Only report the
    # outermost trainer; retain independent siblings launched by separate jobs.
    running = {p: kind for p, kind in trainers.items() if not (set(list(parents(p, table))[1:]) & trainers.keys())}
    ancestors = {a for pid in (*running, *launchers) for a in list(parents(pid, table))[1:]}
    waiting = {p: kind for p, kind in launchers.items() if p not in ancestors and
               not set(parents(p, table)).intersection(running)}
    for pid in gpu_pids.keys() & table.keys():
        if not set(parents(pid, table)).intersection((*running, *waiting)) and pid not in ancestors:
            running[pid] = "GPU 计算"

    results, matched, live_nep = [], set(), set()
    for pid, kind in {**running, **waiting}.items():
        _, start_ticks, program_name, argv = table[pid]
        cwd = folder_of(pid)
        if not cwd:
            continue
        job = next((jobs[supervisors[a]] for a in parents(pid, table) if a in supervisors), None)
        started = boot + int(start_ticks) / ticks
        root = arg_value(argv, "--root")
        display = arg_value(argv, "--experiment") or kind
        progress, log = None, None
        status = "运行中"
        if pid in waiting:
            wchan = read_regular(Path(f"/proc/{pid}/wchan"))[0].strip()
            if "lock" in wchan:
                status = "等待文件锁"
            elif program_name not in ("run_mace.py", "run_compare_job.py"):
                status = "启动或收尾中"
        elif kind == "MACE":
            cfg = mace_cfg(cwd, argv)
            display = str(cfg.get("name") or kind)
            log, text = mace_log(pid, cwd, cfg, started)
            progress = mace_progress(text, numeric(cfg.get("max_num_epochs")), now)
        elif kind == "NEP":
            key = (pid, start_ticks)
            live_nep.add(key)
            progress = nep_progress(cwd, key, now, started)
            log = cwd / "loss.out" if progress else None
        if progress and progress["closing"]:
            status = "训练收尾中"
        gpu = "、".join(f"GPU {d['index']}" for d in devices if d["uuid"] in gpu_pids.get(pid, ()))
        if not gpu and device_open(pid):
            gpu = "已打开 GPU 设备"
        if job:
            matched.add(job["id"])
        results.append(dict(pid=pid, label=display, kind=kind, job_id=job["id"] if job else None,
                            source="工作台" if job else "WSL 外部任务", status=status,
                            folder=str(cwd / root if root else cwd), gpu=gpu, progress=progress,
                            log=str(log) if log else "", elapsed_seconds=max(0, round(now - started))))
    for key in _nep_samples.keys() - live_nep:
        del _nep_samples[key]
    for job_id, job in jobs.items():
        if job_id not in matched:
            results.append(dict(pid=None, label=job["skill"], kind=job["action"], job_id=job_id,
                                source="工作台", status="排队中" if job["status"]=="queued" else "运行中",
                                folder=job["folder"], gpu="", progress=None, log="", elapsed_seconds=None))
    return dict(timestamp=now, devices=devices, gpu_note=gpu_note, tasks=results)


def snapshot(store):
    global _cache
    with _lock:
        if _cache and _cache[0] == store.root and time.monotonic() - _cache[1] < 4:
            return _cache[2]
        result = scan(store)
        _cache = (store.root, time.monotonic(), result)
        return result
