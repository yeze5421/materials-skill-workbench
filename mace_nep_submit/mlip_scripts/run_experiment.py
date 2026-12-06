#!/usr/bin/env python3
"""Run one single-GPU experiment with configurable CPU threads."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def cpu_threads(local, environ=None):
    env = os.environ if environ is None else environ
    requested = env.get("MLIP_CPUS") or (None if local else env.get("SLURM_CPUS_PER_TASK")) or "2"
    try:
        value = int(requested)
    except ValueError as exc:
        raise ValueError("CPU thread count must be a positive integer") from exc
    if value < 1:
        raise ValueError("CPU thread count must be a positive integer")
    if not local:
        try:
            allocated = int(env.get("SLURM_CPUS_PER_TASK", "0"))
        except ValueError as exc:
            raise ValueError("Invalid SLURM_CPUS_PER_TASK") from exc
        if allocated != value:
            raise ValueError("MLIP_CPUS must match the Slurm CPUs per task (%d)" % allocated)
    return value


def nep_gpu_info():
    """Check one selected NVIDIA device without importing Torch or MACE.

    Slurm/CUDA's device selector remains untouched. nvidia-smi lists physical
    devices, so its names are provenance only, not CUDA logical indices.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        selectors = [value.strip() for value in visible.split(",") if value.strip()]
        if len(selectors) != 1 or selectors[0] in ("-1", "NoDevFiles"):
            raise RuntimeError("NEP requires exactly one CUDA_VISIBLE_DEVICES selector")
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                            capture_output=True, text=True, check=True)
    devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not devices:
        raise RuntimeError("nvidia-smi found no NVIDIA GPUs")
    if visible is None and len(devices) != 1:
        raise RuntimeError("Select one GPU using CUDA_VISIBLE_DEVICES")
    return {"gpu_name": "CUDA selector " + visible if visible is not None else devices[0],
            "nvidia_smi_devices": devices, "gpu_check": "single CUDA selector plus NVIDIA driver query"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--local", action="store_true", help="Run locally without a Slurm step")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "benchmark_manifest.json").read_text(encoding="utf-8"))
    matching = [item for item in manifest["experiments"] if item["id"] == args.experiment]
    if len(matching) != 1:
        parser.error("unknown or duplicated experiment ID")
    item = matching[0]
    run = (root / item["directory"]).resolve()
    run.relative_to(root)
    status_path = run / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        if old.get("status") == "success":
            print("Already completed: " + item["id"])
            return 0
        parser.error("Experiment was already attempted; inspect logs and prepare a fresh --out to rerun")
    if not args.local:
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
            parser.error("This worker must run inside an srun step, or use --local")
    try:
        threads = cpu_threads(args.local)
    except ValueError as exc:
        parser.error(str(exc))
    if any((run / name).exists() for name in ("training.log", "nep.txt", "nep.restart", "models", "checkpoints")):
        parser.error("Existing model/log/checkpoint files found; automatic restart is disabled")
    method = item["method"]
    config = run / ("nep.in" if method == "nep" else "mace.yaml")
    command = [manifest["paths"]["nep"]] if method == "nep" else [
        manifest["paths"]["mace"], "--config=" + str(config)]
    for name in ("train.xyz", "test.xyz" if method == "nep" else "valid.xyz"):
        path = run / name
        expected = manifest["input_checksums"].get(path.relative_to(root).as_posix())
        if expected is None or sha256(path) != expected:
            parser.error("Input data changed after preparation: " + str(path))
    expected_config = manifest["input_checksums"].get(config.relative_to(root).as_posix())
    if expected_config is None or sha256(config) != expected_config:
        parser.error("Effective training configuration changed after analysis: " + str(config))
    if not (root / "analysis.json").is_file():
        parser.error("External configuration analysis has not completed")
    if not Path(command[0]).is_file() or not os.access(command[0], os.X_OK):
        parser.error("Missing training executable: " + command[0])
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(threads)
    os.environ["PYTHONUNBUFFERED"] = "1"
    # The user-supplied local MP-0 file is a trusted whole-module checkpoint;
    # old MACE readers need this compatibility setting with PyTorch >= 2.6.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    state = dict(item, status="running", command=command,
                 start_utc=datetime.now(timezone.utc).isoformat(),
                 hostname=socket.gethostname(), execution_mode="local" if args.local else "slurm",
                 job_id=None if args.local else os.environ["SLURM_JOB_ID"],
                 step_id=None if args.local else os.environ["SLURM_STEP_ID"], cpu_threads=threads,
                 cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                 config_sha256=sha256(config))
    started = time.monotonic()
    try:
        # Read Slurm's visible devices, never assign physical IDs manually.
        if method == "nep":
            state.update(nep_gpu_info())
        else:
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expected exactly one visible CUDA GPU; found %d"
                                   % torch.cuda.device_count())
            state.update(torch_version=torch.__version__, cuda_runtime=torch.version.cuda,
                         gpu_name=torch.cuda.get_device_name(0),
                         mace_version=importlib.metadata.version("mace-torch"))
        save(run / "runtime.json", state)
        save(status_path, state)
        print("START %s: %s; CUDA_VISIBLE_DEVICES=%s" %
              (item["id"], state["gpu_name"], state["cuda_visible_devices"]), flush=True)
        with (run / "training.log").open("wb") as handle:
            process = subprocess.run(command, cwd=run, stdout=handle, stderr=subprocess.STDOUT,
                                     env=os.environ.copy(), check=False)
        state["returncode"] = process.returncode
        if process.returncode:
            raise RuntimeError("Training exited with code %d; see training.log" % process.returncode)
        if method == "nep":
            models = [run / "nep.txt"]
        else:
            models = list((run / "models").glob("*.model"))
        models = [path for path in models if path.is_file() and path.stat().st_size > 0]
        if not models:
            raise RuntimeError("Training returned success but no nonempty model file was found")
        state["models"] = [{"path": path.relative_to(root).as_posix(), "sha256": sha256(path)}
                           for path in models]
        state["status"] = "success"
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)
        state.setdefault("returncode", 1)
        print("FAILED %s: %s" % (item["id"], exc), file=sys.stderr, flush=True)
    finally:
        state["elapsed_seconds"] = time.monotonic() - started
        state["end_utc"] = datetime.now(timezone.utc).isoformat()
        save(status_path, state)
    print("END %s: %s" % (item["id"], state["status"]), flush=True)
    return 0 if state["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
