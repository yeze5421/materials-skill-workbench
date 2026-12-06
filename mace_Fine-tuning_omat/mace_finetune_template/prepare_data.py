#!/usr/bin/env python3
"""Split an extxyz pool byte-for-byte using only the Python standard library.

All input/output arguments are interpreted relative to the current working
directory, not relative to this script. Label keys are not renamed or inferred.
This is a frame-integrity/split utility; train.py --check audits target labels,
geometry overlap and the resulting pool/split mapping before training.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import errno
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import stat
import sys
import tempfile

VERSION = "1.1.0"
BUFFER = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(BUFFER), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def validate_text_line(line, description):
    if b"\0" in line:
        raise ValueError(f"{description}: NUL bytes are not valid extxyz text")
    try:
        line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{description}: input must be UTF-8 text") from exc


def scan_pool(source):
    """Read and validate the entire file; preserve byte ranges, not parsed floats."""
    digest = hashlib.sha256()
    frames = []
    with source.open("rb") as stream:
        before = identity(os.fstat(stream.fileno()))
        while True:
            start = stream.tell()
            header = stream.readline()
            if not header:
                break
            digest.update(header)
            if not header.strip():
                # ASE treats a blank header as EOF. Accept only a whitespace tail,
                # assigning it to the final block so the pool remains byte-exact.
                if not frames:
                    raise ValueError("Pool starts with a blank line or has no frames")
                for tail in stream:
                    digest.update(tail)
                    if tail.strip():
                        raise ValueError("Blank lines between frames are unsupported; nonempty data follows a blank frame header")
                frames[-1]["end"] = stream.tell()
                break
            if not re.fullmatch(rb"[0-9]+", header.strip()):
                raise ValueError(f"Frame {len(frames) + 1}: atom-count line must be a positive decimal integer")
            natoms = int(header.strip())
            if natoms < 1:
                raise ValueError(f"Frame {len(frames) + 1}: atom count must be positive")
            comment = stream.readline()
            if not comment:
                raise ValueError(f"Frame {len(frames) + 1}: missing comment line")
            digest.update(comment)
            validate_text_line(comment, f"Frame {len(frames) + 1} comment")
            for atom in range(natoms):
                line = stream.readline()
                if not line or not line.strip():
                    raise ValueError(f"Frame {len(frames) + 1}: missing/blank atom row {atom + 1} of {natoms}")
                digest.update(line)
                validate_text_line(line, f"Frame {len(frames) + 1} atom {atom + 1}")
            frames.append({"index": len(frames) + 1, "start": start,
                           "end": stream.tell(), "natoms": natoms})
        after = identity(os.fstat(stream.fileno()))
    if before != after or identity(source.stat()) != before:
        raise ValueError("Source pool changed during validation; no output was published")
    if not frames:
        raise ValueError("Pool contains no frames")
    return frames, digest.hexdigest(), before


def copy_range(source_stream, target_stream, start, end):
    source_stream.seek(start)
    remaining = end - start
    while remaining:
        block = source_stream.read(min(BUFFER, remaining))
        if not block:
            raise ValueError("Frozen pool became truncated while copying a frame")
        target_stream.write(block)
        remaining -= len(block)


def publish_no_replace(staging, destination):
    """Atomically publish one new Linux directory, never replace even an empty one."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Atomic non-overwriting publication requires Linux/WSL renameat2; use this script inside WSL or Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        renameat2 = libc.renameat2
    except AttributeError as exc:
        raise RuntimeError("This Linux libc does not provide renameat2; no output was published") from exc
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(staging), -100, os.fsencode(destination), 1)
    if result:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(f"Output directory appeared during preparation; refusing to replace it: {destination}")
        if error in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise RuntimeError("This Linux kernel/filesystem does not support atomic renameat2(RENAME_NOREPLACE); no output was published")
        raise OSError(error, os.strerror(error), str(destination))


def prepare(pool, valid_count, seed, output, valid_fraction=None):
    source = Path(pool).expanduser().resolve(strict=True)
    if not stat.S_ISREG(source.stat().st_mode):
        raise ValueError(f"Pool must be a regular file: {source}")
    destination = Path(output).expanduser()
    if not destination.is_absolute():
        destination = Path.cwd() / destination
    # Resolve the existing parent, while preserving a final dangling symlink for
    # the explicit lexists check rather than following it to an unrelated path.
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if not parent.is_dir():
        raise ValueError(f"Output parent must already be a directory: {parent}")
    if os.path.lexists(destination):
        raise FileExistsError(f"Output already exists; choose a new directory: {destination}")
    if destination == source or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Output directory conflicts with the source file")
    frames, source_hash, source_identity = scan_pool(source)
    total = len(frames)
    if total < 2:
        raise ValueError("At least two frames are required for nonempty training and validation sets")
    if valid_count is None:
        try:
            fraction = Decimal(str(valid_fraction if valid_fraction is not None else "0.2"))
        except InvalidOperation as exc:
            raise ValueError("valid-fraction must be a number strictly between 0 and 1") from exc
        if not fraction.is_finite() or not 0 < fraction < 1:
            raise ValueError("valid-fraction must be a number strictly between 0 and 1")
        rounded = int((total * fraction).to_integral_value(rounding=ROUND_HALF_UP))
        valid_count = min(total - 1, max(1, rounded))
        split_request = {"valid_fraction": str(fraction), "rounding": "nearest, half up; limited to [1, N-1]"}
    elif valid_fraction is not None:
        raise ValueError("Specify one of valid-count and valid-fraction")
    else:
        split_request = {"valid_count": valid_count}
    if isinstance(valid_count, bool) or not isinstance(valid_count, int) or not 0 < valid_count < total:
        raise ValueError(f"Require 0 < valid-count < pool frames ({total}); got {valid_count}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    validation_indices = sorted(random.Random(seed).sample(range(1, total + 1), valid_count))
    validation_set = set(validation_indices)
    training_indices = [i for i in range(1, total + 1) if i not in validation_set]
    staging = None
    staging_identity = None
    published = False
    try:
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=str(parent)))
        staging_identity = (staging.stat().st_dev, staging.stat().st_ino)
        frozen_pool = staging / "pool.xyz"
        with source.open("rb") as original, frozen_pool.open("xb") as frozen:
            if identity(os.fstat(original.fileno())) != source_identity:
                raise ValueError("Source pool changed before freezing")
            shutil.copyfileobj(original, frozen, BUFFER)
            frozen.flush()
            os.fsync(frozen.fileno())
        if sha256(frozen_pool) != source_hash or identity(source.stat()) != source_identity:
            raise ValueError("Source pool changed or frozen bytes differ from validated input")
        with frozen_pool.open("rb") as frozen, (staging / "train.xyz").open("xb") as training, (staging / "valid.xyz").open("xb") as validation:
            for frame in frames:
                target = validation if frame["index"] in validation_set else training
                copy_range(frozen, target, frame["start"], frame["end"])
            for target in (training, validation):
                target.flush()
                os.fsync(target.fileno())
        with (staging / "frame_map.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("ordered_index", "source_dir", "original_file_frame", "role"), lineterminator="\n")
            writer.writeheader()
            for frame in frames:
                index = frame["index"]
                writer.writerow({"ordered_index": index, "source_dir": f"{source.name}#frame={index}",
                                 "original_file_frame": index, "role": "valid" if index in validation_set else "train"})
            stream.flush()
            os.fsync(stream.fileno())
        outputs = {name: {"sha256": sha256(staging / name), "bytes": (staging / name).stat().st_size}
                   for name in ("pool.xyz", "train.xyz", "valid.xyz", "frame_map.csv")}
        provenance = {"tool": "prepare_data.py", "version": VERSION,
                      "created_utc": datetime.now(timezone.utc).isoformat(),
                      "python": sys.version, "cwd": str(Path.cwd()),
                      "source": {"path": str(source), "sha256": source_hash, "bytes": source_identity[2]},
                      "output_directory": str(destination), "seed": seed,
                      "split_request": split_request,
                      "split_algorithm": "Python random.Random(seed).sample of 1-based pool indices; every subset retains pool order",
                      "counts": {"pool": total, "train": total - valid_count, "valid": valid_count},
                      "train_indices_1based": training_indices, "valid_indices_1based": validation_indices,
                      "frames": [{"ordered_index": f["index"], "natoms": f["natoms"], "source_byte_start": f["start"], "source_byte_end": f["end"]} for f in frames],
                      "byte_preserving": True, "label_conversion_performed": False,
                      "outputs": outputs,
                      "limitations": ["This utility validates frame boundaries and UTF-8 text, not chemical geometry or E/F/stress labels.",
                                      "Run train.py --check for reference targets, split mapping, and exact train/validation geometry overlap.",
                                      "Random splitting does not enforce trajectory/group/source independence; preserve a scientifically defined split when needed."]}
        with (staging / "provenance.json").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if identity(source.stat()) != source_identity or sha256(source) != source_hash:
            raise ValueError("Source pool changed before publication; no output was published")
        publish_no_replace(staging, destination)
        published = True
        return provenance
    finally:
        if not published and staging is not None and os.path.lexists(staging):
            # Remove only this invocation's still-private staging directory.
            info = staging.lstat()
            if (stat.S_ISDIR(info.st_mode) and not staging.is_symlink()
                    and staging.parent.resolve() == parent
                    and (info.st_dev, info.st_ino) == staging_identity
                    and staging.name.startswith(f".{destination.name}.prepare-")):
                shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example (from the job directory):\n  python prepare_data.py --pool /path/to/train.xyz --valid-count 20 --seed 123 --output data\n\nOutput parent must already exist; output directory itself must not exist.\nNo model, GPU, torch, ASE, or label conversion is used.")
    parser.add_argument("--pool", required=True, help="Existing extxyz pool; relative paths follow the current working directory")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--valid-count", type=int, help="Validation frame count; strictly between zero and the pool count")
    split.add_argument("--valid-fraction", help="Validation fraction, default 0.2 if no count is supplied; rounded half up and limited to [1, N-1]")
    parser.add_argument("--seed", type=int, default=123, help="Deterministic random split seed (default: 123)")
    parser.add_argument("--output", default="data", help="New output directory relative to the current working directory (default: data)")
    args = parser.parse_args(argv)
    try:
        result = prepare(args.pool, args.valid_count, args.seed, args.output, valid_fraction=args.valid_fraction)
        root = Path(result["output_directory"])
        print("Prepared data: " + str(root))
        print("Source unchanged; pool/train/valid preserve the original frame bytes.")
        print("\nPaste the paths/counts below into config.yaml (no configuration was modified):")
        print("data:")
        for key, filename in (("pool", "pool.xyz"), ("train", "train.xyz"), ("valid", "valid.xyz"), ("frame_map", "frame_map.csv")):
            print(f"  {key}: " + json.dumps(str(root / filename), ensure_ascii=False))
        for key in ("pool", "train", "valid"):
            print(f"  expected_{key}: {result['counts'][key]}")
        print("\nNext: set reference keys in config.yaml, then run bash run.sh --check.")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
