"""Verify semantic test identity without replacing recorded byte hashes.

Only manifest-bound extxyz files are eligible. Atom permutations, changed frame
order, missing geometry/targets and unverified files are deliberately rejected.
This module never loads model weights or writes to input files.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROPERTIES = ("energy", "forces", "stress")
GEOMETRY_ATOL = 1e-8  # angstrom; rtol=0, no rotation/translation/permutation fitting
REFERENCE_RTOL = 1e-10
REFERENCE_ATOL = 1e-11  # eV/atom, eV/angstrom, GPa, as in load_predictions


@dataclass
class TestRecord:
    sha256: str
    candidates: tuple
    manifest: Path
    conventions: dict


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(base, value):
    return (base / Path(value).expanduser()).resolve()


def read_test_record(prediction, ids, native):
    """Read evidence only; absent legacy records retain the old unknown status."""
    if native:
        manifest = prediction.parent / "manifest.json"
    elif prediction.parent.name in ("predictions", "04_data_tables"):
        manifest = prediction.parent.parent / "manifest.json"
    else:
        return None
    if not manifest.is_file():
        return None
    doc = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if native:
        data = doc.get("dataset", {})
        source = data.get("file")
        candidates = [manifest.parent / "test_input_snapshot.xyz"]
        if source:
            candidates.append(_resolve(manifest.parent, source))
        conventions = dict(data.get("reference_keys", {}))
        sha = data.get("sha256")
    else:
        parts = [value.rpartition("#") for value in ids]
        if (not parts or len({part[0] for part in parts}) != 1
                or not all(p[0] and p[1] and p[2].isdecimal() for p in parts)):
            return None
        source = parts[0][0]
        row = next((row for row in doc.get("input_files", [])
                    if row.get("path") == source), None)
        if row is None:
            return None
        sha = row.get("sha256")
        candidates = [_resolve(manifest.parent, source)]
        snapshot = manifest.parent / "config_snapshot.yaml"
        conventions = {}
        if snapshot.is_file():
            import yaml
            try:
                config = yaml.safe_load(snapshot.read_text(encoding="utf-8-sig"))
            except yaml.YAMLError as exc:
                raise ValueError(f"无法读取参考约定配置：{snapshot}") from exc
            if config is not None and not isinstance(config, dict):
                raise ValueError(f"参考约定配置应为映射：{snapshot}")
            conventions = (config or {}).get("conventions", {})
    if not isinstance(sha, str) or not sha:
        return None
    return TestRecord(sha, tuple(candidates), manifest, conventions)


def _target(atoms, key):
    if key in atoms.info:
        return atoms.info[key]
    if key in atoms.arrays:
        return atoms.arrays[key]
    # ASE moves its reserved energy/forces/stress keys to a SinglePointCalculator.
    if atoms.calc is not None and key in atoms.calc.results:
        return atoms.calc.results[key]
    raise ValueError(f"测试文件缺少明确配置的参考字段 {key!r}。")


def _canonical_dataset(record, scale, cache):
    if record is None:
        raise ValueError("缺少测试文件及原始哈希的运行记录，无法核验物理数据等价。")
    path = next((p for p in record.candidates
                 if p.is_file() and _hash(p) == record.sha256), None)
    if path is None:
        raise ValueError(f"找不到哈希匹配的原测试文件或快照：{record.manifest}。"
                         "请恢复原文件；不要修改清单中的哈希。")
    conventions = record.conventions
    if not isinstance(conventions, dict) or any(
            not conventions.get(k) for k in ("energy_key", "forces_key", "stress_key",
                                            "stress_unit", "stress_sign")):
        raise ValueError(f"运行记录缺少参考字段、应力单位或符号：{record.manifest}")
    if conventions["stress_sign"] != "tensile_positive":
        raise ValueError("等价核验要求明确的拉伸正应力约定，不自动翻转符号。")
    key = (str(path), record.sha256, json.dumps(conventions, sort_keys=True))
    if key in cache:
        return cache[key]
    if path.suffix.lower() not in (".xyz", ".extxyz"):
        raise ValueError("跨文件等价核验目前需要保留 extxyz 测试文件或快照。")
    try:
        from ase.io import read
    except ImportError as exc:
        raise ValueError("核验测试结构需要 ASE；请使用已有的科学计算 Python 环境。") from exc
    atoms_list = read(str(path), index=":", format="extxyz")
    if not atoms_list:
        raise ValueError("测试文件没有结构。")
    canonical = []
    for index, atoms in enumerate(atoms_list):
        n = len(atoms)
        if n <= 0:
            raise ValueError(f"测试结构 {index} 没有原子。")
        energy = np.asarray(_target(atoms, conventions["energy_key"]), dtype=float)
        force = np.asarray(_target(atoms, conventions["forces_key"]), dtype=float)
        stress = np.asarray(_target(atoms, conventions["stress_key"]), dtype=float)
        if energy.size != 1 or force.shape != (n, 3) or stress.size not in (6, 9):
            raise ValueError(f"测试结构 {index} 的能量、力或应力形状异常。")
        if stress.size == 9:
            matrix = stress.reshape(3, 3)
            if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10):
                raise ValueError(f"测试结构 {index} 的应力张量不对称。")
            stress = matrix[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        # MLIP-Compare's extxyz contract fixes energy=eV(total), force=eV/A;
        # native runs can additionally declare explicit units/per-atom energy.
        energy_unit = conventions.get("energy_unit", "eV")
        if conventions.get("energy_mode") == "per_atom" and energy_unit in ("eV", "meV"):
            energy_unit += "/atom"
        values = {
            "energy": energy.reshape(1) * scale("energy", energy_unit, natoms=n),
            "forces": force.reshape(-1) * scale("forces", conventions.get("forces_unit", "eV/angstrom")),
            "stress": stress.reshape(6) * scale("stress", conventions["stress_unit"]),
        }
        geometry = (atoms.numbers.copy(), atoms.pbc.copy(), atoms.cell.array.copy(),
                    atoms.positions.copy())
        if (not all(np.isfinite(v).all() for v in values.values())
                or not np.isfinite(geometry[2]).all() or not np.isfinite(geometry[3]).all()):
            raise ValueError(f"测试结构 {index} 包含非有限值。")
        # A byte-only metadata change is harmless, but a declared change in
        # the physical energy definition must not be dismissed as metadata.
        energy_kind = atoms.info.get("energy_kind", conventions.get("vasp_energy_kind"))
        canonical.append((geometry, values, energy_kind))
    if _hash(path) != record.sha256:
        raise ValueError(f"测试文件在读取过程中发生变化：{path}")
    result = (path, canonical)
    cache[key] = result
    return result


def verify_equivalence(first, model, scale, cache):
    """Prove full ordered geometry/target equivalence and bind cache references."""
    left_path, left = _canonical_dataset(first.test_record, scale, cache)
    right_path, right = _canonical_dataset(model.test_record, scale, cache)
    if len(left) != len(right):
        raise ValueError("测试文件结构总数不同，不能声明等价。")
    maximum = {"cell_angstrom": 0., "positions_angstrom": 0.,
               "energy_eV_per_atom": 0., "forces_eV_per_angstrom": 0., "stress_GPa": 0.}
    for i, ((a, av, ak), (b, bv, bk)) in enumerate(zip(left, right)):
        if ak is not None and bk is not None and ak != bk:
            raise ValueError(f"测试结构 {i} 的参考能量定义不同。")
        if not np.array_equal(a[0], b[0]) or not np.array_equal(a[1], b[1]):
            raise ValueError(f"测试结构 {i} 的元素/原子顺序或周期边界不同。")
        for label, x, y in (("cell_angstrom", a[2], b[2]),
                            ("positions_angstrom", a[3], b[3])):
            difference = float(np.max(np.abs(x-y)))
            maximum[label] = max(maximum[label], difference)
            if not np.allclose(x, y, rtol=0, atol=GEOMETRY_ATOL):
                raise ValueError(f"测试结构 {i} 的晶胞或原子坐标不同（{label}）。")
        for prop, label in zip(PROPERTIES, list(maximum)[2:]):
            maximum[label] = max(maximum[label], float(np.max(np.abs(av[prop]-bv[prop]))))
            if not np.allclose(av[prop], bv[prop], rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL):
                raise ValueError(f"测试结构 {i} 的 {prop} 参考值不同。")
    for prediction, dataset in ((first, left), (model, right)):
        if prediction.indices is None:
            raise ValueError("预测缓存缺少可核验的原测试结构序号。")
        for i, frame_index in enumerate(prediction.indices):
            if not 0 <= frame_index < len(dataset):
                raise ValueError("缓存结构序号超出原测试文件范围。")
            geometry, values, _ = dataset[frame_index]
            if prediction.counts[i] is not None and prediction.counts[i] != len(geometry[0]):
                raise ValueError("缓存原子数与原测试文件不一致。")
            for prop, pairs in prediction.values.items():
                if (pairs[i][:, 0].shape != values[prop].shape
                        or not np.allclose(pairs[i][:, 0], values[prop],
                                           rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL)):
                    raise ValueError(f"缓存结构 {i} 的 {prop} 参考值与原测试文件不一致。")
    return {
        "status": "verified_semantic_equivalence", "left_test_file": str(left_path),
        "right_test_file": str(right_path), "left_original_sha256": first.test_sha,
        "right_original_sha256": model.test_sha, "frames": len(left),
        "atom_and_frame_order": "unchanged", "maximum_differences": maximum,
        "geometry_atol_angstrom": GEOMETRY_ATOL, "reference_rtol": REFERENCE_RTOL,
        "reference_atol": REFERENCE_ATOL,
    }
