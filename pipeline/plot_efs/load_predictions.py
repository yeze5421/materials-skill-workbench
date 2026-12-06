"""Read comparable MLIP predictions without loading model weights.

NPZ inputs use the MACE prediction or mlip-compare prediction archive format.
Tidy CSV columns are structure_id, property, component, reference, prediction,
units; source is optional. Units and component numbering follow prediction_values.csv.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset_identity import read_test_record, verify_equivalence


GPA_PER_EV_A3 = 160.2176634
PROPERTIES = ("energy", "forces", "stress")
VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")


@dataclass
class PropertyData:
    ref: np.ndarray             # flattened in frame then component order
    preds: tuple                # one array per model in caller's order
    sources: np.ndarray         # one source per value; "" means unspecified
    n_frames: int


@dataclass
class Frames:
    ids: tuple
    counts: tuple               # atoms per frame; CSV may not specify
    sources: tuple
    values: dict                # property -> list of (n_components, 2) arrays
    indices: tuple | None = None
    indexed_by_native_frame: bool = False
    test_sha: str | None = None
    test_record: object | None = None


def _scale(prop, unit, *, natoms=None):
    u = str(unit).strip().lower().replace("å", "angstrom").replace("³", "3")
    u = u.replace(" ", "").replace("^", "").replace("**", "")
    if u.endswith("/a") or u.endswith("/a3"):
        u = u.replace("/a", "/angstrom")
    if prop == "energy" and u in ("ev", "mev") and natoms is not None:
        return (0.001 if u == "mev" else 1.0) / np.asarray(natoms)
    scales = {
        "energy": {"ev/atom": 1., "mev/atom": .001},
        "forces": {"ev/angstrom": 1., "mev/angstrom": .001},
        "stress": {"gpa": 1., "ev/angstrom3": GPA_PER_EV_A3}
    }
    if u not in scales[prop]:
        hint = " 总能量单位需要每帧原子数。" if prop == "energy" else ""
        raise ValueError(f"{prop} 的单位 {unit!r} 无法换算。{hint}")
    return scales[prop][u]


def _distinct_ids(raw):
    ids = tuple(str(x).strip() for x in raw)
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("结构 ID 列表为空、缺失或重复。")
    return ids


def _positive_counts(raw, n):
    values = np.asarray(raw)
    if values.shape != (n,) or values.dtype.kind not in "iu" or np.any(values <= 0):
        raise ValueError("结构数和原子数记录不匹配，或原子数不是正整数。")
    return values.astype(np.int64, copy=False)


def _file_indices(ids):
    parts = [key.rpartition("#") for key in ids]
    prefixes = {prefix for prefix, _, _ in parts}
    if len(prefixes) != 1 or not all(prefix and sep and index.isdecimal() for prefix, sep, index in parts):
        return None
    indices = tuple(int(index) for _, _, index in parts)
    return indices if len(set(indices)) == len(indices) else None


def _test_sha(path, ids, native):
    record = read_test_record(path, ids, native)
    return record.sha256 if record else None


def _npz(path, props):
    with np.load(path, allow_pickle=False) as z:
        native = "frame_ids" in z
        raw_ids = z["frame_ids" if native else "ids"]
        if raw_ids.ndim != 1:
            raise ValueError("结构 ID 应为一维数组。")
        ids = _distinct_ids(raw_ids)
        n = len(ids)
        atoms = _positive_counts(z["natoms" if native else "numbers_counts"], n)
        meta = json.loads(z["metadata_json"].item())
        if native:
            indices = z["frame_indices"]
            if (indices.shape != (n,) or indices.dtype.kind not in "iu" or indices.min() < 0
                    or len(np.unique(indices)) != n):
                raise ValueError("原始结构序号缺失、重复或无效。")
            indices = tuple(map(int, indices))
            status = z["status"]
            if status.shape != (n,) or not np.all(status == "success"):
                raise ValueError("存在未成功的预测结构。")
            source_rows = meta.get("source_metadata", [])
            if source_rows and (len(source_rows) != n or any(
                    row.get("frame_id", key) != key for row, key in zip(source_rows, ids))):
                raise ValueError("来源记录与结构 ID 不匹配。")
            sources = tuple(str(row.get("source_test_set") or "") for row in source_rows) or ("",) * n
            units = meta["units"]
        else:
            indices = _file_indices(ids)
            if (meta.get("status", "complete") != "complete" or meta.get("failed")
                    or int(meta.get("total",n)) != n):
                raise ValueError("预测缓存未完成、有失败记录或帧数不足。")
            sources = ("",) * n
            units = {k: meta.get(v) for k,v in (("energy","energy_unit"),("forces","force_unit"),("stress","stress_unit"))}
        order = meta.get("stress_order", [])
        if isinstance(order, str):
            order = order.replace(",", " ").split()
        if "stress" in props and (set(order) != set(VOIGT) or len(order) != 6
                                  or meta.get("stress_sign") != "tensile_positive"):
            raise ValueError("应力必须有完整六分量及拉伸为正的符号记录。")
        values = {}
        for prop in props:
            shape = {"energy": (n,), "forces": (int(atoms.sum()),3), "stress": (n,6)}[prop]
            ref, pred = [np.asarray(z[f"{prefix}_{prop}"], dtype=float) for prefix in ("reference","predicted")]
            if ref.shape != shape or pred.shape != shape:
                raise ValueError(f"{prop} 参考值和预测值均应为 {shape}。")
            scale = _scale(prop, units[prop], natoms=atoms)
            if prop == "stress":
                permutation = [order.index(k) for k in VOIGT]
                ref, pred = ref[:,permutation], pred[:,permutation]
            pair = np.stack((ref*scale, pred*scale),axis=-1)
            if not np.isfinite(pair).all():
                raise ValueError(f"{prop} 存在非有限值。")
            if prop == "forces":
                values[prop] = np.split(pair.reshape(-1,2), 3*np.cumsum(atoms[:-1]))
            else:
                values[prop] = list(pair.reshape(n,-1,2))
        record = read_test_record(path, ids, native)
        return Frames(ids,tuple(map(int,atoms)),sources,values,indices,native,
                      record.sha256 if record else None,record)


def _component(prop, token):
    if prop == "stress" and token in VOIGT:
        return VOIGT.index(token)
    if not token.isdecimal():
        raise ValueError(f"{prop} 的 component 应为从 0 开始的整数。")
    return int(token)


def _csv(path, props):
    records, sources, counts, models, subsets = {}, {}, {}, set(), set()
    with path.open(encoding="utf-8-sig",newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"structure_id","property","component","reference","prediction","units"}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError("CSV 缺少列：" + ", ".join(sorted(missing)))
        for line, row in enumerate(rows,2):
            key, prop = row["structure_id"].strip(), row["property"].strip()
            if not key:
                raise ValueError(f"CSV 第 {line} 行缺少结构 ID。")
            # Retain IDs even if this line carries an unrequested quantity, so incomplete frames are detected.
            frame = records.setdefault(key,{})
            models.add((row.get("model") or "").strip())
            subsets.add((row.get("test_subset") or "").strip())
            if len(models) > 1 or len(subsets) > 1:
                raise ValueError("一个 CSV 只能包含一个模型和一个测试集，请先按 model 和 test_subset 拆分。")
            source = (row.get("source") or row.get("source_test_set") or "").strip()
            if source and sources.setdefault(key,source) != source:
                raise ValueError(f"结构 {key} 的来源记录不一致。")
            count = (row.get("n_atoms") or "").strip()
            if count and (not count.isdecimal() or int(count) <= 0 or counts.setdefault(key,int(count)) != int(count)):
                raise ValueError(f"结构 {key} 的 n_atoms 不是一致的正整数。")
            if prop not in props:
                continue
            column = frame.setdefault(prop,{})
            idx = _component(prop,row["component"].strip())
            if idx in column:
                raise ValueError(f"重复行：{key} / {prop} / {idx}。")
            scale = _scale(prop,row["units"],natoms=counts.get(key))
            column[idx] = (float(row["reference"])*scale,float(row["prediction"])*scale)
    ids = _distinct_ids(records)
    values = {p: [] for p in props}
    for key, frame in records.items():
        for prop in props:
            group = frame.get(prop,{})
            if not group or min(group)!=0 or max(group)!=len(group)-1:
                raise ValueError(f"结构 {key} 的 {prop} 分量缺失或不连续。")
            count = len(group)
            if ((prop == "energy" and count!=1) or (prop=="stress" and count!=6)
                    or (prop=="forces" and (count%3 or counts.setdefault(key,count//3)!=count//3))):
                raise ValueError(f"结构 {key} 的 {prop} 分量数量异常。")
            arr = np.array([group[i] for i in range(count)],dtype=float)
            if not np.isfinite(arr).all():
                raise ValueError(f"结构 {key} 的 {prop} 存在非有限值。")
            values[prop].append(arr)
    record = read_test_record(path, ids, False)
    return Frames(ids,tuple(counts.get(key) for key in ids),tuple(sources.get(key,"") for key in ids),
                  values,_file_indices(ids),False,record.sha256 if record else None,record)


def _alignment(first, model, props, *, verification_cache=None, identity_audit=None):
    equivalent = False
    if first.test_sha and model.test_sha and first.test_sha != model.test_sha:
        try:
            evidence = verify_equivalence(first, model, _scale,
                                          verification_cache if verification_cache is not None else {})
        except (ValueError, OSError, ImportError) as exc:
            raise ValueError(f"测试集文件哈希不同，物理数据等价核验未通过：{exc}") from exc
        equivalent = True
        if identity_audit is not None:
            identity_audit.append(evidence)
    if set(first.ids) == set(model.ids):
        target, index = first.ids, model.ids
    elif (first.indices is not None and model.indices is not None and set(first.indices)==set(model.indices)):
        shared_hash = first.test_sha and first.test_sha == model.test_sha
        mixed_formats = first.indexed_by_native_frame != model.indexed_by_native_frame
        if not shared_hash and not mixed_formats and not equivalent:
            raise ValueError("结构 ID 不同，且运行记录未证明来源于同一测试文件。")
        if not shared_hash and not equivalent and set(props) != set(PROPERTIES):
            raise ValueError("两种编号不同，需提供同测试集哈希的运行记录或同时核对能量、力和应力。")
        target, index = first.indices, model.indices
    else:
        raise ValueError("各模型结构 ID 或覆盖范围不匹配。")
    lookup = {key:i for i,key in enumerate(index)}
    return [lookup[key] for key in target]


def load_models(paths, properties=PROPERTIES, *, identity_audit=None):
    """Return {property: PropertyData}; all values ordered by first model's frame IDs.

    Energy is in eV/atom, forces in eV/Å, tensile-positive stress in GPa.
    Coordinates are matched by structure ID and component. When native ID schemes
    differ, use recorded frame indices and verify references plus checksum if available.
    """
    props = tuple(properties)
    if not props or len(props)!=len(set(props)) or set(props).difference(PROPERTIES):
        raise ValueError("properties 须选 energy、forces、stress 中的一项或多项。")
    first = None
    verification_cache = {}
    preds = {prop: [] for prop in props}
    for path in map(Path,paths):
        try:
            if path.suffix.lower() == ".npz":
                model = _npz(path, props)
            elif path.suffix.lower() == ".csv":
                model = _csv(path, props)
            else:
                raise ValueError("请选择 NPZ 或 CSV 文件。")
            if first is None:
                first = model
                paths_first = path
                sources = list(first.sources)
                known_counts = list(first.counts)
            before = len(identity_audit) if identity_audit is not None else 0
            order = _alignment(first,model,props, verification_cache=verification_cache,
                               identity_audit=identity_audit)
            if identity_audit is not None and len(identity_audit) > before:
                identity_audit[-1].update(left_prediction=str(paths_first), right_prediction=str(path))
            for i,j in enumerate(order):
                count, source = model.counts[j], model.sources[j]
                if count is not None and known_counts[i] is not None and known_counts[i]!=count:
                    raise ValueError(f"结构 {first.ids[i]} 原子数不匹配。")
                if known_counts[i] is None:
                    known_counts[i] = count
                if source and sources[i] and sources[i]!=source:
                    raise ValueError(f"结构 {first.ids[i]} 来源不一致。")
                if source:
                    sources[i] = source
            for prop in props:
                ordered = []
                for i,j in enumerate(order):
                    ref = first.values[prop][i][:,0]
                    actual = model.values[prop][j]
                    if model is not first and (ref.size!=len(actual) or
                                              not np.allclose(ref,actual[:,0],rtol=1e-10,atol=1e-11)):
                        raise ValueError(f"结构 {first.ids[i]} 的 {prop} 参考值或分量数量不一致。")
                    ordered.append(actual[:,1])
                preds[prop].append(np.concatenate(ordered))
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if first is None:
        raise ValueError("至少需要一个预测文件。")
    result = {}
    for prop, columns in first.values.items():
        ref = np.concatenate([pair[:,0] for pair in columns])
        groups = np.repeat(sources,[len(pair) for pair in columns])
        result[prop] = PropertyData(ref,tuple(preds[prop]),groups,len(first.ids))
    return result

