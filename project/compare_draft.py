"""Build a local mlip-compare job preview from named files. Saving is a separate operation."""
import hashlib
import io
import json
from pathlib import Path
import shlex

from paths import local_path, resolve_path
from transfers import check_upload, receive_file


TEMPLATE = Path(__file__).resolve().parent.parent / "mlip-compare" / "compare.example.yaml"
LABELS = {"model": "MACE 模型", "test": "测试集", "pool": "训练和验证的完整数据池"}


def _destination(folder, config):
    folder = local_path(folder)
    if not isinstance(config, str) or not config.strip():
        raise ValueError("请指定 YAML 文件名。")
    raw = Path(config.replace("\\", "/"))
    parent = resolve_path(raw.parent, base=folder, strict=True)
    if not parent.is_relative_to(folder) or raw.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("配置必须是目标目录内的 YAML 文件。")
    check_upload(parent, raw.name)
    return parent / raw.name


def _input(inputs, key, folder):
    value = inputs.get(key)
    if not value:
        raise ValueError(f"请指定{LABELS[key]}文件路径。")
    path = resolve_path(value, base=folder)
    if not path.is_file():
        raise ValueError(f"找不到{LABELS[key]}文件：{path}")
    return path


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def _record(path):
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"找不到或无法读取来源记录 {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"来源记录格式异常：{path}")
    return data


def _verify(path, record):
    expected = record.get("sha256") if isinstance(record, dict) else None
    if not expected or not path.is_file() or _digest(path) != expected:
        raise ValueError(f"文件与训练完成清单的 SHA-256 记录不一致：{path}")


def _frames(path):
    """Read frame boundaries and extxyz metadata only. The skill validates numerical data."""
    count = 0
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            count += 1
            if not line.strip().isdecimal() or int(line) < 1:
                raise ValueError(f"{path} 的第 {count} 个结构缺少原子数。")
            atoms = int(line)
            header = {}
            for token in shlex.split(stream.readline()):
                key, sep, value = token.partition("=")
                if sep:
                    header[key] = value
            for _ in range(atoms):
                if not stream.readline().strip():
                    raise ValueError(f"{path} 的第 {count} 个结构不完整。")
            yield atoms, header
    if not count:
        raise ValueError(f"数据文件为空：{path}")


def _training(model, inputs, folder):
    run = model.parent.parent
    manifest_path = run / "manifest.json"
    if model.parent.name == "models" and manifest_path.is_file():
        manifest = _record(manifest_path)
        final = manifest.get("final_model") or {}
        if (manifest.get("status") != "complete" or
                Path(final.get("path") or "").name != model.name):
            raise ValueError("请选择已完成微调运行的 manifest.json 中登记的最终 .model 权重。")
        _verify(model, final)
        cfg_path = run / "config_resolved.json"
        _verify(cfg_path, {"sha256": manifest.get("resolved_config_sha256")})
        cfg = _record(cfg_path)
        dataset = {}
        for key, name, field in (("pool", "pool.xyz", "path"), ("train", "train.xyz", "fit_path"),
                                 ("valid", "valid.xyz", "valid_path"), ("frame_map", "frame_map.csv", "split_record")):
            record = manifest.get("frame_map") if key == "frame_map" else manifest.get("data", {}).get(key)
            path = run / "inputs" / name
            _verify(path, record)
            dataset[field] = str(path)
        dataset["N"] = manifest["data"]["pool"]["frames"]
        fit_count = manifest["data"]["train"]["frames"]
        valid_count = manifest["data"]["valid"]["frames"]
        if (not all(type(n) is int and n > 0 for n in (dataset["N"], fit_count, valid_count)) or
                fit_count + valid_count != dataset["N"]):
            raise ValueError("训练清单的训练、验证及完整数据池结构数不一致。")
        if inputs.get("pool") and _input(inputs, "pool", folder) != Path(dataset["path"]):
            raise ValueError("所选训练池与本模型完成清单所记录的训练池不同。")
        first_atoms, _ = next(_frames(Path(dataset["path"])))
        return dataset, cfg["training"], cfg["data"], model.stem, first_atoms, fit_count, str(manifest_path)

    if inputs.get("trusted") is not True:
        raise ValueError("未找到对应的训练完成清单。请指定完整训练池，并明确确认这是来源可信的本机 MACE 权重。")
    pool = _input(inputs, "pool", folder)
    rows = _frames(pool)
    first_atoms, _ = next(rows)
    dataset = {"path": str(pool), "N": 1 + sum(1 for _ in rows)}
    return dataset, {}, {}, model.stem, first_atoms, None, "由用户明确指定模型与训练池"


def _test_conventions(test, inputs, training):
    sidecar = test.with_name(test.stem + "_provenance.json")
    source = _record(sidecar) if sidecar.is_file() else {}
    claimed_hash = source.get("outputs", {}).get(test.name, {}).get("sha256")
    if claimed_hash:
        if claimed_hash != _digest(test):
            raise ValueError(f"测试集与来源记录不一致，请核对 {sidecar}。")
    else:
        source = {}
    refs = source.get("reference_conventions", {})
    aliases = {"energy_key": ("REF_energy", "energy"), "forces_key": ("force", "forces", "REF_forces"),
               "stress_key": ("REF_stress", "stress")}
    keys = {}
    units = {"energy_unit": "eV", "forces_unit": "eV/angstrom", "stress_unit": "eV/angstrom^3",
             "stress_sign": "tensile_positive", "energy_reference": "absolute"}
    vasp_kind = inputs.get("vasp_energy_kind") or refs.get("energy_kind") or None
    seen_kinds = set()
    count = 0
    for count, (_, header) in enumerate(_frames(test), 1):
        columns = header.get("Properties", "").split(":")
        vectors = {columns[k] for k in range(0, len(columns) - 2, 3)
                   if columns[k + 1:k + 3] == ["R", "3"]}
        for field, defaults in aliases.items():
            labels = vectors if field == "forces_key" else header
            if field not in keys:
                chosen = inputs.get(field) or refs.get(field)
                if not chosen:
                    chosen = next((s for s in (training.get(field), *defaults) if s and s in labels), None)
                keys[field] = chosen
            if keys[field] not in labels:
                raise ValueError(f"测试集第 {count} 个结构缺少 {field} 对应的字段 {keys[field] or ''}。请核实参考字段名。")
        kind = header.get("energy_kind") or vasp_kind
        seen_kinds.add(kind)
        if kind and (kind not in ("free", "sigma0") or (vasp_kind and kind != vasp_kind)):
            raise ValueError(f"第 {count} 个结构的能量定义与指定的 VASP 参考能量不符。")
        for key, canonical in units.items():
            if key == "energy_reference":
                declared = header.get(key)
                if not declared and kind in ("free", "sigma0") and (
                        header.get("source_file") in ("OUTCAR", "vasprun.xml") or
                        "total" in str(refs.get("energy", "")).lower()):
                    declared = "absolute"
            elif key == "forces_unit":
                declared = header.get("forces_unit") or header.get("force_unit")
            else:
                declared = header.get(key)
            if declared and inputs.get(key) and inputs[key] != declared:
                raise ValueError(f"第 {count} 个结构记录的 {key}={declared} 与指定值不同。")
            value = declared or inputs.get(key)
            if value != canonical:
                raise ValueError(f"第 {count} 个结构的 {key}={value or '未声明'}。请核实来源，"
                                 f"本预测配置需要 {canonical}。")
    if len(seen_kinds) > 1:
        raise ValueError("各结构的能量定义不一致，请核对数据。")
    conv = {**keys, "stress_unit": units["stress_unit"], "stress_sign": units["stress_sign"],
            "energy_reference": units["energy_reference"]}
    if seen_kinds != {None}:
        conv["vasp_energy_kind"] = next(iter(seen_kinds))
    notes = source.get("notes", [])
    historical_overlap = isinstance(notes, list) and any(
        "known ase training/test overlap" in str(note).lower() for note in notes)
    return conv, count, historical_overlap


def preview(folder, config, inputs):
    """Read selected local files; return the exact text for subsequent user approval."""
    import yaml
    folder = local_path(folder)
    path = _destination(folder, config)
    model = _input(inputs, "model", folder)
    test = _input(inputs, "test", folder)
    if model.suffix.lower() != ".model" or test.suffix.lower() not in (".xyz", ".extxyz"):
        raise ValueError("此草稿支持 MACE 的 .model 权重与带参考值的 .xyz 或 .extxyz 测试集。")
    dataset, training, data, name, first_atoms, fit_count, provenance = _training(model, inputs, folder)
    conv, frames, historical_overlap = _test_conventions(test, inputs, data)
    device = inputs.get("device") or training.get("device", "cpu")
    if device not in ("cuda", "cpu"):
        raise ValueError("device 应为 cuda 或 cpu。")
    seed = inputs.get("seed")
    if seed in (None, ""):
        seed = training.get("seed")
    if isinstance(seed, str) and seed.isdecimal():
        seed = int(seed)
    if seed is not None and (type(seed) is not int or seed < 0 or
                             ("seed" in training and seed != training["seed"])):
        raise ValueError("训练种子应为有记录的非负整数，与训练完成记录保持一致。")
    cfg = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8-sig"))
    method = inputs.get("method") or "training_source"
    if not isinstance(method, str) or not method.strip() or method in (".", "..") or any(
            ch in method for ch in ("/", "\\", "\x00", "\n", "\r")):
        raise ValueError("请核对训练来源名称。")
    cfg["test_sets"][0].update(label=test.name, path=str(test))
    cfg["methods"][0].update(id=method, label=method if inputs.get("method") else f"{name} 训练池",
                             train_sets=[dataset])
    cfg["models"][0].update(id=name, file=str(model), method=method, N=dataset["N"], seed=seed,
                            device=device, provenance=provenance)
    cfg["conventions"] = conv
    if fit_count is not None:
        cfg["analysis"]["train_fraction"] = fit_count / dataset["N"]
    cfg["analysis"]["selfcheck"] = {"max_atoms": first_atoms}
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    summary = f"{frames} 个测试结构，训练池 {dataset['N']} 个结构，设备 {device}。来源：{provenance}。"
    if historical_overlap:
        summary += " 测试集来源记录提示历史 ASE 训练集与测试集有重叠。本次还需由 Skill 核查，重叠检查保持开启。"
    return {"path": str(path), "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "summary": summary, "frames": frames}


def save(folder, config, draft):
    """Publish the server-retained approved bytes without replacing a file."""
    path = _destination(folder, config)
    content = draft["text"].encode("utf-8")
    if str(path) != draft.get("path") or hashlib.sha256(content).hexdigest() != draft.get("sha256"):
        raise ValueError("草稿内容或目标路径已变化，请重新预览。")
    return receive_file(path.parent, path.name, io.BytesIO(content), len(content))
