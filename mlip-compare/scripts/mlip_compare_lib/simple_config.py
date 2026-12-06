"""Expand optional shortcuts into the existing configuration without guessing."""
import copy
import hashlib
import json
import shlex
from pathlib import Path

from .config import ConfigError, _identifier


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _patch(base, override):
    if isinstance(base, dict) and isinstance(override, dict):
        result = copy.deepcopy(base)
        for key, value in override.items():
            result[key] = _patch(result[key], value) if key in result else copy.deepcopy(value)
        return result
    if isinstance(base, list) and isinstance(override, list):
        result = copy.deepcopy(base)
        for index, value in enumerate(override):
            if index < len(result):
                result[index] = _patch(result[index], value)
            else:
                result.append(copy.deepcopy(value))
        return result
    return copy.deepcopy(override)


def _file(value, root):
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("请填写有效的模型或测试集路径。")
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_file():
        raise ConfigError(f"找不到文件：{path}")
    return path


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _training_record(model):
    run = model.parent.parent
    manifest_file = run / "manifest.json"
    resolved_file = run / "config_resolved.json"
    if model.parent.name != "models" or not manifest_file.is_file() or not resolved_file.is_file():
        return None
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    final = manifest.get("final_model") or {}
    if manifest.get("status") != "complete" or Path(final.get("path", "")).name != model.name:
        return None
    if final.get("sha256") != _sha(model) or manifest.get("resolved_config_sha256") != _sha(resolved_file):
        raise ConfigError("训练清单与模型或训练配置的校验值不一致，请检查来源。")
    resolved = json.loads(resolved_file.read_text(encoding="utf-8"))
    training = resolved.get("training", {})
    if not isinstance(training, dict) or "foundation_model_elements" not in training:
        return None
    dataset = {}
    for key, filename, field in (("pool", "pool.xyz", "path"), ("train", "train.xyz", "fit_path"),
                                  ("valid", "valid.xyz", "valid_path"), ("frame_map", "frame_map.csv", "split_record")):
        record = manifest.get("frame_map") if key == "frame_map" else manifest.get("data", {}).get(key)
        path = run / "inputs" / filename
        if not isinstance(record, dict) or not path.is_file() or record.get("sha256") != _sha(path):
            raise ConfigError(f"训练清单中的 {filename} 缺失或校验不一致。")
        dataset[field] = str(path)
    dataset["N"] = manifest["data"]["pool"]["frames"]
    if (manifest["data"]["train"]["frames"] + manifest["data"]["valid"]["frames"] != dataset["N"]):
        raise ConfigError("训练和验证数量与训练池记录不一致。")
    return dataset, resolved, manifest_file


def _conventions(path):
    choices = {"energy_key": ("REF_energy", "energy"),
               "forces_key": ("force", "forces", "REF_forces"),
               "stress_key": ("REF_stress", "stress")}
    common = None
    units = {}
    count = 0
    def headers():
        with path.open(encoding="utf-8-sig") as stream:
            while True:
                line = stream.readline()
                if not line:
                    return
                if not line.strip():
                    continue
                if not line.strip().isdigit() or int(line) < 1:
                    raise ConfigError(f"测试集 {path} 的原子数格式有误。")
                count = int(line)
                header = {}
                for token in shlex.split(stream.readline()):
                    key, sep, value = token.partition("=")
                    if sep:
                        header[key] = value
                for _ in range(count):
                    if not stream.readline().strip():
                        raise ConfigError(f"测试集 {path} 中的结构不完整。")
                yield header
    for info in headers():
        count += 1
        columns = info.get("Properties", "").split(":")
        vector_names = {columns[i] for i in range(0, len(columns) - 2, 3)
                        if columns[i+1:i+3] == ["R", "3"]}
        present = {key: {name for name in names if name in (vector_names if key == "forces_key" else info)}
                   for key, names in choices.items()}
        common = present if common is None else {key: common[key] & present[key] for key in choices}
        for key in ("energy_unit", "forces_unit", "stress_unit", "stress_sign", "energy_reference"):
            value = info.get(key)
            if key == "forces_unit":
                value = value or info.get("force_unit")
            if key == "energy_reference" and not value and info.get("source_file") in ("OUTCAR", "vasprun.xml") and info.get("energy_kind") in ("free", "sigma0"):
                value = "absolute"
            units.setdefault(key, set()).add(value)
    if not count:
        raise ConfigError(f"测试集没有结构：{path}")
    result = {key: next(iter(values)) for key, values in common.items() if len(values) == 1}
    result.update({key: next(iter(values)) for key, values in units.items() if len(values) == 1 and None not in values})
    return result


def _infer_model(model, identifier, source_id):
    row = {"id": identifier, "file": str(model)}
    record = _training_record(model)
    if record:
        dataset, resolved, manifest = record
        row.update(type="mace", backend="mace_torch", trusted=True, device="cpu", dtype="float64",
                   method=source_id, N=dataset["N"], seed=resolved.get("training", {}).get("seed"),
                   provenance=str(manifest))
        return row, {"id": source_id, "label": source_id, "train_sets": [dataset]}
    try:
        with model.open(encoding="utf-8") as stream:
            head = stream.readline(512).split()
        if len(head) >= 3 and head[0] in ("nep3", "nep4", "nep5") and head[1].isdigit():
            row["type"] = "nep"
    except (UnicodeError, OSError):
        pass
    return row, None


def _model_settings(settings, ids):
    """For multi-model INPUT, names (or list positions) bind settings to known rows."""
    if not isinstance(settings, list) or any(not isinstance(s, dict) for s in settings):
        raise ConfigError("models 参数需要是对象列表。")
    if any("file" in s for s in settings):
        raise ConfigError("请仅在 inputs.models 中填写模型文件路径。")
    keyed = ["id" in s for s in settings]
    if any(keyed) and not all(keyed):
        raise ConfigError("models 参数列表请全部按 id 指定，或全部按 INPUT 顺序指定。")
    keys = [s["id"] for s in settings] if any(keyed) else ids[:len(settings)]
    if (len(settings) > len(ids) or any(not _identifier(k) or k not in ids for k in keys)
            or len(keys) != len(set(keys))):
        raise ConfigError("models 参数列表含有重复或未知 id，或参数项多于 inputs.models。")
    by_id = dict(zip(keys, settings))
    return [by_id.get(identifier, {}) for identifier in ids]


def _expand_model_list(entries, settings, overrides, methods, root):
    if not isinstance(methods, list) or any(not isinstance(m, dict) for m in methods):
        raise ConfigError("methods 必须为训练来源列表。")
    explicit = [m.get("id") for m in methods]
    generated = set()
    rows = []
    for entry, default, override in zip(entries, settings, overrides):
        attrs = _patch(_patch(default, entry), override)
        identifier = attrs["id"]
        source_id = attrs.get("method", f"source_{identifier}")
        model = _file(entry["file"], root)
        row, source = _infer_model(model, identifier, source_id)
        if source is None and attrs.get("method") is not None and attrs["method"] not in explicit:
            raise ConfigError(f"模型 {identifier!r} 没有可验证的训练清单，请在 methods 显式声明 "
                              f"其训练来源 {attrs['method']!r} 和训练池。")
        if source:
            if source_id in explicit and "method" not in attrs:
                raise ConfigError(f"{identifier} 的自动训练来源 {source_id} 与显式来源同名，"
                                  "请指定该模型的 method。")
            if source_id not in explicit:
                if not _identifier(source_id) or source_id in generated:
                    raise ConfigError(f"{identifier} 训练来源 ID 无效或被多个模型共用。"
                                      "共用时请在 methods 明确填写该来源的训练池。")
                generated.add(source_id)
                methods.append(source)
        row = _patch(row, attrs)
        row["file"] = str(model)
        rows.append(row)
    return rows


def _parameters(path):
    """Read a parameter file without accepting duplicate keys or task paths."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        loader.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError("参数文件的字段名称须为文字。")
            if key in result:
                raise ConfigError(f"参数文件包含重复字段：{key}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        content = path.read_bytes()
        data = yaml.load(content.decode("utf-8-sig"), Loader=Loader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"无法读取参数文件 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("参数文件需要是 YAML 对象。")
    forbidden = {"model", "test_set", "test_sets", "output", "output_root", "skill", "parameters", "inputs", "groups"}
    if forbidden & data.keys():
        raise ConfigError("参数文件只能设置计算参数。模型、测试集、输出及 Skill 路径请写在 INPUT。")
    for section in (data, data.get("overrides", {})):
        if not isinstance(section, dict):
            raise ConfigError("参数文件的 overrides 须为对象。")
        if "models" in section and not isinstance(section["models"], list):
            raise ConfigError("参数文件中的 models 须为列表。")
        for item in section.get("models", []):
            if isinstance(item, dict) and "file" in item:
                raise ConfigError("模型路径请写在 INPUT，参数文件只设置模型参数。")
        if {"model", "test_set", "test_sets", "output", "output_root", "parameters", "inputs", "groups"} & section.keys():
            raise ConfigError("模型、测试集与输出请写在 INPUT。")
    return data, hashlib.sha256(content).hexdigest()


def expand(data, root):
    """Use shortcuts only when present; explicit standard fields always win."""
    if not isinstance(data, dict) or not any(k in data for k in ("model", "test_set", "output", "overrides", "inputs", "parameters")):
        return data
    root = Path(root)
    supplied = copy.deepcopy(data)
    skill = supplied.pop("skill", None)
    if skill is not None and skill != "mlip-compare":
        raise ConfigError("此 INPUT 的 skill 须为 mlip-compare。")
    inputs = supplied.pop("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) - {"model", "models", "test_set"}:
        raise ConfigError("预测 INPUT 的 inputs 支持 model 或 models，以及 test_set。")
    entries = None
    if "models" in inputs:
        entries = inputs.pop("models")
        if "model" in inputs or "model" in supplied or "models" in supplied:
            raise ConfigError("inputs.models 与 model 或顶层 models 不能同时指定。")
        if not (isinstance(entries, list) and entries and all(isinstance(e, dict)
                and _identifier(e.get("id")) and isinstance(e.get("file"), str)
                and e["file"].strip() for e in entries)):
            raise ConfigError("inputs.models 需要非空列表，每项填写 id 和 file，可选 label。")
        ids = [e["id"] for e in entries]
        if len(set(ids)) != len(ids):
            raise ConfigError("inputs.models 的 id 重复。")
        if not inputs.get("test_set", supplied.get("test_set")):
            raise ConfigError("请用 test_set 指定 inputs.models 共用的一份测试文件。")
        settings = [{} for _ in entries]
    for key, value in inputs.items():
        if key in supplied and supplied[key] != value:
            raise ConfigError(f"INPUT 重复指定了不同的 {key} 路径。")
        supplied[key] = value
    parameter_ref = supplied.pop("parameters", None)
    if parameter_ref is not None:
        parameter_path = _file(parameter_ref, root)
        parameters, parameter_sha = _parameters(parameter_path)
        device = parameters.pop("device", None)
        dtype = parameters.pop("dtype", None)
        model_settings = {key: value for key, value in (("device", device), ("dtype", dtype)) if value is not None}
        models = parameters.pop("models", None)
        if model_settings or models is not None:
            parameter_overrides = parameters.setdefault("overrides", {})
            if not isinstance(parameter_overrides, dict):
                raise ConfigError("参数文件的 overrides 须为对象。")
            if models is not None and not isinstance(models, list):
                raise ConfigError("参数文件中的 models 须为列表。")
            if entries is None:
                selected_models = _patch([model_settings], models or [])
                parameter_overrides["models"] = _patch(selected_models, parameter_overrides.get("models", []))
            else:
                layers = _model_settings(models or [], ids)
                patches = _model_settings(parameter_overrides.pop("models", []), ids)
                parameter_overrides["models"] = [
                    dict(_patch(_patch(model_settings, layer), patch), id=identifier)
                    for identifier, layer, patch in zip(ids, layers, patches)]
        # Resolve any explicitly declared training source or executable relative
        # to the parameter file rather than to the referring INPUT.
        from .config import resolve_paths
        normalized = resolve_paths(parameters, parameter_path.parent)
        for key in ("output_root", "analysis"):
            if key not in parameters:
                normalized.pop(key, None)
        parameters = normalized
        if isinstance(parameters.get("overrides"), dict):
            original_overrides = parameters["overrides"]
            normalized_overrides = resolve_paths(original_overrides, parameter_path.parent)
            for key in ("output_root", "analysis"):
                if key not in original_overrides:
                    normalized_overrides.pop(key, None)
            parameters["overrides"] = normalized_overrides
        if entries is not None:
            settings = _model_settings(parameters.get("overrides", {}).pop("models", []), ids)
        supplied = _patch(parameters, supplied)
        supplied["_parameter_files"] = [{"path": str(parameter_path), "sha256": parameter_sha}]
    model_ref = supplied.pop("model", None)
    test_ref = supplied.pop("test_set", None)
    output = supplied.pop("output", None)
    reference_units = supplied.pop("reference_units", {})
    if not isinstance(reference_units, dict):
        raise ConfigError("reference_units 必须是配置对象。")
    overrides = supplied.pop("overrides", {})
    if not isinstance(overrides, dict):
        raise ConfigError("overrides 必须是配置对象。")
    if entries is not None:
        methods = supplied.get("methods", [])
        if "methods" in overrides:
            methods = _patch(methods, overrides.pop("methods"))
        supplied["models"] = _expand_model_list(entries, settings, _model_settings(overrides.pop("models", []), ids),
                                                 methods, root)
        supplied["methods"] = methods
    if model_ref is not None and "models" in supplied:
        raise ConfigError("请使用 model 或 models 指定模型。多个模型请使用完整的 models 列表。")
    if test_ref is not None and "test_sets" in supplied:
        raise ConfigError("请使用 test_set 或 test_sets 指定测试集。多个测试集请使用完整的 test_sets 列表。")
    if output is not None and "output_root" not in supplied:
        supplied["output_root"] = output
    inferred = {"output_root": "./compare_results",
                "analysis": {"threads": 1, "bootstrap": {"n_resamples": 1000, "seed": 12345, "unit": "structure"},
                             "thresholds": {}, "generation_seed_key": None,
                             "near_duplicate": {"round_decimals": 6}}}
    unit_issues = []
    if test_ref is not None and "test_sets" not in supplied:
        test = _file(test_ref, root)
        inferred["test_sets"] = [{"id": "test", "label": test.name, "path": str(test),
                                   "kind": "in_distribution_candidate", "in_distribution_methods": []}]
        detected = _conventions(test)
        for key, expected in (("energy_unit", "eV"), ("forces_unit", "eV/angstrom")):
            actual = reference_units.get(key, detected.get(key))
            if actual != expected:
                unit_issues.append(f"reference_units.{key}：当前为 {actual or '未声明'}，程序需要 {expected}")
            detected.pop(key, None)
        inferred["conventions"] = detected
    if model_ref is not None and "models" not in supplied:
        model = _file(model_ref, root)
        inferred_model, method = _infer_model(model, "model", "training_source")
        inferred["models"] = [inferred_model]
        if method:
            inferred["methods"] = [method]
    result = _patch(_merge(inferred, supplied), overrides)
    missing = unit_issues
    if "methods" not in result or entries is not None and not result["methods"]:
        missing.append("methods：训练来源与训练池（请在高级配置中提供 methods）")
    for model in result.get("models", []):
        for key in ("type", "backend", "method", "N"):
            if key in ("method", "N") and str(model.get("type", "")).lower() == "mace_mp0_zeroshot":
                continue
            if model.get(key) is None:
                missing.append(f"模型 {model.get('id')!r} 的 {key}（模型类型、后端或训练来源需要明确填写）")
        if str(model.get("type", "")).lower().startswith("mace") and model.get("trusted") is not True:
            missing.append("models 中 trusted：请确认模型来源可信")
    for key in ("energy_key", "forces_key", "stress_key", "stress_unit", "stress_sign", "energy_reference"):
        if not result.get("conventions", {}).get(key):
            missing.append(f"conventions.{key}（请根据数据来源填写）")
    if missing:
        raise ConfigError("需要补充以下信息：\n- " + "\n- ".join(missing))
    return result
