"""Validate external NEP/MACE training files and derive only managed run paths.

No checkpoint is loaded and no training/GPU operation is performed here.
MACE parser verification is optional and uses the selected Python environment.
"""
import ast
import copy
import hashlib
import math
from pathlib import Path
import re
import tempfile


ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba "
            "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb "
            "Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh "
            "Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
ATOMIC_NUMBERS = {symbol: index + 1 for index, symbol in enumerate(ELEMENTS)}
MACE_REQUIRED = {"max_num_epochs", "lr", "optimizer", "batch_size", "valid_batch_size", "seed",
                 "loss", "energy_weight", "forces_weight", "patience", "default_dtype", "E0s", "device",
                 "multiheads_finetuning"}
ARCHITECTURE_KEYS = {"model", "r_max", "hidden_irreps", "num_interactions", "correlation", "max_ell",
                     "num_channels", "max_L", "num_radial_basis", "num_cutoff_basis", "interaction",
                     "interaction_first", "MLP_irreps", "radial_type", "gate", "radial_MLP",
                     "pair_repulsion", "distance_transform", "avg_num_neighbors", "mean", "std",
                     "compute_avg_num_neighbors", "use_reduced_cg", "use_so3", "apply_cutoff",
                     "embedding_specs", "edge_irreps", "use_agnostic_product", "use_edge_irreps_first",
                     "use_last_readout_only", "use_embedding_readout", "only_cueq", "scaling"}
SCRATCH_ARCHITECTURE = {"model", "r_max", "hidden_irreps", "num_interactions", "correlation", "max_ell"}
MANAGED_KEYS = {"name", "train_file", "valid_file", "test_file", "test_dir", "valid_fraction",
                "model_dir", "log_dir", "checkpoints_dir", "results_dir", "atomic_numbers",
                "energy_key", "forces_key", "stress_key", "virials_key", "dipole_key", "charges_key"}
UNSUPPORTED_KEYS = {"heads", "head", "config", "config_type_weights", "compute_stress", "compute_forces",
                    "restart_latest", "restart_from", "restart", "replay_data", "replay_num_samples",
                    "pt_train_file", "pt_valid_file", "pt_head", "foundation_model_elements",
                    "keep_isolated_atoms", "compute_dipole", "dipole_only", "enable_cueq", "enable_oeq"}
# Extra native parameters permitted in an offline structural check. Runtime mode
# additionally verifies every parameter against the installed CLI parser.
MACE_OPTIONAL = {"weight_decay", "amsgrad", "ema", "ema_decay", "swa", "start_swa", "swa_lr",
                 "swa_energy_weight", "swa_forces_weight", "scheduler", "lr_factor", "scheduler_patience",
                 "lr_scheduler_gamma", "clip_grad", "eval_interval", "num_workers", "scaling", "error_table",
                 "save_cpu", "save_all_checkpoints", "plot", "plot_frequency", "log_wandb",
                 "foundation_model", "multiheads_finetuning", "wandb", "wandb_project", "wandb_entity",
                 "wandb_name", "distributed", "pin_memory", "pair_repulsion", "compute_avg_num_neighbors"}
NEP_REQUIRED = {"type", "version", "generation", "batch", "population", "cutoff", "n_max", "basis_size",
                "l_max", "neuron", "lambda_e", "lambda_f", "lambda_v"}
NEP_OPTIONAL = {"lambda_1", "lambda_2", "type_weight", "force_delta", "seed", "save_potential",
                "output_interval", "zbl", "use_typewise_cutoff_zbl"}


def _number(value, name, *, integer=False, nonnegative=False):
    allowed = type(value) is int if integer else type(value) in (int, float)
    if not allowed or not math.isfinite(value) or (value < 0 if nonnegative else value <= 0):
        qualifier = "nonnegative" if nonnegative else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} {'integer' if integer else 'number'}")
    return value


def _jsonable(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def _yaml():
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("MACE configuration requires PyYAML in the selected Python environment") from exc
    return yaml


def _read_yaml(path):
    yaml = _yaml()

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, (str, int)):
                raise ValueError("MACE YAML mapping keys must be strings or atomic numbers")
            if key in result:
                raise ValueError("Repeated MACE YAML key: " + str(key))
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        result = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid MACE YAML: " + str(exc)) from exc
    if not isinstance(result, dict) or not result:
        raise ValueError("MACE YAML must contain a nonempty mapping")
    if any(not isinstance(key, str) for key in result):
        raise ValueError("Top-level MACE YAML keys must be strings")
    return result


def _derived(elements, experiment_id="MLIP_validation"):
    return {"name": experiment_id, "train_file": "train.xyz", "valid_file": "valid.xyz",
            "energy_key": "REF_energy", "forces_key": "force", "model_dir": "models", "log_dir": "logs",
            "checkpoints_dir": "checkpoints", "results_dir": "results",
            "atomic_numbers": repr([ATOMIC_NUMBERS[symbol] for symbol in elements])}


def _e0s(value, elements):
    if value == "average":
        return value
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("E0s must be average or an explicit element-energy dictionary") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError("E0s must be average or an explicit element-energy dictionary")
    output = {}
    for key, energy in value.items():
        if isinstance(key, str) and key in ATOMIC_NUMBERS:
            number = ATOMIC_NUMBERS[key]
        elif isinstance(key, int) and not isinstance(key, bool) and 1 <= key <= len(ELEMENTS):
            number = key
        elif isinstance(key, str) and key.isdecimal() and 1 <= int(key) <= len(ELEMENTS):
            number = int(key)
        else:
            raise ValueError("Invalid E0s element: " + repr(key))
        if type(energy) not in (int, float) or not math.isfinite(energy):
            raise ValueError("E0s energies must be finite numbers")
        if number in output:
            raise ValueError("Repeated E0s element: " + str(number))
        output[number] = float(energy)
    absent = [symbol for symbol in elements if ATOMIC_NUMBERS[symbol] not in output]
    if absent:
        raise ValueError("E0s is missing training elements: " + ", ".join(absent))
    return repr(dict(sorted(output.items())))


def _verify_mace_parser(config):
    try:
        from mace import tools
    except ImportError as exc:
        raise ValueError("Cannot import the MACE CLI parser in this Python environment") from exc
    parser = tools.build_default_arg_parser()
    supported = {key[2:]: action for key, action in parser._option_string_actions.items() if key.startswith("--")}
    unknown = sorted(set(config) - set(supported))
    if unknown:
        raise ValueError("Installed MACE does not support options: " + ", ".join(unknown))
    if "config" not in supported:
        raise ValueError("Installed MACE needs YAML/configargparse support")
    yaml = _yaml()
    with tempfile.TemporaryDirectory(prefix="mace_config_check_") as folder:
        path = Path(folder)/"config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        try:
            parsed = vars(parser.parse_args(["--config", str(path)]))
        except SystemExit as exc:
            raise ValueError("MACE rejected the external YAML configuration") from exc
    for key, expected in config.items():
        actual = parsed.get(supported[key].dest)
        if actual != expected:
            raise ValueError(f"MACE interprets {key} as {actual!r}, expected {expected!r}")
    defaults = {action.dest: _jsonable(parsed.get(action.dest)) for action in parser._actions
                if action.dest not in {supported[k].dest for k in config} | {"help", "config"}}
    return defaults, _jsonable(parsed)


def _mace(method, path, train_count, valid_count, elements, runtime_check):
    requested = _read_yaml(path)
    conflicts = sorted(set(requested) & (MANAGED_KEYS | UNSUPPORTED_KEYS))
    if conflicts:
        raise ValueError("These keys are managed or unsupported by this energy+force entry: " + ", ".join(conflicts))
    missing = MACE_REQUIRED - set(requested)
    if method == "mace":
        missing |= SCRATCH_ARCHITECTURE - set(requested)
    if missing:
        raise ValueError("External MACE YAML must explicitly set: " + ", ".join(sorted(missing)))
    unknown = sorted(set(requested) - MACE_REQUIRED - MACE_OPTIONAL - ARCHITECTURE_KEYS)
    if unknown:
        raise ValueError("Unrecognized or unsupported MACE options: " + ", ".join(unknown))
    for name in ("max_num_epochs", "batch_size", "valid_batch_size"):
        _number(requested[name], name, integer=True)
    for name in ("seed", "patience"):
        _number(requested[name], name, integer=True, nonnegative=True)
    for name in ("lr", "energy_weight", "forces_weight"):
        _number(requested[name], name)
    if requested["batch_size"] > train_count:
        raise ValueError(f"batch_size={requested['batch_size']} exceeds {train_count} training structures (drop_last)")
    if requested["valid_batch_size"] > valid_count:
        raise ValueError(f"valid_batch_size={requested['valid_batch_size']} exceeds {valid_count} validation structures")
    if requested["device"] != "cuda":
        raise ValueError("This training entry requires device: cuda and one allocated GPU")
    if requested["default_dtype"] not in ("float32", "float64"):
        raise ValueError("default_dtype must be float32 or float64")
    if requested["loss"] != "weighted":
        raise ValueError("This entry currently supports the energy+force weighted loss only")
    if not isinstance(requested["optimizer"], str) or not requested["optimizer"]:
        raise ValueError("optimizer must be a nonempty string")
    for name in ("multiheads_finetuning", "distributed"):
        if name in requested and requested[name] is not False:
            raise ValueError(name + " must be false for this single-head/single-GPU entry")
    effective = copy.deepcopy(requested)
    notes = []
    if method == "mace":
        effective["E0s"] = _e0s(requested["E0s"], elements)
        if "foundation_model" in requested:
            raise ValueError("method mace is scratch training; choose mace_mp0 to use foundation_model")
        if requested["model"] not in ("MACE", "ScaleShiftMACE"):
            raise ValueError("This energy+force entry supports model MACE or ScaleShiftMACE")
        for name in ("r_max",):
            _number(requested[name], name)
        for name in ("num_interactions", "correlation"):
            _number(requested[name], name, integer=True)
        _number(requested["max_ell"], "max_ell", integer=True, nonnegative=True)
        if not isinstance(requested["hidden_irreps"], str) or not requested["hidden_irreps"].strip():
            raise ValueError("hidden_irreps must be a nonempty string")
        notes.append("Scratch training uses the external architecture and E0s strategy; no foundation checkpoint is loaded.")
    else:
        if requested["E0s"] != "foundation":
            raise ValueError("mace_mp0 requires E0s: foundation; native fine-tuning retains checkpoint atomic energies")
        # 'foundation' is this entry's explicit policy marker, not a native CLI
        # E0s token. Omit the CLI option rather than promising an unused override.
        effective.pop("E0s")
        if "multiheads_finetuning" not in requested or requested["multiheads_finetuning"] is not False:
            raise ValueError("mace_mp0 must explicitly set multiheads_finetuning: false")
        forbidden_architecture = sorted(set(requested) & ARCHITECTURE_KEYS)
        if forbidden_architecture:
            raise ValueError("Fine-tuning architecture is loaded from the checkpoint; remove: " + ", ".join(forbidden_architecture))
        foundation = requested.get("foundation_model")
        if not isinstance(foundation, str) or not foundation.strip():
            raise ValueError("mace_mp0 requires an explicit local foundation_model path")
        checkpoint = (path.parent/Path(foundation).expanduser()).resolve()
        if not checkpoint.is_file():
            raise ValueError("Local foundation checkpoint not found: " + str(checkpoint))
        effective["foundation_model"] = str(checkpoint)
        notes.append("Native MACE loads network architecture/scaling and atomic reference energies from this checkpoint; E0s: foundation is a policy marker and is not passed as a native CLI token.")
        notes.append("No checkpoint is downloaded or loaded by the configuration check.")
    effective.update(_derived(elements))
    defaults, parsed = ({}, None)
    if runtime_check:
        defaults, parsed = _verify_mace_parser(effective)
        notes.append("Options and YAML values were parsed by the installed MACE CLI; model execution was not tested.")
    else:
        notes.append("Installed MACE parser/defaults were not checked; structural validation only.")
    report = {"requested": _jsonable(requested), "effective": _jsonable(effective), "derived": _derived(elements),
              "backend_defaults": defaults, "notes": notes, "runtime_check": runtime_check,
              "train_count": train_count, "valid_count": valid_count, "elements": elements}
    report["backend_defaults_scope"] = "Unspecified CLI parser defaults, not a claim that checkpoint/native runtime derivations retain these values."
    report["native_derived"] = ({"architecture": "foundation checkpoint", "atomic_reference_energies": "foundation checkpoint"}
                                if method == "mace_mp0" else {})
    if parsed is not None:
        report["resolved_cli"] = parsed
    return report


def _tokens_number(tokens, key, count=None, integer=False, nonnegative=False):
    if count is not None and len(tokens) != count:
        raise ValueError(f"NEP {key} requires {count} values")
    output = []
    for token in tokens:
        try:
            value = int(token) if integer else float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid NEP {key} number: {token}") from exc
        _number(value, "NEP " + key, integer=integer, nonnegative=nonnegative)
        output.append(value)
    return output


def _nep(path, train_count, valid_count, elements):
    text = path.read_text(encoding="utf-8-sig")
    entries = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        values = line.split("#", 1)[0].split()
        if not values:
            continue
        key, values = values[0], values[1:]
        if key in entries:
            raise ValueError(f"Repeated NEP keyword {key} at line {lineno}")
        if key not in NEP_REQUIRED | NEP_OPTIONAL:
            raise ValueError(f"Unsupported NEP keyword {key}; this entry handles standard energy+force training only")
        if not values and key != "use_typewise_cutoff_zbl":
            raise ValueError("Missing NEP values for " + key)
        entries[key] = values
    missing = NEP_REQUIRED - set(entries)
    if missing:
        raise ValueError("External nep.in must explicitly set: " + ", ".join(sorted(missing)))
    type_values = entries["type"]
    if type_values == ["{num_types}", "{elements}"]:
        pass
    else:
        if not type_values[0].isdecimal() or int(type_values[0]) != len(type_values)-1:
            raise ValueError("NEP type must be 'type N element1 ...' or 'type {num_types} {elements}'")
        if type_values[1:] != elements:
            raise ValueError("NEP type elements/order must match prepared data: " + " ".join(elements))
    for key in ("version", "generation", "batch", "population", "neuron"):
        _tokens_number(entries[key], key, count=1, integer=True)
    if int(entries["version"][0]) not in (3, 4):
        raise ValueError("This entry validates NEP versions 3 and 4 only")
    if int(entries["generation"][0]) > 10**7:
        raise ValueError("NEP generation must not exceed 10000000")
    cutoffs = _tokens_number(entries["cutoff"], "cutoff")
    if len(cutoffs) not in (2, 2*len(elements)):
        raise ValueError("NEP cutoff requires radial/angular pair or a pair per element")
    for index in range(0, len(cutoffs), 2):
        if not 3 <= cutoffs[index+1] <= cutoffs[index] <= 10:
            raise ValueError("NEP cutoff requires 3 <= angular <= radial <= 10 Angstrom")
    for key in ("n_max", "basis_size"):
        _tokens_number(entries[key], key, count=2, integer=True, nonnegative=True)
    lmax = _tokens_number(entries["l_max"], "l_max", integer=True, nonnegative=True)
    if len(lmax) not in (1, 2, 3, 4, 5, 6, 7) or not 2 <= lmax[0] <= 8:
        raise ValueError("NEP l_max needs a three-body order 2..8 and supported optional angular descriptors")
    for key in ("lambda_e", "lambda_f"):
        _tokens_number(entries[key], key, count=1)
    if _tokens_number(entries["lambda_v"], "lambda_v", count=1, nonnegative=True)[0] != 0:
        raise ValueError("This entry trains energy and forces only; lambda_v must be 0")
    for key in ("lambda_1", "lambda_2", "force_delta"):
        if key in entries:
            _tokens_number(entries[key], key, count=1, nonnegative=True)
    if "seed" in entries:
        _tokens_number(entries["seed"], "seed", count=1, integer=True, nonnegative=True)
    if "output_interval" in entries:
        _tokens_number(entries["output_interval"], "output_interval", count=1, integer=True)
    if "save_potential" in entries:
        save = _tokens_number(entries["save_potential"], "save_potential", integer=True, nonnegative=True)
        if len(save) not in (1, 2, 3) or save[0] < 1 or any(flag not in (0, 1) for flag in save[1:]):
            raise ValueError("NEP save_potential needs a positive generation interval and optional 0/1 format/restart flags")
    if "type_weight" in entries:
        _tokens_number(entries["type_weight"], "type_weight", count=len(elements), nonnegative=True)
    if "zbl" in entries:
        radii = _tokens_number(entries["zbl"], "zbl", nonnegative=True)
        if len(radii) not in (1, 2) or radii[-1] <= 0:
            raise ValueError("NEP zbl needs a positive outer cutoff, or legacy inner/outer cutoff pair")
        if len(radii) == 2 and not radii[0] < radii[1]:
            raise ValueError("NEP zbl inner cutoff must be smaller than outer cutoff")
    if "use_typewise_cutoff_zbl" in entries and entries["use_typewise_cutoff_zbl"]:
        _tokens_number(entries["use_typewise_cutoff_zbl"], "use_typewise_cutoff_zbl", count=1)
    actual_type = [str(len(elements)), *elements]
    output = []
    for line in text.splitlines():
        code, separator, comment = line.partition("#")
        if code.split()[:1] == ["type"]:
            line = "type " + " ".join(actual_type) + (" #"+comment if separator else "")
        output.append(line)
    effective = copy.deepcopy(entries)
    effective["type"] = actual_type
    return {"requested": entries, "effective": effective, "derived": {"type": actual_type},
            "backend_defaults": {}, "content": "\n".join(output)+"\n", "runtime_check": False,
            "train_count": train_count, "valid_count": valid_count, "elements": elements,
            "notes": ["Standard NEP energy+force syntax was checked; the installed NEP executable was not invoked.",
                      "Unspecified optional parameters remain target-NEP defaults; binary-version support is not guaranteed by this syntax check."]}


def analyze(method, config_path, train_count, valid_count, elements, runtime_check=False):
    if method not in ("nep", "mace", "mace_mp0"):
        raise ValueError("method must be nep, mace or mace_mp0")
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("External training parameter file not found: " + str(path))
    _number(train_count, "train_count", integer=True)
    _number(valid_count, "valid_count", integer=True)
    elements = list(elements)
    if not elements or len(set(elements)) != len(elements) or any(symbol not in ATOMIC_NUMBERS for symbol in elements):
        raise ValueError("elements must contain unique valid chemical symbols")
    report = _nep(path, train_count, valid_count, elements) if method == "nep" else _mace(
        method, path, train_count, valid_count, elements, runtime_check)
    report.update(method=method, source_config=str(path),
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return report


def finalize(report, run_dir, experiment_id):
    report = copy.deepcopy(report)
    run = Path(run_dir).resolve()
    if not run.is_dir():
        raise ValueError("Prepared run directory not found: " + str(run))
    if report["method"] == "nep":
        destination = run/"nep.in"
        content = report["content"]
    else:
        derived = _derived(report["elements"], experiment_id)
        report["effective"].update(derived)
        report["derived"] = derived
        if "resolved_cli" in report:
            report["resolved_cli"].update(derived)
        destination = run/"mace.yaml"
        content = _yaml().safe_dump(report["effective"], sort_keys=False)
    destination.write_text(content, encoding="utf-8", newline="\n")
    report["final_config"] = str(destination)
    report["final_config_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    return report
