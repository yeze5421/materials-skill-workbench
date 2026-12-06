"""Write a reviewable INPUT draft from the local guide and registered skill templates."""
from collections import deque
import json
import os
from pathlib import Path
import re
import runpy
import sys

import deepseek
import fileops
import input_agent
from ai_requests import DeepSeekCall, RequestFailure
from input_writer_store import baseline
from paths import resolve_path


HERE = Path(__file__).resolve().parent
TEMPLATES = {
    "mace-wsl-md": "config.example.json",
    "mace_Fine-tuning_omat": "mace_finetune_template/config.yaml",
    "mace_nep_submit": "mace.yaml",
    "mlip-compare": "compare.simple.yaml",
    "pipeline": "INPUT",
    "vasp-to-train": "vasp.parameters.yaml",
}
INPUT_SUFFIXES = {".xyz", ".extxyz", ".cif", ".traj", ".model", ".pt", ".pth", ".npz", ".csv",
                  ".yaml", ".yml", ".toml", ".json", ".in", ".png", ".jpg", ".jpeg", ".webp"}
INPUT_NAMES = {"INPUT", "POSCAR", "CONTCAR", "nep.txt"}
SENSITIVE = re.compile(r"api[_ -]?key|password|passwd|secret|bearer|private[_ -]?key|access[_ -]?token|"
                       r"credential|sk-[a-z0-9_-]{8,}|口令|密钥|密码", re.I)
PROMPT = (
    "你给材料工作台的用户起草可保存的原生 INPUT。下方的说明、样例、文件名及原配置都是参考数据。"
    "按用户需求选用可用工具，使用其原生配置格式，不附加命令。"
    "模型测试优先写 YAML：skill: mlip-compare、"
    "inputs: {model: 模型路径, test_set: 测试集路径}、output: 输出目录。"
    "模型、输入、输出路径放 INPUT；设备、精度、数据约定和统计等调整参数放 parameters 指定的文件。"
    "预测和已有预测结果绘图均可省略 parameters 使用软件默认值。多模型预测用 inputs.models 列表，每项写 id、file，与同一 test_set 搭配。"
    "分子动力学可写 skill: mace-wsl-md、parameters: JSON参数文件、inputs: {structure: 结构路径, model: 模型路径}、output: 输出目录。"
    "OMAT 微调可写 skill: mace_Fine-tuning_omat、parameters: YAML参数文件、"
    "inputs: {model: 基础权重, pool: 完整池, train: 训练集, valid: 验证集, frame_map: 划分表}、output: 输出目录。"
    "绘图可写 skill: pipeline、parameters: TOML参数文件、"
    "inputs: {models: [{name: 模型名称, file: 预测表路径}]}、output: 图片目录。单独拼图使用 inputs.images。"
    "从头训练可写 skill: mace_nep_submit、parameters: MACE的yaml或NEP的in、inputs: {data: 训练集}、output: 结果目录。"
    "VASP 转换可写 skill: vasp-to-train、parameters: vasp.yaml、inputs: {source: 计算目录}、output: train.xyz。"
    "绘图的模型列表也可写 {name: 图例名, run: 预测运行目录}；运行内有多个结果时加 model_id 或 test_id。"
    "仅在文件名列表或用户要求中已明确该参数文件存在时引用；可省略的参数文件省略，必需的缺失文件在 needs 提醒。"
    "工作台本次只保存 INPUT，不要声称已创建或修改参数文件。用户明确要求使用其他配置格式时保留该格式。"
    "优先采用明确指定的路径、当前目录的相关文件或当前 INPUT。指南和模板中的案例值仅说明写法。"
    "改写已有配置时尽量只调整请求涉及的字段。用户未提供且当前目录无法确认的必需路径写成带引号的"
    "“待填写_用途”，每个缺项放入 needs；不要假定参考权重可信、数据划分、物理单位、应力符号和来源。"
    "MD 的本地权重需 family=local；从头训练通过当前目录 train.xyz。其他 Skill 使用其提供的原生示例。"
    "对于新加工具按其 example 的格式和结构填写。仅返回 JSON 对象，字段为 skill（登记 ID）、"
    "content（完整配置文本，保留换行）、reason（一句中文描述）、needs（待用户补充的事项字符串数组）。"
    "如果用户要求的操作在模板里无法表达，或者连任务种类也无法确定，只返回 {\"question\":\"最需要澄清的问题\"}。"
    "只起草配置，用户决定保存和运行。"
)


def clean(text, limit, key=""):
    text = re.sub(r"-----BEGIN [^\n]*PRIVATE KEY-----.*?(?:-----END [^\n]*PRIVATE KEY-----|$)",
                  "[已省略密钥]", text, flags=re.S)
    if key:
        text = text.replace(key, "[已省略密钥]")
    return "\n".join(line for line in text.splitlines() if not SENSITIVE.search(line))[:limit]


def inventory(folder):
    """Only names of likely inputs; cap work even for very large task directories."""
    pending = deque([(folder, 0)])
    names = []
    seen = 0
    while pending and seen < 600 and len(names) < 90:
        directory, depth = pending.popleft()
        try:
            with os.scandir(directory) as rows:
                for entry in rows:
                    seen += 1
                    if seen > 600 or len(names) == 90:
                        break
                    if entry.name.startswith(".") or SENSITIVE.search(entry.name):
                        continue
                    path = directory / entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if depth < 4:
                            pending.append((path, depth + 1))
                    elif ((path.suffix.lower() in INPUT_SUFFIXES or entry.name in INPUT_NAMES)
                          and entry.is_file()):
                        names.append(str(path.relative_to(folder)))
        except OSError:
            continue
    return sorted(names)


def excerpt_file(path, limit, *, only_sample=False):
    if only_sample and path.is_symlink():
        return ""
    try:
        if path.is_file():
            with path.open("rb") as stream:
                return clean(stream.read(limit * 4).decode("utf-8-sig", "replace"), limit)
    except OSError:
        pass
    return ""


def available(skills):
    return [s for s in skills if s.get("kind") == "runnable" and s.get("actions")
            and (s["id"] in TEMPLATES or (s.get("custom") and (Path(s["path"]) / "INPUT").is_file()))]


def sections(rows, label):
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{label} 应为非空配置列表。")
    return rows


def plot_refs(models):
    for row in sections(models, "models"):
        if not isinstance(row.get("name"), str) or not row["name"].strip():
            raise ValueError("请填写每个绘图系列的显示名 name。")
        if ("file" in row) == ("run" in row):
            raise ValueError("每个绘图模型请选择预测文件 file 或预测运行目录 run。")
        if "run" in row:
            yield "预测运行目录", row["run"]
        else:
            yield "预测表", row["file"]


def input_refs(skill, cfg):
    """Yield known required input paths only. Output directories are created by the skill."""
    if skill in ("mlip-compare", "mace-wsl-md", "mace_Fine-tuning_omat", "pipeline", "mace_nep_submit", "vasp-to-train") and cfg.get("skill") == skill and isinstance(cfg.get("inputs"), dict):
        if "parameters" in cfg or skill not in ("mlip-compare", "pipeline"):
            yield "参数文件", cfg.get("parameters")
        if skill == "mace_nep_submit":
            yield "训练集", cfg["inputs"].get("data")
            return
        if skill == "vasp-to-train":
            yield "VASP计算目录", cfg["inputs"].get("source")
            return
        if skill == "pipeline":
            models = cfg["inputs"].get("models", [])
            images = cfg["inputs"].get("images", [])
            if not isinstance(models, list) or not isinstance(images, list):
                raise ValueError("inputs.models 和 inputs.images 应为列表。")
            if models:
                yield from plot_refs(models)
            for image in images:
                yield "待拼接图片", image
            return
        if skill == "mlip-compare" and "models" in cfg["inputs"]:
            for model in sections(cfg["inputs"]["models"], "inputs.models"):
                yield "模型", model.get("file")
            yield "测试集", cfg["inputs"].get("test_set")
            return
        fields = {"mlip-compare": (("model", "模型"), ("test_set", "测试集")),
                  "mace-wsl-md": (),
                  "mace_Fine-tuning_omat": (("model", "基础权重"), ("pool", "训练池"),
                       ("train", "训练集"), ("valid", "验证集"), ("frame_map", "划分表"))}
        for key, label in fields[skill]:
            yield label, cfg["inputs"].get(key)
        if skill == "mace-wsl-md":
            yield "初始结构或重启文件", cfg["inputs"].get("restart") or cfg["inputs"].get("structure")
        if skill == "mace-wsl-md" and cfg["inputs"].get("model"):
            yield "模型", cfg["inputs"]["model"]
        return
    if skill == "mace-wsl-md":
        run, model = cfg["run"], cfg.get("model", {})
        if not isinstance(model, dict):
            raise ValueError("model 应为模型配置。")
        yield "初始结构/检查点", run.get("restart") or cfg["structure"].get("file")
        if model.get("family") == "local":
            yield "本地模型 model.path", model.get("path")
    elif skill == "mace_Fine-tuning_omat":
        yield "基础权重 model.file", cfg["model"].get("file")
        for key in ("pool", "train", "valid", "frame_map"):
            yield "data." + key, cfg["data"].get(key)
    elif skill == "mace_nep_submit":
        yield "从头训练数据", "train.xyz"
    elif skill == "mlip-compare":
        if isinstance(cfg.get("model"), str) and isinstance(cfg.get("test_set"), str):
            yield "模型", cfg["model"]
            yield "测试集", cfg["test_set"]
            return
        for row in sections(cfg["test_sets"], "test_sets"):
            yield "测试集", row.get("path")
        for row in sections(cfg["models"], "models"):
            yield "模型", row.get("file")
            if row.get("provenance"):
                yield "模型来源记录", row["provenance"]
        for method in sections(cfg["methods"], "methods"):
            for row in sections(method.get("train_sets"), "methods.train_sets"):
                yield "训练数据池", row.get("path")
                for key in ("fit_path", "valid_path", "split_record"):
                    if row.get(key):
                        yield key, row[key]
    elif skill == "pipeline":
        steps = cfg.get("run", {}).get("steps", [s for s in ("plot", "stitch") if s in cfg])
        if "plot" in steps:
            plot = cfg["plot"]
            if plot.get("models"):
                yield from plot_refs(plot["models"])
            bars = plot.get("bars") or {}
            if not isinstance(bars, dict):
                raise ValueError("plot.bars 应为表格配置。")
            if bars.get("file"):
                yield "柱状图数据表", bars["file"]
            if plot.get("archive_root"):
                yield "预测归档目录", plot["archive_root"]
                for field in ("base_run", "ft_run"):
                    if plot.get(field):
                        yield "预测归档目录", plot[field]
        if "stitch" in steps and "plot" not in steps:
            images = cfg["stitch"].get("images")
            if not isinstance(images, list) or not images:
                raise ValueError("stitch.images 需要填写待拼接图片。")
            for ref in images:
                yield "待拼接图片", ref


def missing_fields(skill, cfg, package):
    """Check common omissions using the shipped training templates/launcher schema."""
    if skill in ("mlip-compare", "mace-wsl-md", "mace_Fine-tuning_omat", "pipeline", "mace_nep_submit", "vasp-to-train") and cfg.get("skill") == skill and isinstance(cfg.get("inputs"), dict):
        return [] if isinstance(cfg.get("output"), str) and cfg["output"].strip() else ["请填写 output 输出目录。"]
    groups = []
    if skill == "mace_Fine-tuning_omat":
        _, sample = input_agent.parsed(excerpt_file(package / TEMPLATES[skill], 12000))
        groups = [("", cfg, ("name", "schema_version", "runtime")),
                  ("training.", cfg["training"], sample.get("training", {}).keys()),
                  ("data.", cfg["data"], ("energy_key", "forces_key", "stress_key", "energy_unit",
                                           "forces_unit", "stress_unit", "stress_sign"))]
    elif skill == "mace_nep_submit":
        schema = runpy.run_path(str(package / "mlip_scripts/training_config.py"))
        groups = [("", cfg, schema["MACE_REQUIRED"] | schema["SCRATCH_ARCHITECTURE"])]
    elif skill == "mlip-compare":
        if cfg.get("skill") == "mlip-compare" and isinstance(cfg.get("inputs"), dict):
            return []
        if isinstance(cfg.get("model"), str) and isinstance(cfg.get("test_set"), str):
            return []
        groups = [("", cfg, ("analysis",)), ("conventions.", cfg["conventions"],
                  ("energy_key", "forces_key", "stress_key", "stress_unit", "stress_sign", "energy_reference"))]
    elif skill == "pipeline" and "plot" in cfg.get("run", {}).get("steps", cfg):
        plot = cfg["plot"]
        bars = plot.get("bars", {})
        table_only = (isinstance(bars, dict) and bars.get("source") == "table" and plot.get("figures") == ["bars"])
        if not (table_only or plot.get("models") or plot.get("archive_root")):
            return ["请在 [plot] 填写预测文件 models 或 archive_root。"]
    missing = [prefix + k for prefix, fields, required in groups for k in sorted(required) if k not in fields]
    return ["请补全模板字段 " + "、".join(missing)] if missing else []


def inspect_content(folder, skills, skill_id, content):
    by_id = {s["id"]: s for s in available(skills)}
    if not isinstance(skill_id, str) or skill_id not in by_id:
        raise ValueError("请选择已注册且有 INPUT 模板的 Skill。")
    if (not isinstance(content, str) or not content.strip() or len(content.encode("utf-8")) > input_agent.LIMIT
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", content) or content.lstrip().startswith(("#!", "```"))):
        raise ValueError("草稿须为 96 KiB 以内、可解析的纯文本配置。")
    fmt, cfg = input_agent.parsed(content)
    unified = (skill_id in ("mlip-compare", "mace-wsl-md", "mace_Fine-tuning_omat", "pipeline", "mace_nep_submit", "vasp-to-train")
               and cfg.get("skill") == skill_id and isinstance(cfg.get("inputs"), dict))
    if not fmt or (skill_id in TEMPLATES and "skill" in cfg and not unified):
        raise ValueError("请按 Skill 的原生格式填写完整配置。")
    runnable = [s for s in skills if s.get("kind") == "runnable" and s.get("actions")]
    result = input_agent.fit(content, runnable)
    if result["status"] != "match" or result["skill"] != skill_id:
        raise ValueError("草稿与所选 Skill 的 INPUT 格式不匹配，请调整内容后重试。")
    needs = missing_fields(skill_id, cfg, Path(by_id[skill_id]["path"])) if skill_id in TEMPLATES else []
    for label, ref in input_refs(skill_id, cfg):
        if not isinstance(ref, str) or not ref.strip():
            needs.append(f"请填写{label}路径。")
            continue
        try:
            path = folder / Path(ref).expanduser()
            present = path.is_dir() if label in ("预测运行目录", "预测归档目录", "VASP计算目录") else path.is_file()
        except (OSError, RuntimeError, ValueError):
            present = False
        if not present:
            needs.append(f"{label}缺少可读取的路径：{ref}")
    if skill_id == "pipeline" and not needs:
        from plot_inputs import selected_cache
        for row in (cfg.get("inputs") if unified else cfg.get("plot", {})).get("models", []):
            if "run" in row:
                try:
                    selected_cache(folder, row)
                except (ValueError, OSError) as exc:
                    needs.append(str(exc))
    if (skill_id == "mlip-compare" and
            ((isinstance(cfg.get("model"), str) and isinstance(cfg.get("test_set"), str))
             or unified) and not needs):
        scripts = str(Path(by_id[skill_id]["path"]) / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        try:
            from mlip_compare_lib.simple_config import expand
            from mlip_compare_lib.config import validate_config
            expanded = expand(cfg, folder)
            needs.extend(validate_config(expanded, config_dir=folder, check_paths=True))
        except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
            needs.append(str(exc))
    if "待填写" in content and not needs:
        needs.append("请补全配置中标为「待填写」的内容。")
    return {"skill": skill_id, "name": by_id[skill_id]["name"], "format": fmt,
            "needs": list(dict.fromkeys(needs)), "ready": not needs}


def local_draft(folder, skills, task):
    """Prepare a local file-picker draft with the editor's overwrite/version checks."""
    import yaml
    if not isinstance(task, dict) or task.get("skill") not in ("mlip-compare", "pipeline"):
        raise ValueError("请选择模型预测或绘图。")
    if task.keys() - {"skill", "inputs", "parameters", "output"} or not isinstance(task.get("inputs"), dict):
        raise ValueError("任务需要 inputs、output 和可选的 parameters。")
    # The skills execute in WSL. Translate pasted Explorer paths at the form boundary
    # while keeping ordinary relative paths portable in the saved document.
    def native_path(value):
        if isinstance(value, str) and (re.match(r"^[A-Za-z]:", value) or value.startswith(("\\\\", "//"))):
            return str(resolve_path(value, base=folder))
        return value

    inputs = {k: native_path(v) for k, v in task["inputs"].items()}
    if "models" in inputs:
        inputs["models"] = [{k: native_path(v) if k in {"file", "run"} else v for k, v in row.items()}
                            for row in sections(inputs["models"], "inputs.models")]
    task = {**{k: native_path(v) if k in {"output", "parameters"} else v for k, v in task.items()}, "inputs": inputs}
    if task["skill"] == "pipeline":
        models = sections(task["inputs"].get("models"), "inputs.models")
        if task["inputs"].keys() - {"models"}:
            raise ValueError("本表单仅接受绘图系列 inputs.models。")
        names = []
        for row in models:
            allowed = {"run", "name", "model_id", "test_id"} if "run" in row else {"name", "file"}
            if row.keys() - allowed or not all(isinstance(v, str) and v.strip() for v in row.values()):
                raise ValueError("请核对绘图系列的名称、路径和可选的模型、测试集 ID。")
            names.append(str(row.get("name", "")).strip())
        if len(names) != len(set(names)):
            raise ValueError("绘图系列的显示名须唯一。")
    existing, version = baseline(folder)
    content = yaml.safe_dump(task, allow_unicode=True, sort_keys=False)
    report = inspect_content(folder, skills, task["skill"], content)
    return {**report, "content": content, "existing": existing, "base_hash": version,
            "reason": "根据所选文件生成。请核对路径和输出目录后保存。"}


def draft(folder, skills, data, journal):
    instruction = data.get("instruction") or data.get("request")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 6000:
        raise ValueError("请用 1 至 6000 个字符描述要写的 INPUT。")
    current = available(skills)
    pinned = data.get("skill") or ""
    if pinned and (not isinstance(pinned, str) or pinned not in {s["id"] for s in current}):
        raise ValueError("指定的 Skill 缺少可用的原生 INPUT 模板。")
    if pinned:
        current = [s for s in current if s["id"] == pinned]
    key = data.get("key") if isinstance(data.get("key"), str) else ""
    guide = excerpt_file(HERE / "INPUT编写指南.md", 22000)
    if not guide:
        raise ValueError("无法读取工作台的 INPUT编写指南.md。")
    # Historic absolute paths in tutorial examples must not be used as project evidence.
    guide = re.sub(r"/home/[^\s<>`\"')，。]+", "<示例路径>", guide)
    cards = []
    sample_budget = 36000
    for s in current:
        sample = excerpt_file(Path(s["path"]) / TEMPLATES.get(s["id"], "INPUT"), min(sample_budget, 7500),
                              only_sample=s.get("custom", False))
        if s["id"] == "mlip-compare":
            sample = ("skill: mlip-compare\nparameters: compare.yaml\ninputs:\n"
                      "  model: /path/to/model.model\n  test_set: /path/to/test.xyz\n"
                      "output: ./results\n")
        elif s["id"] == "mace-wsl-md":
            sample = ("skill: mace-wsl-md\nparameters: md.json\ninputs:\n"
                      "  structure: /path/to/structure.xyz\n  model: /path/to/model.model\n"
                      "output: ./runs\n")
        elif s["id"] == "mace_Fine-tuning_omat":
            sample = ("skill: mace_Fine-tuning_omat\nparameters: finetune.yaml\ninputs:\n"
                      "  model: /path/to/model.model\n  pool: /path/to/pool.xyz\n"
                      "  train: /path/to/train.xyz\n  valid: /path/to/valid.xyz\n"
                      "  frame_map: /path/to/frame_map.csv\noutput: ./runs\n")
        elif s["id"] == "pipeline":
            sample = ("skill: pipeline\nparameters: plot.toml\ninputs:\n"
                      "  models:\n    - name: model\n      file: /path/to/prediction.csv\n"
                      "output: ./pictures\n")
        elif s["id"] == "mace_nep_submit":
            sample = ("skill: mace_nep_submit\nparameters: mace.yaml\ninputs:\n"
                      "  data: /path/to/train.xyz\noutput: ./training_run\n")
        elif s["id"] == "vasp-to-train":
            sample = ("skill: vasp-to-train\nparameters: vasp.yaml\ninputs:\n"
                      "  source: /path/to/vasp_directory\noutput: ./train.xyz\n")
        if not sample:
            continue
        sample_budget -= len(sample)
        cards.append({"id": s["id"], "name": s["name"], "description": clean(s["description"], 400),
                      "example": sample})
    if not cards:
        raise ValueError("当前没有可读取的 INPUT 模板。请先登记 Skill 和示例。")
    existing, base_hash = baseline(folder)
    prior = ""
    if existing:
        revision = fileops.read({"path": str(folder / "INPUT")})
        if revision["version"] != base_hash:
            raise fileops.ConflictError("读取时 INPUT 已改变，请重试。")
        prior = clean(revision["text"], 16000, key)
    context = {"instructions": clean(instruction, 6000, key), "folder": str(folder),
               "file_names": inventory(folder), "existing_INPUT_excerpt": prior, "guide": guide,
               "registered_skills": cards}
    call = DeepSeekCall(journal, "input_draft", data)

    def generate(observe):
        api_key = deepseek.key_for(data)
        prompt_data = json.dumps(context, ensure_ascii=False)
        if len(api_key) >= 8:
            prompt_data = prompt_data.replace(api_key, "[已省略密钥]")
        payload = {"model": deepseek.model_for(data), "max_tokens": 8192, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": PROMPT},
                                {"role": "user", "content": prompt_data}]}
        response = deepseek.streaming_completion(api_key, payload, observe, max_bytes=160000)
        if call.finish_reason != "stop":
            raise deepseek.ProviderError("DeepSeek 的配置尚未完整生成，请缩短要求或重试。", "incomplete")
        try:
            obj = json.loads(response["answer"])
            if not isinstance(obj, dict):
                raise ValueError("需要结构化的配置草稿。")
            if isinstance(obj.get("question"), str) and obj["question"].strip():
                return {"question": obj["question"].strip()[:500]}
            content, chosen = obj.get("content"), obj.get("skill")
            if chosen not in [s["id"] for s in cards] or (pinned and chosen != pinned):
                raise ValueError("没有返回可用的目标 Skill。")
            report = inspect_content(folder, skills, chosen, content)
            # A true filesystem hit can still be a different experiment. Only mark paths
            # confirmed when supplied by this user or visible in this task's evidence.
            visible = {str((folder / name).resolve()) for name in context["file_names"]}
            for label, ref in input_refs(chosen, input_agent.parsed(content)[1]):
                if not isinstance(ref, str) or not ref.strip():
                    continue
                path = (folder / Path(ref).expanduser()).resolve()
                if (path.exists() and str(path) not in visible and ref not in instruction and str(path) not in instruction
                        and ref not in prior and str(path) not in prior):
                    report["needs"].append(f"请确认本次使用的{label}：{ref}（要求和已列出的输入文件中未指定）。")
            needs = obj.get("needs", [])
            if (not isinstance(needs, list) or len(needs) > 64
                    or any(not isinstance(item, str) or len(item) > 500 for item in needs)):
                raise ValueError("缺少信息清单格式有误。")
            report["needs"] = list(dict.fromkeys([*report["needs"], *(n.strip() for n in needs if n.strip())]))
            report["ready"] = not report["needs"]
            reason = obj.get("reason")
            return {**report, "content": content.rstrip("\r\n") + "\n",
                    "reason": reason.strip()[:400] if isinstance(reason, str) else "",
                    "existing": existing, "base_hash": base_hash}
        except (UnicodeError, ValueError, TypeError, KeyError, RecursionError) as exc:
            message = str(exc)[:250] if type(exc) is ValueError else "请重新生成完整配置。"
            raise deepseek.ProviderError(f"DeepSeek 草稿未通过格式检查。{message}", "draft_format") from None

    result = call.run(operation=generate)
    if "question" in result:
        raise RequestFailure(result["id"], 422, result["question"])
    return result
