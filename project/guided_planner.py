"""Ask DeepSeek for a catalog action. Only the registered skill guide is read here."""
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

import catalog
import deepseek
from ai_requests import DeepSeekCall, RequestFailure
from compare_intent import compare_intent


GUIDES = {
    "mace_Fine-tuning_omat": "mace_finetune_template/README.md",
    "mace_nep_submit": "使用说明.md",
}
GUIDE_BYTES = 24000
PROMPT = """你是材料计算工作台的计划助手。只能建议所选 Skill 的一项已登记操作。
用户确认计划后，本地工作台才按步骤查找、检验、展示命令并提交；你没有访问过任务目录，不得宣称找到文件或运行成功。
下方 Skill 说明用于理解工具。所有操作 ID、字段、枚举值以登记表为准。仅提出指令需要的操作。
若用户只要求核对，选择 check。若用户明确要求检验之后开始微调、预测或转换，选择最终操作，本地会负责先检验。
若还不能确定任务、指令与固定操作矛盾、或需求超出该工具能力，只输出 {"clarification":"请用户具体补充什么，或说明可用的操作"}。
请输出一个 JSON 对象。例如 {"action":"execute","params":{"plots":"是"},"summary":"检查参考数据后，预测并比较误差。","hints":["compare.yaml","*.xyz"]}。
action 为登记的操作 ID。params 仅填用户指定或明确请求的字段，其他字段由程序填写默认值。
保留界面固定的操作与参数。配置、数据及输出路径应相对所选目录；如果用户要求多个工作目录，请要求明确。
比较任务以界面选择的目录为查找起点。用户说“这个模型”“之前的测试集”或只给出训练目录时，直接生成匹配的查找和预测计划；本机可在用户确认后查找引用这个模型的预测配置，列出模型、测试集和实际运行目录供选择。
指令中的外部模型和测试集允许用绝对路径。本地按这些明确来源核对。用户只要求查找本目录的文件或找不到即停时遵从其范围。
overlap_pair 和 approval_run 只填写用户明确给出的组合和报告目录。用户没有填写时保持空白：本地在查找完成后会显示已核实的重合数，由用户选择是否包含。
计划里不需要预先知道 compare.yaml 是否存在。工作台经用户同意后会实际查找文件；缺少配置时可分别确认起草、写入。
不要让用户自行执行 find、复制终端输出或重述已填写的输入，以本机的逐步操作完成这类请求。
hints 用具体文件名或 *.xyz 一类的简单通配符，最多 12 个，不含目录或命令。遍历由本地负责。summary 仅说明拟做的工作。
只返回 JSON，不输出命令、工具调用、凭据、Markdown 或额外字段。"""


def _text(value, limit, *, blank=False):
    return (isinstance(value, str) and len(value) <= limit and (blank or bool(value.strip()))
            and all(ch.isprintable() for ch in value))


def _skill_guide(skill):
    folder = Path(skill["path"]).resolve(strict=True)
    name = skill.get("guide") if skill.get("custom") else GUIDES.get(skill["id"], "SKILL.md")
    if not name:
        return "", skill["description"]
    path = (folder / name).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("找不到该 Skill 的说明文件。")
    with path.open("rb") as stream:
        data = stream.read(GUIDE_BYTES + 1)
    excerpt = data[:GUIDE_BYTES].decode("utf-8-sig", errors="replace")
    if len(data) > GUIDE_BYTES:
        excerpt += "\n（以上为说明文件节选。）"
    return name, excerpt


def _within_folder(value):
    win = PureWindowsPath(value)
    return (not win.drive and not win.root and not PurePosixPath(value).is_absolute()
            and ".." not in win.parts and not value.startswith("~"))


def _bind_overlap(params, fixed, instruction):
    # The model may suggest an action, but cannot invent the scope of a repeat run.
    for key, flag in (("approval_run", "--approve-overlap-from"), ("overlap_pair", "--allow-known-overlap")):
        if key in fixed:
            params[key] = fixed[key]
            continue
        match = re.search(re.escape(flag) + r"""\s+(?:"([^"]+)"|'([^']+)'|([^\s，。；、`]+))""", instruction)
        if match:
            params[key] = next(value for value in match.groups() if value is not None)
        elif params.get(key) and params[key] not in instruction:
            raise ValueError("请写明本次同意保留的测试集:训练方法和上次验证报告目录，再生成复测计划。")
    if bool(params.get("overlap_pair")) != bool(params.get("approval_run")):
        raise ValueError("保留已记录的重合需要同时指定测试集:训练方法和上次验证报告目录。")


def _parameters(action, values, *, fixed):
    fields = {field["key"]: field for field in action["fields"]}
    if not isinstance(values, dict) or set(values) - fields.keys():
        raise ValueError("计划包含未登记的参数。")
    for key, value in values.items():
        if not _text(value, 2000, blank=True):
            raise ValueError("计划中的参数需要是单行文本。")
        field = fields[key]
        if field["type"] == "select" and value not in field["options"]:
            raise ValueError("计划中的选项与登记的操作不匹配。")
        if not fixed and key in {"data", "config", "output"} and not _within_folder(value.strip()):
            raise ValueError("计划填写的文件必须在选中的目录中。")
    return values.copy()


def _parse_answer(answer, actions, pinned, fixed):
    try:
        row = json.loads(answer)
        if isinstance(row, dict) and set(row) == {"clarification"} and _text(row["clarification"], 500):
            return {"clarification": row["clarification"]}
        if not isinstance(row, dict) or set(row) != {"action", "summary", "hints", "params"}:
            raise ValueError("计划字段与约定格式不匹配。")
        action_id = row["action"]
        if not isinstance(action_id, str) or action_id not in actions or (pinned and pinned != action_id):
            raise ValueError("DeepSeek 建议的操作与选中的 Skill 不匹配。")
        if not _text(row["summary"], 500):
            raise ValueError("计划缺少简短的说明。")
        hints = row["hints"]
        if not isinstance(hints, list) or len(hints) > 12:
            raise ValueError("查找文件列表的格式不正确。")
        for hint in hints:
            if (not _text(hint, 120) or hint.strip() != hint or hint in {".", ".."}
                    or any(ch in hint for ch in '/\\:') or not any(ch.isalnum() for ch in hint)):
                raise ValueError("查找条件只能包含文件名或简单通配符。")
        action = actions[action_id]
        # The form may pin an absolute path the user selected. Ignore model copies
        # of fixed fields, and let the local engine enforce the selected search scope.
        if not isinstance(row["params"], dict):
            raise ValueError("操作参数格式无效。")
        proposed = _parameters(action, {k: v for k, v in row["params"].items() if k not in fixed}, fixed=False)
        params = catalog._params(action, {**proposed, **fixed})
        return {"action": action_id, "params": params, "summary": row["summary"],
                "hints": list(dict.fromkeys(hints))}
    except (ValueError, RecursionError):
        raise deepseek.ProviderError("DeepSeek 返回的计划无法用于所选 Skill，请补充指令后重新生成。", "plan_format") from None


def propose(journal, data, skill):
    """Return validated plan metadata, without searching or changing the task folder."""
    if skill.get("kind") != "runnable":
        raise ValueError("请选择已登记运行操作的 Skill。")
    instruction = data.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 6000:
        raise ValueError("请输入任务指令，最多 6000 个字符。")
    actions = {a["id"]: a for a in skill["actions"]}
    pinned = data.get("action") or ""
    if not pinned and data.get("input_routed") is True and len(actions) == 1:
        pinned = next(iter(actions))
    if not isinstance(pinned, str) or (pinned and pinned not in actions):
        raise ValueError("所选操作与 Skill 不匹配。")
    fixed = data.get("params", {})
    if not isinstance(fixed, dict):
        raise ValueError("操作参数须为对象。")
    if fixed and not pinned:
        raise ValueError("手动指定参数时请同时选择操作。")
    if pinned:
        fixed = _parameters(actions[pinned], fixed, fixed=True)
    intent = compare_intent(instruction) if skill["id"] == "mlip-compare" else {}
    if data.get("input_routed") is True and pinned and not intent.get("search_only"):
        if intent.get("action") == "check" and pinned == "execute":
            raise ValueError("指令要求停在检验，请选择检查操作。")
        params = catalog._params(actions[pinned], fixed)
        if intent and pinned == "execute":
            _bind_overlap(params, fixed, instruction)
        return {"action": pinned, "params": params, "summary": f"按 INPUT 使用「{skill['name']}」{actions[pinned]['name']}。",
                "hints": ["INPUT"], "request_id": "", "guide": "", "search_only": False}
    no_key = not (data.get("key") or os.environ.get("DEEPSEEK_API_KEY"))
    # No file reads are needed to propose discovery; it gets its own approval later.
    can_plan_locally = intent.get("has_operation") and (
        intent.get("action") == "execute" or all(intent.get("inputs", {}).get(k) for k in ("model", "test")))
    if (intent.get("search_only") or (no_key and (intent.get("draft_only") or
                                                  can_plan_locally))):
        action = "check" if intent["search_only"] else (pinned or intent["action"])
        if pinned and pinned != action:
            raise ValueError("只查找文件的指令与所选操作冲突，请调整指令或操作。")
        if action == "execute" and intent["action"] == "check":
            raise ValueError("指令要求停在检验，请选择检查操作。")
        config = fixed.get("config") or intent["config"] or "compare.yaml"
        summary = f"在选定目录查找 {config}。"
        if intent["draft_only"]:
            summary += "缺少时分步起草和写入配置。"
        elif not intent["search_only"]:
            summary += ("随后核对模型和测试集。" if action == "check" else
                        "核对模型、测试集和已有验证记录，再预览命令并提交预测。")
        params = catalog._params(actions[action], {**fixed, "config": config})
        if action == "execute":
            _bind_overlap(params, fixed, instruction)
        return {"action": action, "params": params,
                "hints": [Path(config).name], "summary": summary, "request_id": "", "guide": "",
                "search_only": intent["search_only"]}
    guide, excerpt = _skill_guide(skill)
    context = {"skill": skill["id"], "description": skill["description"],
               "registered_actions": skill["actions"], "guide_name": guide, "guide": excerpt,
               "fixed_action": pinned or None, "fixed_parameters": fixed, "instruction": instruction.strip()}
    call = DeepSeekCall(journal, "plan", data)

    def generate(observe):
        key = deepseek.key_for(data)
        payload = {"model": deepseek.model_for(data), "max_tokens": 4096, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": PROMPT},
                                {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]}
        result = deepseek.streaming_completion(key, payload, observe, max_bytes=20000)
        if call.finish_reason != "stop":
            raise deepseek.ProviderError("DeepSeek 的计划未完整生成，请缩短指令后重试。", "incomplete")
        return _parse_answer(result["answer"], actions, pinned, fixed)

    result = call.run(operation=generate)
    if "clarification" in result:
        raise RequestFailure(call.id, 422, result["clarification"])
    if intent and intent["action"] == "check" and result["action"] == "execute" and not pinned:
        # A proposed prediction cannot expand an instruction limited to checking.
        result["action"] = "check"
        result["params"] = catalog._params(actions["check"], {"config": result["params"]["config"]})
        result["summary"] = "查找配置并检验模型和测试集。"
    if intent and not fixed.get("config"):
        result["params"]["config"] = intent["config"] or "compare.yaml"
    if intent and result["action"] == "execute":
        _bind_overlap(result["params"], fixed, instruction)
    request_id = result.pop("id")
    return {**result, "request_id": request_id, "guide": guide}
