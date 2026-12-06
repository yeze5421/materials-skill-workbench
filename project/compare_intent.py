"""Extract literal inputs and explicit stopping points from an MLIP compare instruction."""
import re


FILE_PATH = re.compile(
    r"""(?P<quoted>[\x22'\x60“‘])(?P<quoted_path>(?:/|~/|[A-Za-z]:[\\/]|\\\\)[^\n\x22'\x60”’]*?\.(?:model|xyz|extxyz|txt))[\x22'\x60”’]"""
    r"""|(?P<path>(?:~/|/|[A-Za-z]:[\\/]|\\\\)[^\s\x22'\x60，。；、：！？（）【】<>]+?\.(?:model|xyz|extxyz|txt))"""
    r"""(?![\w/\\.-])""", re.IGNORECASE | re.ASCII)
CONFIG_NAME = re.compile(r"(?<![\w.-])([\w.-]+\.ya?ml)(?![\w/\\-])", re.IGNORECASE | re.ASCII)
FIND = re.compile(r"查找|寻找|找一下|找出|找找|搜索|查一下|找[到出]|找[^。！？；\n]{0,120}\.ya?ml|是否存在|有没有|在哪[里儿]?|在哪里|\b(?:find|locate|search)\b", re.I)
JUST_FIND = re.compile(r"(?:只(?:要|需|需要)?|仅(?:需|需要)?|先只)\s*(?:帮我)?(?:查[找看]|找|搜索|定位)|仅.{0,4}搜索|只.{0,14}(?:是否存在|在哪)|\b(?:only (?:find|locate|search)|search only)\b", re.I)
DRAFT = re.compile(r"(?:起草|草拟|生成|新建|创建|准备|编写|补齐|写入).{0,12}(?:配置|草稿|ya?ml)|"
                   r"(?:没有|缺少|找不到|不存在)[^。！？；\n]{0,20}(?:就|请|帮我)(?:起草|准备|补上|生成|创建)", re.I)
STOP_MISSING = re.compile(r"(?:没有|(?:没|未)(?:找|查|搜)到|找不到|未发现|不存在|缺少|缺失|missing|not found)[^。！？；\n]{0,55}?(?:停|止步|不要继续|不进入|(?:不要|不能|别)(?:提交|运行|预测)|告[诉知]我|提示我|stop|pause)", re.I)
CHECK = re.compile(r"检验|核对|校验|预检|检查|验证|\b(?:validate|check|preflight)\b", re.I)
RUN = re.compile(r"预测|推理|计算.{0,5}(?:误差|RMSE)|提交|运行|执行|\b(?:predict|execute|evaluate|run)\b", re.I)
NO_RUN = re.compile(r"(?:不要|先不|暂不|不允许|禁止|不能|别|不)\s*(?:执行|运行|提交|预测|计算)|"
                    r"(?:只(?:要|需|需要)?|仅(?:需|需要)?)\s*(?:做)?(?:核对|检验|检查|验证|预检)|"
                    r"\b(?:do not|don't|never)\s+(?:run|submit|execute)\b", re.I)
APPROVAL_LIMIT = re.compile(r"(?:(?:未经|未得到|没有得到|未获|没有|未)(?:我|我的|用户)?(?:明确)?(?:确认|同意|许可)|"
                            r"(?:在)?(?:我(?:的)?|用户)?(?:确认|允许|同意)(?:之前|前))"
                            r"[\s，,、]*(?:请)?(?:不要|先不|不能|不允许|禁止|勿|不|别)\s*(?:自行|自动|直接)?"
                            r"(?:执行|运行|提交|预测|计算)", re.I)


def compare_intent(instruction):
    """No filesystem access. Ambiguous file paths are never silently selected."""
    inputs = {}
    mentioned = {"model": [], "test": []}
    for match in FILE_PATH.finditer(instruction):
        path = match.group("quoted_path") or match.group("path")
        kind = "model" if path.lower().endswith((".model", ".txt")) else "test"
        if path not in mentioned[kind]:
            mentioned[kind].append(path)
    for key, paths in mentioned.items():
        if len(paths) == 1:
            inputs[key] = paths[0]
    fields = {"energy_key": "REF_energy", "forces_key": "force", "stress_key": "REF_stress"}
    for key, conventional in fields.items():
        explicit = re.search(rf"\b{key}\b\s*[:=：]\s*[\x60'\x22]?([A-Za-z_][\w.-]*)",
                             instruction, re.ASCII)
        if explicit:
            inputs[key] = explicit[1].rstrip(".")
        elif re.search(rf"(?<![A-Za-z0-9_]){conventional}(?![A-Za-z0-9_])", instruction):
            inputs[key] = conventional
    names = list(dict.fromkeys(CONFIG_NAME.findall(instruction)))
    find = bool(FIND.search(instruction))
    wants_draft = bool(DRAFT.search(instruction))
    wants_more = bool(CHECK.search(instruction) or RUN.search(instruction))
    only_find = bool(names and find and (JUST_FIND.search(instruction) or not (wants_more or wants_draft)))
    restriction = APPROVAL_LIMIT.sub("", instruction)
    restriction = re.sub(r"(?:如果|若|如)(?:未找到|没有|缺少|找不到|缺失|不存在)[^。！？；\n]{0,35}?"
                         r"(?:不要|不能|别|不)\s*(?:提交|运行|计算)", "", restriction)
    return {"inputs": inputs, "ambiguous": [key for key, paths in mentioned.items() if len(paths) > 1],
            "config": names[0] if len(names) == 1 else "", "search_only": only_find,
            "draft_only": bool(wants_draft and not only_find and not wants_more),
            "stop_missing": bool(STOP_MISSING.search(instruction)),
            "action": "check" if NO_RUN.search(restriction) or not RUN.search(restriction) else "execute",
            "has_operation": bool(CHECK.search(instruction) or RUN.search(instruction))}
