"""Local skill workflows: each operation consumes its own explicit, versioned approval."""
from contextlib import contextmanager, nullcontext
import json
import hashlib
import os
from pathlib import Path
import re
import shlex
import sqlite3
import uuid

import catalog
from compare_intent import compare_intent
from guided_checks import check_compare_bindings, choose_inputs, find_inputs, fingerprints, scoped_path
from jobs import ACTIVE, process_start, utc_now
from paths import local_path, resolve_path


class ApprovalConflict(ValueError):
    pass


TITLES = {"search": "查找输入文件", "check": "检验输入", "prepare": "准备运行命令", "run": "提交运行"}
DRAFT_FIELDS = {"model", "test", "energy_key", "forces_key", "stress_key", "device", "method", "pool",
                "seed", "trusted", "stress_unit", "stress_sign", "vasp_energy_kind", "energy_reference",
                "energy_unit", "forces_unit"}


def _step(plan):
    return next(item for item in plan["steps"] if item["id"] == plan["current"])


def _public(plan):
    return {k: v for k, v in plan.items() if not k.startswith("_")}


def _advance(plan, result):
    step = _step(plan)
    step.update(status="done", result=result, finished=utc_now())
    index = plan["steps"].index(step) + 1
    if index == len(plan["steps"]):
        plan.update(state="completed", current=None)
    else:
        following = plan["steps"][index]
        following["status"] = "ready"
        plan.update(state="waiting", current=following["id"])


def _fail(plan, message):
    step = _step(plan)
    state = "failed" if step["id"] == "run" else "blocked"
    step.update(status=state, result=message, finished=utc_now())
    plan["state"] = state


def _steps(skill, action, folder, params, search_only=False):
    ids = ["search"] if search_only else ["search", "check"]
    if not search_only and action != "check":
        ids.extend(["prepare", "run"])
    descriptions = {
        "search": f"在 {folder} 查找所选技能的输入，列出匹配文件及可选路径。",
        "check": "用技能自带的检查入口核对选定配置与输入。配置内引用的模型或数据也可能位于其他目录。",
        "prepare": "用已检验的输入生成命令，显示解释器、脚本、参数与工作目录。",
        "run": f"在 {folder} 启动上一步预览的命令。运行输出可在任务日志中查看。",
    }
    if skill == "pipeline":
        descriptions["check"] = "解析目标目录根部的 INPUT，核对绘图或拼图步骤以及所需的输入路径。"
    if skill not in catalog.TOOLS:
        descriptions["search"] = "列出工作目录中与指令匹配的文件。"
        descriptions["check"] = "检查登记的脚本、解释器和参数。输入格式由脚本在正式运行时处理。"
    if skill == "vasp-to-train":
        report = scoped_path(folder, params["output"]).with_suffix(".conversion.csv")
        descriptions["check"] = f"运行技能的 --check-only，核对 VASP 算例并写入核对表 {report}；同名核对表会被更新。"
    return [{"id": key, "title": TITLES[key], "status": "ready" if i == 0 else "pending",
             "description": descriptions[key], "result": "", "job_id": None,
             "confirmed": None, "finished": None, "command": "", "attempts": []}
            for i, key in enumerate(ids)]


def _insert_draft_steps(plan):
    destination = Path(plan["folder"]) / plan["params"]["config"]
    plan["steps"][1:1] = [
        {"id": key, "title": title, "description": description, "status": "pending", "result": "",
         "job_id": None, "confirmed": None, "finished": None, "command": "", "attempts": []}
        for key, title, description in [
            ("draft", "起草比较配置", "确认后读取你选定的模型、测试集及其来源记录，在工作台显示配置草稿。"),
            ("write", "写入比较配置", f"将你核对过的草稿创建为 {destination}；已有文件会保留。"),
        ]]
    plan["can_draft"] = False


def _action_spec(skill, action):
    row = catalog.find_skill(skill)
    if not row:
        raise ValueError("这个 Skill 已从工作台移除，请重新添加。")
    spec = next((item for item in row["actions"] if item["id"] == action), None)
    if not spec:
        raise ValueError("当前 Skill 的运行入口或操作不可用，请检查脚本路径。")
    return spec


def _build(plan, check=False):
    folder = Path(plan["folder"])
    skill = plan["skill"]
    if str(local_path(folder)) != plan["folder"]:
        raise ValueError("工作目录已变更，请重新选择目录并生成计划。")
    for key in ("config", "data", "output"):
        if plan["params"].get(key):
            scoped_path(folder, plan["params"][key])
    action = "check" if check else plan["action"]
    spec = _action_spec(skill, action)
    params = {f["key"]: plan["params"].get(f["key"], f["default"]) for f in spec["fields"]}
    return catalog.build(skill, action, folder, params)


def _unchanged_file(path, digest):
    if digest and hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"文件已发生变化：{path}。请重新查找后再确认。")


def _matching_comparisons(plan, folder):
    from compare_context import discover
    pinned = plan.get("_pinned_config")
    options = discover(str(folder), config=pinned or None)["options"]
    required = plan.get("draft_inputs", {})
    for key, field in (("model", "models"), ("test", "tests")):
        if required.get(key):
            expected = str(resolve_path(required[key], base=folder))
            options = [opt for opt in options if {row["path"] for row in opt[field]} == {expected}]
    if plan.get("_specific_config"):
        options = [opt for opt in options if Path(opt["config"]).name == plan["_specific_config"]]
    expected_count = plan.get("_test_count")
    if options and expected_count is not None:
        verified, unknown = [], []
        for opt in options:
            counts = [test["count"] for test in opt["tests"]]
            if any(n is None for n in counts):
                unknown.append(opt)
            elif sum(counts) == expected_count:
                verified.append(opt)
        if verified:
            return verified
        if not unknown:
            raise ValueError(f"找到预测配置，但其中的测试集均不包含指令要求的 {expected_count} 个结构。请重新选择测试集。")
        for opt in unknown:
            info = f"已有验证记录未能核实测试集是否为 {expected_count} 个结构，请核对测试文件。"
            opt["warning"] = " ".join(filter(None, (opt.get("warning"), info)))
        return unknown
    return options


def _select_comparison(plan, choices):
    if not isinstance(choices, dict) or choices.keys() - {"config", "include_overlap"}:
        raise ValueError("请选择本次查找到的模型和测试集。")
    path = choices.get("config")
    option = next((opt for opt in plan["comparisons"] if opt["config"] == path), None)
    if option is None:
        raise ValueError("请先选择这次要检验的模型和测试集。")
    config = Path(path)
    folder = Path(option["folder"])
    if local_path(folder) != folder or scoped_path(folder, config) != config:
        raise ValueError("比较配置的位置已经变更，请重新查找。")
    _unchanged_file(config, option["config_sha256"])
    params = dict(plan["params"], config=config.relative_to(folder).as_posix())
    overlap = option.get("overlap")
    include = choices.get("include_overlap", False)
    if type(include) is not bool:
        raise ValueError("请明确选择是否包含已知重合结构。")
    if include:
        if not overlap or plan["action"] != "execute" or plan.get("overlap_specified"):
            raise ValueError("这次查找没有可供选择的对应重合记录。")
        _unchanged_file(overlap["validation"], overlap["sha256"])
        params.update(approval_run=overlap["report"], overlap_pair=overlap["pair"])
    elif not plan.get("overlap_specified"):
        if "approval_run" in params:
            params.update(approval_run="", overlap_pair="")
    if plan.get("draft_inputs"):
        check_compare_bindings(folder, params["config"], plan["draft_inputs"])
    plan.update(folder=str(folder), params=params, selected_config=path,
                _accepted_overlap=overlap if include else None)
    run = next((s for s in plan["steps"] if s["id"] == "run"), None)
    if run:
        run["description"] = f"在 {folder} 启动预览的预测命令。"
    return folder


class Guided:
    def __init__(self, store):
        self.store = store
        self.database = Path(store.root) / "guided.sqlite3"
        self.owner = [os.getpid(), process_start(os.getpid())]
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS plans (id TEXT PRIMARY KEY, updated TEXT NOT NULL, body TEXT NOT NULL)")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.database, timeout=20)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def _read(self, db, ident):
        if not isinstance(ident, str):
            raise ValueError("计划编号无效。")
        row = db.execute("SELECT body FROM plans WHERE id=?", (ident,)).fetchone()
        if not row:
            raise KeyError("计划不存在")
        return json.loads(row[0])

    def _save(self, db, plan):
        plan["revision"] += 1
        plan["updated"] = utc_now()
        db.execute("INSERT OR REPLACE INTO plans VALUES (?,?,?)", (plan["id"], plan["updated"],
                   json.dumps(plan, ensure_ascii=False, allow_nan=False)))

    def create(self, folder, skill, action, params, *, summary="", request_id="", hints=None, guide="",
               instruction="", search_only=False, pinned_config="", connection=None):
        folder = local_path(folder)
        spec = _action_spec(skill, action)
        params = catalog._params(spec, params)
        intent = compare_intent(instruction) if skill == "mlip-compare" and instruction else {}
        search_only = search_only or intent.get("search_only", False)
        hints = hints or []
        if not isinstance(hints, list) or len(hints) > 32 or any(
                not isinstance(h, str) or not h or len(h) > 128 or any(ch in h for ch in ("/", "\\", "\x00"))
                for h in hints):
            raise ValueError("搜索提示应为文件名或文件名通配符。")
        for key in ("config", "data", "output"):
            if params.get(key) and not (skill == "mlip-compare" and key == "config" and pinned_config):
                scoped_path(folder, params[key])
        plan = {"id": uuid.uuid4().hex, "folder": str(folder), "skill": skill, "action": action,
                "params": params, "summary": summary, "request_id": request_id, "guide": guide,
                "hints": hints, "matches": [], "candidates": {}, "revision": 0,
                "current": "search", "state": "waiting",
                "steps": _steps(skill, action, folder, params, search_only or intent.get("draft_only")),
                "command": "", "created": utc_now()}
        if intent:
            plan.update(draft_inputs=intent["inputs"], can_draft=False, search_only=search_only,
                        _specific_config=intent["config"], _stop_missing=intent["stop_missing"],
                        _ambiguous=intent["ambiguous"])
            if not (search_only or intent["stop_missing"] or intent["draft_only"]):
                count = re.search(r"(?<![0-9.])([1-9][0-9]{0,8})\s*(?:个|帧|条)\s*(?:测试|参考)?\s*(?:结构|构型|样本)", instruction)
                plan.update(requested_folder=str(folder), _pinned_config=pinned_config, _test_count=int(count[1]) if count else None,
                            overlap_specified=bool(params.get("approval_run") and params.get("overlap_pair")))
                plan["steps"][0]["description"] = ("查找指定的比较配置。" if pinned_config else
                    "从所选目录识别模型，查找该模型已关联的测试集、预测目录和验证记录。")
        with (nullcontext(connection) if connection is not None else self._db()) as db:
            self._save(db, plan)
        return _public(plan)

    def _refresh(self, db, plan):
        if plan["state"] != "running":
            return
        step = _step(plan)
        pid, ticks = plan["_owner"]
        owner_alive = ticks and process_start(pid) == ticks
        if plan.get("_dispatching") and owner_alive:
            return
        if step["job_id"]:
            try:
                job, tail = self.store.log(step["job_id"])
            except KeyError:
                pass  # Reservation is committed before the worker is launched.
            else:
                if job["status"] in ACTIVE:
                    return
                if job["status"] == "succeeded":
                    if step["id"] == "check":
                        message = "检验任务已通过。"
                        if plan["action"] != "check":
                            message += "请确认下一步以生成运行命令。"
                    else:
                        message = "任务已成功完成。"
                    _advance(plan, message)
                else:
                    detail = (job.get("message") or tail.strip())[-1400:]
                    _fail(plan, ("任务已被停止。" if job["status"] == "cancelled" else
                                 f"任务失败（退出码 {job['exit_code']}）。") + detail)
                self._save(db, plan)
                return
        if not owner_alive:
            step["job_id"] = None
            if step["id"] == "write":
                # A process can exit after the no-replace publish and before recording completion.
                draft = plan["draft"]
                path = Path(draft["path"])
                try:
                    published = (not path.is_symlink() and path.is_file() and
                                 path.stat().st_size == len(draft["text"].encode("utf-8")) and
                                 hashlib.sha256(path.read_bytes()).hexdigest() == draft["sha256"])
                except OSError:
                    published = False
                if published:
                    self._wrote_draft(plan)
                    self._save(db, plan)
                    return
            _fail(plan, "工作台在完成此步骤前退出。请查看运行记录；本步骤没有自动重试。")
            self._save(db, plan)

    def get(self, ident, *, connection=None):
        with (nullcontext(connection) if connection is not None else self._db()) as db:
            plan = self._read(db, ident)
            self._refresh(db, plan)
        return _public(plan)

    def recent(self):
        with self._db() as db:
            rows = db.execute("SELECT body FROM plans ORDER BY updated DESC LIMIT 100").fetchall()
            result = []
            for row in rows:
                plan = json.loads(row[0])
                self._refresh(db, plan)
                result.append(_public(plan))
        return result

    def _validate(self, plan, revision, step):
        if (type(revision) is not int or revision != plan["revision"] or
                plan["state"] not in ("waiting", "blocked") or not step or plan["current"] != step):
            raise ApprovalConflict("计划状态已变更，请刷新并确认当前步骤。")

    def cancel(self, ident, revision):
        with self._db() as db:
            plan = self._read(db, ident)
            self._refresh(db, plan)
            self._validate(plan, revision, plan["current"])
            _step(plan).update(status="cancelled", result="用户已取消计划。", finished=utc_now())
            plan.update(state="cancelled", current=None)
            self._save(db, plan)
        return _public(plan)

    def confirm(self, ident, step, revision, *, choices=None):
        with self._db() as db:
            plan = self._read(db, ident)
            self._refresh(db, plan)
            change_to_draft = (step == "draft" and plan.get("can_draft") and
                               plan["current"] == "search" and plan["state"] == "blocked")
            self._validate(plan, revision, "search" if change_to_draft else step)
            if change_to_draft:
                _insert_draft_steps(plan)
                _advance(plan, _step(plan)["result"] + " 用户选择起草配置。")
            item = _step(plan)
            if choices and step not in ("check", "draft"):
                raise ValueError("只能在起草配置或检验输入时选择文件。")
            if item["confirmed"]:
                item["attempts"].append({key: item[key] for key in
                                         ("confirmed", "finished", "status", "result", "job_id", "command")})
            launches_job = step == "run" or (step == "check" and plan["skill"] in catalog.TOOLS)
            job_id = uuid.uuid4().hex if launches_job else None
            item.update(status="running", confirmed=utc_now(), finished=None, result="", job_id=job_id)
            plan.update(state="running", _owner=self.owner, _dispatching=True)
            self._save(db, plan)

        # Run exactly the approved step. A failure never advances to the next operation.
        try:
            folder = Path(plan["folder"])
            if str(local_path(folder)) != plan["folder"]:
                raise ValueError("所选目录的位置已经变更，请重新生成计划。")
            if step == "search":
                self._search(plan, folder)
            elif step == "draft":
                import compare_draft
                if choices is not None and (not isinstance(choices, dict) or set(choices) - DRAFT_FIELDS):
                    raise ValueError("草稿参数名无效。")
                for key, value in (choices or {}).items():
                    if value == "":
                        plan["draft_inputs"].pop(key, None)
                    elif type(value) not in (str, bool, int) or (isinstance(value, str) and len(value) > 4096):
                        raise ValueError("草稿参数格式无效。")
                    else:
                        plan["draft_inputs"][key] = value
                plan["draft"] = compare_draft.preview(folder, plan["params"]["config"], plan["draft_inputs"])
                plan["_ambiguous"] = []
                _advance(plan, plan["draft"]["summary"])
            elif step == "write":
                import compare_draft
                compare_draft.save(folder, plan["params"]["config"], plan["draft"])
                self._wrote_draft(plan)
            elif step == "check":
                if plan.get("_ambiguous"):
                    raise ValueError("指令中包含多个模型或测试集路径。请指定这次使用的一组文件，再生成计划。")
                if plan.get("comparisons"):
                    folder = _select_comparison(plan, choices or {})
                else:
                    plan["params"] = choose_inputs(folder, plan["skill"], plan["params"], plan["candidates"],
                                                   {} if choices is None else choices)
                    if plan.get("draft_inputs"):
                        check_compare_bindings(folder, plan["params"]["config"], plan["draft_inputs"])
                plan["_checked"] = fingerprints(folder, plan["skill"], plan["params"])
                if plan["skill"] in catalog.TOOLS:
                    self._launch(plan, check=True)
                else:
                    _build(plan)
                    _advance(plan, "脚本路径、解释器和参数已核对。")
            elif step == "prepare":
                self._unchanged(plan)
                argv, env = _build(plan)
                plan["_argv"], plan["_env"] = argv, env
                plan["command"] = shlex.join(argv)
                next(s for s in plan["steps"] if s["id"] == "run")["command"] = plan["command"]
                _advance(plan, "命令已准备好。请核对目录及命令后确认提交。")
            elif step == "run":
                self._unchanged(plan)
                self._launch(plan, check=False)
        except Exception as exc:
            # Pre-submit rejections have no worker and no log to open.
            if job_id:
                try:
                    self.store.log(job_id)
                except KeyError:
                    item["job_id"] = None
            _fail(plan, str(exc))
        with self._db() as db:
            plan["_dispatching"] = False
            self._save(db, plan)
            self._refresh(db, plan)
        return _public(plan)

    @staticmethod
    def _search(plan, folder):
        if plan.get("requested_folder"):
            options = _matching_comparisons(plan, folder)
            if options:
                paths = [option["config"] for option in options]
                plan.update(comparisons=options, matches=paths, candidates={"config": paths})
                _advance(plan, "已找到相关预测配置。请核对模型、测试集和运行位置。" if len(options) == 1 else
                         f"找到 {len(options)} 份匹配配置，请选择这次使用的模型和测试集。")
                return
            if plan.get("_pinned_config"):
                _fail(plan, "找不到可用的指定比较配置，请核对该文件及模型、测试集路径。")
                return
        matched, candidates, partial = find_inputs(folder, plan["skill"], plan["params"], plan["hints"])
        specific = plan.get("_specific_config")
        if specific:
            candidates["config"] = [p for p in candidates["config"] if Path(p).name == specific]
        if plan.get("search_only"):
            matched = candidates.get("config", matched)
        plan.update(matches=matched, candidates=candidates)
        message = f"在 {folder} 找到 {len(matched)} 个匹配文件。"
        if specific:
            count = len(candidates["config"])
            message = (f"在 {folder} 找到 {count} 个 {specific}。" if count else
                       f"在 {folder} 的已查找范围内没有找到 {specific}。")
        if partial:
            message += " 部分目录未扫描（权限、深度或数量限制），可指定更小的工作目录。"
        if "draft_inputs" in plan and not plan.get("search_only"):
            plan["can_draft"] = False
            if not candidates["config"]:
                if not specific:
                    message += " 未找到可选的比较配置。"
                if plan["_stop_missing"]:
                    plan["can_draft"] = True
                    _fail(plan, message + " 已按指令停在查找。可以补齐文件后重新查找，或另行确认起草配置。")
                    return
                _insert_draft_steps(plan)
                message += " 可确认起草配置并核对内容。"
        _advance(plan, message)

    @staticmethod
    def _wrote_draft(plan):
        name = plan["params"]["config"]
        plan["candidates"]["config"] = [name]
        if name not in plan["matches"]:
            plan["matches"].append(name)
        next_check = any(s["id"] == "check" for s in plan["steps"])
        message = f"已写入 {plan['draft']['path']}。"
        _advance(plan, message + ("检验输入前仍需单独确认。" if next_check else ""))

    @staticmethod
    def _unchanged(plan):
        evidence = plan.get("_accepted_overlap")
        if evidence:
            _unchanged_file(evidence["validation"], evidence["sha256"])
        if fingerprints(Path(plan["folder"]), plan["skill"], plan["params"]) != plan["_checked"]:
            raise ValueError("已检验的输入文件发生变化。请重新生成计划并检验后再提交。")

    def _launch(self, plan, check):
        argv, env = _build(plan, check)
        if not check and (argv != plan["_argv"] or env != plan["_env"]):
            raise ValueError("命令与确认前的预览不一致。请重新生成计划。")
        step = _step(plan)
        step["command"] = shlex.join(argv)
        # Persist approved argv/inputs before handing work to a detached worker.
        with self._db() as db:
            self._save(db, plan)
        action = "check" if check else plan["action"]
        expected = plan["params"]
        spec = _action_spec(plan["skill"], action)
        expected = {f["key"]: expected.get(f["key"], f["default"]) for f in spec["fields"]}
        entry = self.store.connect(plan["folder"], plan["skill"], action, expected)

        def approved_builder(skill, actual_action, folder, params):
            if (skill, actual_action, str(folder), params) != (plan["skill"], action, plan["folder"], expected):
                raise ValueError("连接参数已被另一个操作修改，请重新确认。")
            return argv, env

        self.store.run(entry["id"], approved_builder, job_id=step["job_id"])
        step["result"] = "检查任务已提交。" if check else "运行任务已提交。"

