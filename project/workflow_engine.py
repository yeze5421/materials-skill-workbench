"""Persist editable skill graphs and gate individual Guided jobs on their predecessors."""
from contextlib import contextmanager
import json
import math
import re
import sqlite3
import uuid

import catalog
from guided import ApprovalConflict
from jobs import utc_now
from paths import local_path, resolve_path


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("工作流或方块编号无效。")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 160 or "\x00" in value:
        raise ValueError(f"{name}请填写 1 至 160 个字符。")
    return value.strip()


def _coordinate(value):
    if type(value) not in (int, float) or abs(value) > 100000 or not math.isfinite(value):
        raise ValueError("方块坐标无效。")
    return value


def validate_graph(data, skills=None):
    """Return a normalized, unstarted graph without checking job inputs or writing files."""
    if not isinstance(data, dict):
        raise ValueError("工作流配置应为对象。")
    folder = local_path(data.get("folder"))
    title = _text(data.get("title", "我的工作流"), "工作流名称")
    registry = {s["id"]: s for s in (catalog.catalog() if skills is None else skills)
                if s["kind"] == "runnable" and s.get("actions")}
    rows, edges = data.get("nodes", []), data.get("edges", [])
    if not isinstance(rows, list) or len(rows) > 64 or not isinstance(edges, list) or len(edges) > 256:
        raise ValueError("每个工作流最多容纳 64 个方块和 256 条连线。")
    nodes = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("方块设置应为对象。")
        key = _identifier(row.get("id"))
        if key in nodes:
            raise ValueError("工作流中有重名的方块编号。")
        skill_id = row.get("skill")
        skill = registry.get(skill_id) if isinstance(skill_id, str) else None
        if not skill:
            raise ValueError("方块使用了未登记或无法运行的 Skill。")
        action = next((a for a in skill["actions"] if a["id"] == row.get("action")), None)
        if not action:
            raise ValueError(f"请选择「{skill['name']}」已登记的操作。")
        params = row.get("params", {})
        if (not isinstance(params, dict) or
                any(not isinstance(v, str) or len(v) > 8192 for v in params.values())):
            raise ValueError("方块操作参数需要填写文本。")
        nodes[key] = {"id": key, "skill": skill_id, "action": action["id"],
                      "label": _text(row.get("label") or skill["name"], "方块名称"),
                      "folder": str(resolve_path(row.get("folder") or folder, base=folder)),
                      "params": catalog._params(action, params),
                      "x": _coordinate(row.get("x", 32 + (index % 4) * 215)),
                      "y": _coordinate(row.get("y", 40 + (index // 4) * 126))}

    parents = {key: set() for key in nodes}
    links = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("连线设置应为对象。")
        source, target = _identifier(edge.get("from")), _identifier(edge.get("to"))
        kind = edge.get("kind", "order")
        if source not in nodes or target not in nodes or source == target:
            raise ValueError("连线两端须为不同的现有方块。")
        if source in parents[target]:
            raise ValueError("两个方块间已有这条连线。")
        if kind not in ("order", "prediction_table"):
            raise ValueError("连线类型无效。")
        if kind == "prediction_table" and (
            (nodes[source]["skill"], nodes[source]["action"]) != ("mlip-compare", "execute")
            or nodes[target]["skill"] != "pipeline" or nodes[target]["action"] not in ("run", "check")
        ):
            raise ValueError("预测表连线需要从「预测并计算误差」接到「绘图与拼图」。")
        parents[target].add(source)
        links.append({"from": source, "to": target, "kind": kind})
    while parents:
        available = {key for key, predecessors in parents.items() if not predecessors}
        if not available:
            raise ValueError("连线形成了循环，请调整顺序后保存。")
        parents = {key: predecessors - available for key, predecessors in parents.items() if key not in available}
    return {"title": title, "folder": str(folder), "nodes": list(nodes.values()), "edges": links}


class Workflows:
    def __init__(self, store, guided):
        self.store = store
        self.guided = guided
        # A node's guide and the graph referencing it must commit together.
        self.database = guided.database
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS graphs (id TEXT PRIMARY KEY, updated TEXT NOT NULL, body TEXT NOT NULL)")

    @contextmanager
    def _db(self, write=False):
        connection = sqlite3.connect(self.database, timeout=30)
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _read(db, ident):
        row = db.execute("SELECT body FROM graphs WHERE id=?", (_identifier(ident),)).fetchone()
        if not row:
            raise KeyError("工作流不存在")
        return json.loads(row[0])

    @staticmethod
    def _revision(flow, data):
        if type(data.get("revision")) is not int or data["revision"] != flow["revision"]:
            raise ApprovalConflict("工作流状态已变化，请刷新后核对当前方块。")

    @staticmethod
    def _write(db, flow):
        flow["revision"] += 1
        flow["updated"] = utc_now()
        db.execute("INSERT OR REPLACE INTO graphs VALUES (?,?,?)",
                   (flow["id"], flow["updated"], json.dumps(flow, ensure_ascii=False, allow_nan=False)))

    def _public(self, flow):
        runs = flow["runs"]
        plans = {key: self.guided.get(run["plan_id"]) for key, run in runs.items()}
        completed = {key for key, plan in plans.items() if plan["state"] == "completed"}
        nodes = []
        for node in flow["nodes"]:
            key = node["id"]
            plan = plans.get(key)
            dependencies = [e["from"] for e in flow["edges"] if e["to"] == key]
            pending = [k for k in dependencies if k not in completed]
            if plan:
                status = {"completed": "done", "cancelled": "blocked", "failed": "blocked",
                          "blocked": "blocked"}.get(plan["state"], "active")
            else:
                status = "waiting" if pending else "ready"
            nodes.append({**node, "status": status, "waiting_for": pending, "plan": plan,
                          "binding": runs.get(key, {}).get("binding")})
        public = {k: v for k, v in flow.items() if k != "runs"}
        return {**public, "started": bool(runs), "nodes": nodes}

    def recent(self):
        with self._db() as db:
            rows = db.execute("SELECT body FROM graphs ORDER BY updated DESC LIMIT 100")
            summaries = []
            for (body,) in rows:
                flow = json.loads(body)
                summaries.append({**{k: flow[k] for k in ("id", "revision", "title", "folder", "updated")},
                                  "node_count": len(flow["nodes"]), "started": bool(flow["runs"])})
            return summaries

    def get(self, ident):
        with self._db() as db:
            flow = self._read(db, ident)
        return self._public(flow)

    def save(self, data):
        graph = validate_graph(data)
        with self._db(write=True) as db:
            if data.get("id"):
                flow = self._read(db, data["id"])
                self._revision(flow, data)
                if flow["runs"]:
                    raise ApprovalConflict("此工作流已经开始。可以复制为新工作流，再修改步骤。")
            else:
                flow = {"id": uuid.uuid4().hex, "revision": 0, "created": utc_now(), "runs": {}}
            flow.update(graph)
            self._write(db, flow)
        return self._public(flow)

    def _select(self, db, data):
        flow = self._read(db, data.get("id"))
        self._revision(flow, data)
        key = _identifier(data.get("node"))
        nodes = {node["id"]: node for node in flow["nodes"]}
        if key not in nodes:
            raise ValueError("所选方块不在工作流中。")
        parents = []
        for edge in flow["edges"]:
            if edge["to"] != key:
                continue
            source = nodes[edge["from"]]
            run = flow["runs"].get(source["id"])
            plan = self.guided.get(run["plan_id"], connection=db) if run else None
            if not plan or plan["state"] != "completed":
                raise ApprovalConflict(f"需要等「{source['label']}」成功完成，才能执行「{nodes[key]['label']}」。")
            parents.append({"edge": edge, "node": source, "plan": plan})
        return flow, nodes[key], parents

    def activate(self, data):
        with self._db(write=True) as db:
            flow, node, parents = self._select(db, data)
            key = node["id"]
            if key in flow["runs"]:
                raise ApprovalConflict("方块已有分步记录，请刷新后继续当前步骤。")
            folder, params, binding = node["folder"], node["params"], None
            if any(p["edge"]["kind"] == "prediction_table" for p in parents):
                from workflow_bindings import prepare
                bound = prepare(flow, node, parents, self.store)
                folder, params, binding = bound["folder"], bound["params"], bound.get("details")
            config = params.get("config") or ""
            instruction = ""
            if node["skill"] == "mlip-compare":
                instruction = "预测并计算误差" if node["action"] == "execute" else "核对模型与测试集"
                if config == "compare.yaml" and not resolve_path(config, base=folder).is_file():
                    config = ""
            plan = self.guided.create(folder, node["skill"], node["action"], params, summary=node["label"],
                                      instruction=instruction, pinned_config=config, connection=db)
            flow["runs"][key] = {"plan_id": plan["id"], "binding": binding}
            self._write(db, flow)
        return self._public(flow)

    def confirm(self, data):
        with self._db(write=True) as db:
            flow, node, _ = self._select(db, data)
            run = flow["runs"].get(node["id"])
            if not run:
                raise ApprovalConflict("请先打开方块的分步计划，核对当前步骤。")
        # Once activated, the node and its dependencies are immutable. The guide's
        # own revision check protects the actual submission after we release the DB.
        self.guided.confirm(run["plan_id"], data.get("step"), data.get("plan_revision"),
                            choices=data.get("choices"))
        with self._db(write=True) as db:
            flow = self._read(db, flow["id"])
            self._write(db, flow)
        return self._public(flow)
