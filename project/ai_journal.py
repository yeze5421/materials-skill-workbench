"""Persistent local DeepSeek request metadata. Do not retain messages, deltas or keys."""
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from jobs import process_start


HISTORY_LIMIT = 100
STAGES = ("queued", "sent", "connected", "thinking", "content")
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
INCOMPLETE_REASONS = {
    "content_filter": "DeepSeek 因内容过滤结束了回答。",
    "insufficient_system_resource": "DeepSeek 因服务资源不足中断了回答。",
    "aborted": "DeepSeek 已中断本次回答。",
    "tool_calls": "DeepSeek 返回了工具调用，未提供完整文字回答。",
}
FINISH_REASONS = {"stop", "length", *INCOMPLETE_REASONS}
ERROR_MESSAGES = {
    "missing_key": "缺少 DeepSeek API Key。",
    "auth": "DeepSeek 未通过身份验证，请检查 API Key 和访问权限。",
    "network": "未能连接 DeepSeek，或连接在传输时断开。",
    "rate_limit": "DeepSeek 请求频率达到限制。",
    "balance": "DeepSeek 账户余额不足。",
    "timeout": "等待 DeepSeek 响应超时。",
    "incomplete": "未收到完整的文字回答或有效结束标记。",
    "upstream": "DeepSeek 返回服务或响应错误。",
    "validation": "请求未通过参数校验。",
    "plan_format": "DeepSeek 返回的计划与所选 Skill 的操作或参数不匹配。",
    "draft_format": "DeepSeek 返回的内容无法作为所选 Skill 的 INPUT，请核对需求后重试。",
    "cancelled": "请求已取消。",
    "interrupted": "本地服务已退出，无法确认此请求的最终结果。",
    "unknown": "请求未能完成。",
}


def _model(value):
    if (isinstance(value, str) and "sk-" not in value.lower()
            and re.fullmatch(r"deepseek-[A-Za-z0-9][A-Za-z0-9.-]{0,80}", value)):
        return value
    return None


def _number(value):
    return type(value) is int and 0 <= value <= 2**53-1


def _usage(raw):
    if not isinstance(raw, dict):
        return {}
    return {key: raw[key] for key in TOKEN_FIELDS if _number(raw.get(key))}


def _iso(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="milliseconds")


def _ms(start, end):
    return max(0, round((end - start) * 1000))


def _stage(record, stage, now):
    record["stage"] = stage
    record["updated"] = now
    record["events"].append({"stage": stage, "at": _iso(now), "elapsed_ms": _ms(record["started"], now)})


def _public(record, now):
    result = dict(record)
    started = result.pop("started")
    updated = result.pop("updated")
    finished = result.pop("finished")
    result.update(started_at=_iso(started), updated_at=_iso(updated),
                  finished_at=_iso(finished) if finished is not None else None,
                  elapsed_ms=_ms(started, now if finished is None else finished))
    result["events"] = list(record["events"])
    result["usage"] = dict(record["usage"])
    return result


class Journal:
    def __init__(self, state_dir):
        directory = Path(state_dir).expanduser().resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "deepseek.sqlite3"
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.pid = os.getpid()
        self.birth = process_start(self.pid)
        self.lock = threading.RLock()
        self.active = {}
        self.last_flush = {}
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY, started REAL NOT NULL, status TEXT NOT NULL,
                    boot TEXT NOT NULL, pid INTEGER NOT NULL, birth TEXT, data TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS request_order ON requests(status, started)")
                self._recover(db)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=8)

    def _prune(self, db):
        db.execute("""DELETE FROM requests WHERE id IN (
            SELECT id FROM requests WHERE status != 'active' ORDER BY started DESC, rowid DESC
            LIMIT -1 OFFSET ?)""", (HISTORY_LIMIT,))

    def _recover(self, db):
        for key, boot, pid, birth, raw in db.execute(
                "SELECT id, boot, pid, birth, data FROM requests WHERE status='active'").fetchall():
            if boot == self.boot and birth and process_start(pid) == birth:
                continue
            record = json.loads(raw)
            # Last confirmed activity is the last known request time after a crash.
            record.update(status="interrupted", error=ERROR_MESSAGES["interrupted"],
                          error_code="interrupted", finished=record["updated"])
            _stage(record, "interrupted", record["updated"])
            db.execute("UPDATE requests SET status='interrupted', data=? WHERE id=? AND status='active'",
                       (json.dumps(record, ensure_ascii=False), key))
        self._prune(db)

    def _save(self, record):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE requests SET status=?, data=? WHERE id=? AND status='active'",
                       (record["status"], json.dumps(record, ensure_ascii=False), record["id"]))
            if record["status"] != "active":
                self._prune(db)
        self.last_flush[record["id"]] = time.monotonic()

    def begin(self, kind, model=None):
        if kind not in ("chat", "test", "plan", "identify", "input_draft", "workflow_draft"):
            raise ValueError("未识别的 DeepSeek 请求类型。")
        now = time.time()
        key = uuid.uuid4().hex
        record = dict(id=key, kind=kind, model=_model(model), status="active", started=now,
                      finished=None, chars=0, reasoning_chars=0, usage={}, error=None, error_code=None,
                      http_status=None, finish_reason=None, model_count=None, events=[])
        _stage(record, "queued", now)
        with self.lock:
            with closing(self._connect()) as db, db:
                db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?)",
                           (key, now, "active", self.boot, self.pid, self.birth, json.dumps(record)))
            self.active[key] = record
            self.last_flush[key] = time.monotonic()
        return key

    def event(self, key, kind, payload=None):
        if kind not in STAGES and kind != "usage":
            return
        payload = payload if isinstance(payload, dict) else {}
        with self.lock:
            record = self.active.get(key)
            if record is None:
                return
            now = time.time()
            record["updated"] = now
            advanced = kind != "usage" and STAGES.index(kind) > STAGES.index(record["stage"])
            if advanced:
                _stage(record, kind, now)
            if kind in ("thinking", "content"):
                count = payload.get("chars")
                if not _number(count):
                    text = payload.get("text")
                    count = len(text) if isinstance(text, str) else 0
                record["reasoning_chars" if kind == "thinking" else "chars"] += count
            if kind == "usage":
                record["usage"].update(_usage(payload.get("usage", payload)))
            if advanced or kind == "usage" or time.monotonic() - self.last_flush[key] >= 0.5:
                self._save(record)

    def finish(self, key, usage=None, finish_reason=None, model_count=None):
        with self.lock:
            record = self.active.get(key)
            if record is None:
                return
            record["usage"].update(_usage(usage))
            if isinstance(finish_reason, str) and finish_reason in FINISH_REASONS:
                record["finish_reason"] = finish_reason
            if _number(model_count):
                record["model_count"] = model_count
            self._end(record, "succeeded")

    def fail(self, key, reason="unknown", http_status=None, finish_reason=None):
        with self.lock:
            record = self.active.get(key)
            if record is None:
                return
            code = reason if isinstance(reason, str) and reason in ERROR_MESSAGES else "unknown"
            record.update(error_code=code, error=ERROR_MESSAGES[code])
            if isinstance(finish_reason, str) and finish_reason in FINISH_REASONS:
                record["finish_reason"] = finish_reason
                if code == "incomplete" and finish_reason in INCOMPLETE_REASONS:
                    record["error"] = INCOMPLETE_REASONS[finish_reason]
            if _number(http_status) and 400 <= http_status <= 599:
                record["http_status"] = http_status
            self._end(record, "failed")

    def _end(self, record, status):
        now = time.time()
        record.update(status=status, finished=now)
        _stage(record, status, now)
        self._save(record)
        del self.active[record["id"]]
        del self.last_flush[record["id"]]

    def recent(self):
        with self.lock, closing(self._connect()) as db:
            now = time.time()
            rows = db.execute("SELECT id, data FROM requests ORDER BY started DESC, rowid DESC")
            return {"requests": [_public(self.active.get(key) or json.loads(raw), now) for key, raw in rows]}
