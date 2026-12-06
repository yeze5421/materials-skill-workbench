"""Track a single user-initiated DeepSeek request and its observable progress."""
import os

import catalog
import deepseek


class RequestFailure(Exception):
    def __init__(self, request_id, status, message):
        super().__init__(message)
        self.id = request_id
        self.status = status


class DeepSeekCall:
    def __init__(self, journal, kind, data, emit=None):
        self.journal = journal
        self.kind = kind
        self.data = data
        self.emit = emit
        self.stage = "queued"
        self.chars = 0
        self.usage = None
        self.finish_reason = None
        model = (data.get("model") or deepseek.DEFAULT_MODEL) if kind != "test" else None
        if model == data.get("key") or model == os.environ.get("DEEPSEEK_API_KEY"):
            model = None
        self.id = journal.begin(kind, model)

    def push(self, event_type, **values):
        if self.emit:
            self.emit({"type": event_type, "id": self.id, **values})

    def observe(self, kind, payload):
        if kind == "usage":
            self.usage = payload
            self.journal.event(self.id, "usage", {"usage": payload})
            return
        if kind == "finish":
            self.finish_reason = payload.get("reason")
            return
        stage = {"sending": "sent", "connected": "connected", "reasoning": "thinking", "content": "content"}[kind]
        counts = {}
        if kind == "content":
            counts["chars"] = len(payload["text"])
            self.chars += counts["chars"]
        elif kind == "reasoning":
            counts["chars"] = payload.get("chars", 0)
        self.journal.event(self.id, stage, counts)
        if stage != self.stage:
            self.stage = stage
            self.push("phase", stage=stage)
        if kind == "content":
            self.push("delta", text=payload["text"])

    def run(self, *, stream=False, operation=None):
        self.push("start", stage=self.stage)
        try:
            if operation is not None:
                result = operation(self.observe)
            elif self.kind == "test":
                result = deepseek.models(self.data, on_event=self.observe)
            elif stream:
                result = deepseek.streaming_chat(self.data, catalog.catalog(), self.observe)
            else:
                result = deepseek.chat(self.data, catalog.catalog(), on_event=self.observe)
        except deepseek.ProviderError as exc:
            self.journal.fail(self.id, exc.code, http_status=exc.status, finish_reason=self.finish_reason)
            raise RequestFailure(self.id, 502, str(exc)) from None
        except (ValueError, TypeError):
            # Do not serialize input values or arbitrary exceptions to the journal.
            has_key = bool(self.data.get("key") or os.environ.get("DEEPSEEK_API_KEY"))
            reason = "validation" if has_key else "missing_key"
            self.journal.fail(self.id, reason)
            message = "请检查模型名称、API Key 格式和对话内容。" if has_key else "请填写 DeepSeek API Key，或在启动服务时设置 DEEPSEEK_API_KEY。"
            raise RequestFailure(self.id, 400, message) from None
        except Exception:
            self.journal.fail(self.id, "unknown")
            raise RequestFailure(self.id, 500, "工作台处理请求时出错。") from None

        count = len(result["models"]) if self.kind == "test" else None
        self.journal.finish(self.id, usage=self.usage, finish_reason=self.finish_reason, model_count=count)
        self.push("done", chars=self.chars, usage=self.usage, finish_reason=self.finish_reason)
        return {**result, "id": self.id}
