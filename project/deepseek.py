"""DeepSeek chat with a user-chosen key. Secrets stay out of disk and logs."""
from contextlib import contextmanager
import http.client
import json
import os
import urllib.error
import urllib.request

BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
MAX_ANSWER_BYTES = 4_000_000
MAX_EVENT_BYTES = 1_000_000


class ProviderError(Exception):
    def __init__(self, message, code="upstream", status=None):
        super().__init__(message)
        self.code = code
        self.status = status


def key_for(request):
    value = request.get("key") or os.environ.get("DEEPSEEK_API_KEY", "")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请填写 DeepSeek API Key，或在启动服务时设置 DEEPSEEK_API_KEY。")
    value = value.strip()
    if len(value) > 4096 or not value.isascii() or any(ord(ch) < 33 or ord(ch) == 127 for ch in value):
        raise ValueError("API Key 的格式不正确。")
    return value


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a bearer token to a different origin.
        return None


@contextmanager
def _open_api(path, key, payload=None, *, streaming=False, on_event=None):
    headers = {"Authorization": "Bearer " + key,
               "Accept": "text/event-stream" if streaming else "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode()
    request = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        if on_event is not None:
            on_event("sending", {})
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=100) as response:
            if on_event is not None:
                on_event("connected", {})
            yield response
    except urllib.error.HTTPError as exc:
        reasons = {400: "模型名称或请求参数无效", 401: "API Key 无效", 402: "账户余额不足",
                   403: "该账户没有访问权限", 422: "请求内容未通过校验", 429: "请求过于频繁"}
        exc.close()
        if on_event is not None:
            on_event("connected", {})
        codes = {400: "validation", 401: "auth", 402: "balance", 403: "auth", 422: "validation", 429: "rate_limit"}
        raise ProviderError(f"DeepSeek 返回 HTTP {exc.code}，{reasons.get(exc.code, '请稍后重试')}。",
                            codes.get(exc.code, "upstream"), exc.code) from None
    except TimeoutError:
        raise ProviderError("等待 DeepSeek 响应超时。", "timeout") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ProviderError("等待 DeepSeek 响应超时。", "timeout") from None
        raise ProviderError("连接 DeepSeek 失败，请检查 WSL 网络和代理。", "network") from None
    except http.client.IncompleteRead:
        raise ProviderError("DeepSeek 连接在接收完整响应前中断。", "incomplete") from None
    except (OSError, http.client.HTTPException):
        raise ProviderError("DeepSeek 网络连接失败或中断，请检查 WSL 网络和代理。", "network") from None


def request_api(path, key, payload=None, *, on_event=None):
    with _open_api(path, key, payload, on_event=on_event) as response:
        raw = response.read(MAX_ANSWER_BYTES + 1)
    if len(raw) > MAX_ANSWER_BYTES:
        raise ProviderError("DeepSeek 响应过大。")
    try:
        return json.loads(raw)
    except (UnicodeError, ValueError):
        raise ProviderError("DeepSeek 返回的响应无法读取。") from None


def models(request, on_event=None):
    data = request_api("/models", key_for(request), on_event=on_event)
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ProviderError("DeepSeek 返回的模型列表格式异常。")
    return {"models": [r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]}


def model_for(request):
    model = request.get("model") or DEFAULT_MODEL
    if not isinstance(model, str) or not model.strip() or len(model) > 160:
        raise ValueError("请填写有效的 DeepSeek 模型名称。")
    return model.strip()


def _chat_payload(request, skills):
    model = model_for(request)
    incoming = request.get("messages")
    if not isinstance(incoming, list) or not 1 <= len(incoming) <= 80:
        raise ValueError("请发送 1 至 80 条对话消息。")
    messages = [{"role": "system", "content": (
        "你是材料计算工作台的中文问答助手。回答原理、参数和使用方法。"
        "工作台自带本地分步执行，可以在用户指定的目录查找文件、检验输入、准备命令和提交登记的 Skill，"
        "每步都需要用户点击确认。如用户希望你实际查找或运行，请引导使用聊天里的「分步执行 Skill」并沿用用户指令，"
        "无需让用户打开终端运行 find 或粘贴输出。用户明确索要终端命令时可提供命令。"
        "只有工作台本地步骤的结果才能证明文件存在或任务已执行。保留用户选定的工作目录，不要用模型或测试集所在目录代替。"
    )}]
    context = request.get("context") or {}
    if not isinstance(context, dict):
        raise ValueError("对话上下文格式无效。")
    selected = next((s for s in skills if s["id"] == context.get("skill") or s["name"] == context.get("skill")), None)
    if selected:
        action = next((a for a in selected["actions"] if context.get("action") in (a["id"], a["name"])), None)
        messages[0]["content"] += "\n选中的工具：" + selected["name"] + "。" + selected["description"]
        if action:
            messages[0]["content"] += "\n操作：" + action["name"]
    else:
        messages[0]["content"] += "\n可用工具：" + "、".join(s["name"] for s in skills if s["kind"] == "runnable")
    total = 0
    for msg in incoming:
        if (not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant")
                or not isinstance(msg.get("content"), str) or not msg["content"].strip()):
            raise ValueError("消息应包含角色和非空文字。")
        total += len(msg["content"])
        messages.append({"role": msg["role"], "content": msg["content"]})
    if total > 64000 or messages[-1]["role"] != "user":
        raise ValueError("请缩短对话内容，并以用户问题结束。")
    return {"model": model.strip(), "messages": messages}


def chat(request, skills, on_event=None):
    api_key = key_for(request)
    payload = _chat_payload(request, skills)
    payload["stream"] = False
    response = request_api("/chat/completions", api_key, payload, on_event=on_event)
    try:
        choice = response["choices"][0]
        answer = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        raise ProviderError("DeepSeek 没有返回可显示的回答。") from None
    if on_event is not None:
        if isinstance(answer, str) and answer:
            on_event("content", {"text": answer})
        finish = _finish_event(choice.get("finish_reason"), on_event)
        _usage_event(response, on_event)
        if finish in FINISH_ERRORS:
            raise ProviderError(FINISH_ERRORS[finish], "incomplete")
    if not isinstance(answer, str) or not answer.strip():
        raise ProviderError("DeepSeek 没有返回可显示的回答。", "incomplete")
    return {"answer": answer}


FINISH_ERRORS = {
    "content_filter": "DeepSeek 返回内容过滤状态。",
    "aborted": "DeepSeek 已中断本次生成。",
    "insufficient_system_resource": "DeepSeek 因资源不足中断了生成。",
    "tool_calls": "DeepSeek 返回了此工作台尚未支持的工具调用。",
}


def _finish_event(reason, on_event):
    if reason is None:
        return None
    if not isinstance(reason, str) or (reason not in ("stop", "length") and reason not in FINISH_ERRORS):
        raise ProviderError("DeepSeek 返回了无法识别的结束状态。")
    on_event("finish", {"reason": reason})
    return reason


def _usage_event(packet, on_event):
    usage = packet.get("usage")
    if isinstance(usage, dict):
        counts = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                  if type(usage.get(k)) is int and usage[k] >= 0}
        if counts:
            on_event("usage", counts)


def _event_data(response):
    """Decode bounded SSE records; comment lines are provider keep-alives."""
    lines = []
    size = 0
    while True:
        line = response.readline(MAX_EVENT_BYTES + 1)
        if len(line) > MAX_EVENT_BYTES:
            raise ProviderError("DeepSeek 流式消息过大。")
        if not line or line in (b"\r\n", b"\n"):
            if lines:
                yield b"\n".join(lines)
                lines = []
                size = 0
            if not line:
                break
            continue
        if line.startswith(b"data:"):
            value = line[5:].removeprefix(b" ").rstrip(b"\r\n")
            size += len(value) + 1
            if size > MAX_EVENT_BYTES:
                raise ProviderError("DeepSeek 流式消息过大。")
            lines.append(value)


def streaming_chat(request, skills, on_event):
    """Return visible text and emit transport events as SSE chunks arrive."""
    return streaming_completion(key_for(request), _chat_payload(request, skills), on_event)


def streaming_completion(key, payload, on_event, *, max_bytes=MAX_ANSWER_BYTES):
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    answer_parts = []
    answer_bytes = 0
    finish = None
    with _open_api("/chat/completions", key, payload, streaming=True, on_event=on_event) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ProviderError("DeepSeek 没有返回流式响应。")
        for data in _event_data(response):
            if data.strip() == b"[DONE]":
                break
            try:
                packet = json.loads(data)
            except (ValueError, UnicodeError):
                raise ProviderError("DeepSeek 流式消息无法解析。") from None
            if not isinstance(packet, dict) or "error" in packet:
                raise ProviderError("DeepSeek 返回了流式服务错误。")
            choices = packet.get("choices")
            if not isinstance(choices, list):
                raise ProviderError("DeepSeek 流式消息缺少回答字段。")
            if choices:
                choice = choices[0]
                if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
                    raise ProviderError("DeepSeek 流式回答格式异常。")
                delta = choice["delta"]
                thought = delta.get("reasoning_content")
                if isinstance(thought, str) and thought:
                    on_event("reasoning", {"chars": len(thought)})
                part = delta.get("content")
                if part is not None and not isinstance(part, str):
                    raise ProviderError("DeepSeek 流式正文格式异常。")
                if part:
                    try:
                        answer_bytes += len(part.encode("utf-8"))
                    except UnicodeEncodeError:
                        raise ProviderError("DeepSeek 流式正文编码异常。") from None
                    if answer_bytes > max_bytes:
                        raise ProviderError("DeepSeek 回答过大。", "incomplete")
                    answer_parts.append(part)
                    on_event("content", {"text": part})
                if choice.get("finish_reason") is not None:
                    finish = _finish_event(choice["finish_reason"], on_event)
            _usage_event(packet, on_event)
        else:
            raise ProviderError("DeepSeek 连接已结束，尚未收到完整结束标记。", "incomplete")
    if finish is None:
        raise ProviderError("DeepSeek 未确认生成结束。", "incomplete")
    if finish in FINISH_ERRORS:
        raise ProviderError(FINISH_ERRORS[finish], "incomplete")
    answer = "".join(answer_parts)
    if not answer.strip():
        raise ProviderError("DeepSeek 没有返回可显示的回答。", "incomplete")
    return {"answer": answer}
