#!/usr/bin/env python3
"""Serve the WSL skill workbench on loopback, using only Python's standard library."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import threading
from urllib.parse import parse_qs, urlsplit

import catalog
import compare_context
import compare_results
import deepseek
import fileops
import guided
import guided_planner
import input_agent
import input_writer
import input_writer_store
import monitor
import preparation
import skill_registry
import structure_projection
import workflow_engine
import workflow_language
from ai_journal import Journal
from ai_requests import DeepSeekCall, RequestFailure
from jobs import Store
from paths import local_path
from transfers import check_upload, create_folder, receive_file

HERE = Path(__file__).resolve().parent
SKILL_ROOT = HERE.parent
HOME = Path.home()
TASK_HOME = Path(os.environ.get("SKILL_WORKBENCH_TASK_HOME") or HOME).expanduser()
APP_ID = "local-materials-skill-workbench"
MAX_BODY = 1_000_000
STATIC_MIME = {"index.html": "text/html", "app.css": "text/css", "app.js": "text/javascript",
               "picker.js": "text/javascript", "preparation.js": "text/javascript", "monitor.js": "text/javascript",
               "fileops.js": "text/javascript", "monitor.css": "text/css", "fileops.css": "text/css",
               "preparation.css": "text/css", "ai-activity.js": "text/javascript", "ai-activity.css": "text/css",
               "guided.js": "text/javascript", "guided.css": "text/css",
               "input-agent.js": "text/javascript", "input-agent.css": "text/css",
               "input-writer.js": "text/javascript", "input-writer.css": "text/css",
               "workflow-canvas.js": "text/javascript", "workflow-canvas.css": "text/css",
               "skill-library.js": "text/javascript", "skill-library.css": "text/css",
               "structure-projection.js": "text/javascript", "structure-projection.css": "text/css"}
TEXT_TYPES = {".md", ".txt", ".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".log", ".csv",
              ".ini", ".cfg", ".in", ".path", ".out", ".xyz", ".extxyz"}
TEXT_NAMES = {"INPUT", "README", "POSCAR", "CONTCAR", "INCAR", "OSZICAR", "OUTCAR", "KPOINTS"}


def files(raw):
    path = local_path(raw)
    items = []
    with os.scandir(path) as it:
        for row in it:
            try:
                is_link = row.is_symlink()
                stat = row.stat()
                directory = row.is_dir()
            except OSError:
                continue
            items.append({"name": row.name, "path": str(path/row.name), "kind": "dir" if directory else "file",
                          "size": None if directory else stat.st_size, "mtime": stat.st_mtime, "is_link": is_link})
    items.sort(key=lambda v: (v["kind"] != "dir", v["name"].startswith("."), v["name"].casefold()))
    return {"path": str(path), "parent": str(path.parent), "items": items[:1500], "truncated": len(items) > 1500}


def file_preview(raw):
    path = local_path(raw, directory=False)
    if not path.is_file():
        raise ValueError("请选择普通文件。")
    editable = fileops.editable(fileops.item_path(raw))
    if not editable and path.suffix.lower() not in TEXT_TYPES and path.name not in TEXT_NAMES:
        raise ValueError("此文件类型只在目录中显示，文本预览支持 INPUT、配置、脚本和日志。")
    with path.open("rb") as stream:
        data = stream.read(64*1024 + 1)
    if b"\x00" in data:
        raise ValueError("此文件包含二进制数据。")
    return {"name": path.name, "path": str(path), "text": data[:64*1024].decode("utf-8-sig", "replace"),
            "truncated": len(data) > 64*1024, "editable": editable}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class UploadBody:
    def __init__(self, stream, size):
        self.stream = stream
        self.remaining = size

    def read(self, n):
        data = self.stream.read(min(n, self.remaining))
        self.remaining -= len(data)
        return data

    def discard_remaining(self):
        while self.remaining:
            if not self.read(1024 * 1024):
                break


class Handler(BaseHTTPRequestHandler):
    server_version = "SkillWorkbench"

    def start_response(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        if length is not None:
            self.send_header("Content-Length", str(length))
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()

    def reply(self, status, body, mime="application/json; charset=utf-8"):
        data = json.dumps(body, ensure_ascii=False).encode() if isinstance(body, dict) else body
        self.start_response(status, mime, len(data))
        self.wfile.write(data)

    def allowed_request(self):
        port = self.server.server_port
        allowed = {f"localhost:{port}", f"127.0.0.1:{port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        return (host in allowed and (not origin or origin.lower() == "http://"+host)
                and self.headers.get("Sec-Fetch-Site", "") != "cross-site")

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, is_post):
        try:
            if not self.allowed_request():
                self.reply(403, {"error": "工作台仅接受来自本机工作台页面的请求。"})
                return
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if not is_post and not url.path.startswith("/api/"):
                return self.static(url.path)
            if not is_post and url.path == "/api/structure-projection/artifact":
                return self.projection_artifact(query)
            if is_post and url.path == "/api/deepseek/stream":
                return self.stream_chat(self.body())
            if is_post and url.path == "/api/upload":
                data = self.upload(query)
            else:
                payload = self.body() if is_post else {k: v[-1] for k, v in query.items()}
                data = self.api(url.path, is_post, payload)
            self.reply(200, data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except RequestFailure as exc:
            self.reply(exc.status, {"error": str(exc), "id": exc.id})
        except PermissionError:
            self.reply(403, {"error": "当前 WSL 用户没有访问权限。"})
        except (fileops.ConflictError, guided.ApprovalConflict) as exc:
            self.reply(409, {"error": str(exc)})
        except FileExistsError:
            self.reply(409, {"error": "目标目录已有同名文件或文件夹，请换一个名称。"})
        except TimeoutError:
            self.reply(408, {"error": "等待文件数据超时，请重新上传。"})
        except (FileNotFoundError, NotADirectoryError, KeyError) as exc:
            self.reply(404, {"error": "目录、文件或记录不存在：" + str(exc)})
        except (ValueError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})
        except deepseek.ProviderError as exc:
            self.reply(502, {"error": str(exc)})
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                self.reply(507, {"error": "目标磁盘的可用空间或配额不足。"})
            else:
                self.reply(400, {"error": "操作失败：" + str(exc)})
        except Exception as exc:
            print("request failure:", type(exc).__name__, file=sys.stderr, flush=True)
            self.reply(500, {"error": "工作台内部错误，请查看启动日志。"})

    def body(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("请求必须使用 application/json。")
        n = int(self.headers.get("Content-Length", "0"))
        if not 0 < n <= MAX_BODY:
            raise ValueError("请求为空或超出大小限制。")
        data = json.loads(self.rfile.read(n))
        if not isinstance(data, dict):
            raise ValueError("请求应是一个 JSON 对象。")
        return data

    def stream_chat(self, data):
        listening = True
        def emit(event):
            nonlocal listening
            if listening:
                try:
                    self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                    self.wfile.flush()
                except OSError:
                    # A page reload detaches the display. Keep the result in the activity log.
                    listening = False
        call = DeepSeekCall(self.server.journal, "chat", data, emit)
        try:
            self.start_response(200, "application/x-ndjson; charset=utf-8")
        except OSError:
            self.server.journal.fail(call.id, "cancelled")
            return
        try:
            call.run(stream=True)
        except RequestFailure as exc:
            emit({"type": "error", "id": call.id, "message": str(exc)})

    def upload(self, query):
        if self.headers.get_content_type() != "application/octet-stream":
            raise ValueError("上传文件须使用 application/octet-stream。")
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit()
                or self.headers.get("Transfer-Encoding")):
            raise ValueError("无法确定文件大小，请重新选择文件。")
        if len(query.get("folder", [])) != 1 or len(query.get("name", [])) != 1:
            raise ValueError("请指定一个目标文件夹和一个文件名。")
        # Limit idle time per read; an active large transfer can take as long as needed.
        self.connection.settimeout(120)
        size = int(lengths[0])
        body = UploadBody(self.rfile, size)
        try:
            folder = local_path(query["folder"][0])
            return receive_file(folder, query["name"][0], body, size)
        except (TimeoutError, ConnectionError):
            raise
        except (OSError, ValueError):
            # Finish reading before replying. WSL localhost forwarding can otherwise
            # stall a browser still sending bytes if the destination changed mid-upload.
            body.discard_remaining()
            raise

    def static(self, path):
        name = path.removeprefix("/static/").lstrip("/") or "index.html"
        if name not in STATIC_MIME:
            return self.reply(404, {"error": "页面不存在。"})
        return self.reply(200, (HERE/"static"/name).read_bytes(), STATIC_MIME[name]+"; charset=utf-8")

    def projection_artifact(self, query):
        path, mime = structure_projection.artifact(self.server.store, query["id"][-1], query["name"][-1])
        with path.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if path.suffix == ".csv":
                self.send_header("Content-Disposition", 'attachment; filename="coordinates.csv"')
            # The interactive scientific figure has its own opaque origin and runs offline.
            self.send_header("Content-Security-Policy", "sandbox allow-scripts allow-downloads; "
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "img-src data: blob:; font-src data:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile)

    def target(self, data):
        folder = local_path(data.get("folder"))
        skill = catalog.find_skill(data.get("skill"))
        if not skill or skill["kind"] != "runnable":
            raise ValueError("请选择有运行入口的 skill。")
        action = next((a for a in skill["actions"] if a["id"] == data.get("action")), None)
        if not action:
            raise ValueError("请选择该 skill 支持的操作。")
        params = data.get("params", {})
        if not isinstance(params, dict) or set(params) - {f["key"] for f in action["fields"]}:
            raise ValueError("操作参数名不正确。")
        if not all(isinstance(v,str) and len(v) <= 8192 and "\x00" not in v for v in params.values()):
            raise ValueError("操作参数须为文字。")
        return str(folder), skill["id"], action["id"], params

    def api(self, path, post, data):
        store = self.server.store
        if not post:
            if path == "/api/health":
                return {"app": APP_ID, "version": 13}
            if path == "/api/workflow/list":
                return {"workflows": self.server.canvas.recent()}
            if path == "/api/workflow/get":
                return {"workflow": self.server.canvas.get(data["id"])}
            if path == "/api/compare/context":
                return compare_context.discover(local_path(data.get("folder"), directory=False), config=data.get("config"))
            if path == "/api/skills":
                return {"skills": catalog.catalog()}
            if path == "/api/skills/detect":
                return input_agent.identify(local_path(data.get("folder")), catalog.catalog())
            if path == "/api/guided/list":
                return {"workflows": self.server.guided.recent()}
            if path == "/api/guided/get":
                return {"workflow": compare_results.with_results(self.server.guided.get(data["id"]), store)}
            if path == "/api/deepseek/activity":
                return self.server.journal.recent()
            if path == "/api/monitor":
                return monitor.snapshot(store)
            if path == "/api/location":
                location = local_path(data.get("path"), directory=False)
                if not (location.is_dir() or location.is_file()):
                    raise ValueError("请选择普通文件或目录。")
                return {"path": str(location), "parent": str(location.parent),
                        "kind": "dir" if location.is_dir() else "file"}
            if path == "/api/init":
                roots = [{"label": name, "path": str(p)} for name, p in
                         (("科研项目", TASK_HOME), ("Skill 库", SKILL_ROOT), ("用户目录", HOME))
                         if p.is_dir()]
                return {"home": str(TASK_HOME), "roots": roots, "skills": catalog.catalog(), "entries": store.entries(),
                        "jobs": store.jobs(), "deepseek": {"configured": bool(os.environ.get("DEEPSEEK_API_KEY")),
                                                         "model": deepseek.DEFAULT_MODEL}}
            if path == "/api/files":
                return files(data.get("path") or str(TASK_HOME))
            if path == "/api/file":
                return file_preview(data.get("path"))
            if path == "/api/jobs":
                return {"jobs": store.jobs()}
            if path == "/api/log":
                job, text = store.log(data["id"])
                return {"job": job, "text": text}
        else:
            if path == "/api/structure-projection/run":
                return structure_projection.submit(store, data)
            if path == "/api/workflow/propose":
                return workflow_language.propose(local_path(data.get("folder")), catalog.catalog(),
                                                 data, self.server.journal)
            if path == "/api/workflow/save":
                return {"workflow": self.server.canvas.save(data)}
            if path == "/api/workflow/activate":
                return {"workflow": self.server.canvas.activate(data)}
            if path == "/api/workflow/confirm":
                return {"workflow": self.server.canvas.confirm(data)}
            if path == "/api/input/draft":
                return input_writer.draft(local_path(data.get("folder")), catalog.catalog(), data, self.server.journal)
            if path == "/api/input/local-draft":
                return input_writer.local_draft(local_path(data.get("folder")), catalog.catalog(), data.get("task"))
            if path == "/api/input/run-choices":
                from plot_inputs import run_choices
                return run_choices(local_path(data.get("folder")), data.get("run"))
            if path == "/api/input/save":
                return input_writer_store.save(local_path(data.get("folder")), data, catalog.catalog())
            if path == "/api/skills/identify":
                return input_agent.identify(local_path(data.get("folder")), catalog.catalog(), data=data,
                                            journal=self.server.journal)
            if path == "/api/skills/add":
                skill = catalog.add_skill(data)
                return {"skill": skill, "skills": catalog.catalog()}
            if path == "/api/skills/remove":
                skill_registry.remove(data.get("id"))
                return {"skills": catalog.catalog()}
            if path == "/api/guided/plan":
                folder = data.get("folder")
                if not isinstance(folder, str) or not folder.strip() or len(folder) > 4096 or "\x00" in folder:
                    raise ValueError("请填写要查找文件的目录。")
                skill = next((item for item in catalog.catalog() if item["id"] == data.get("skill")
                              and item["kind"] == "runnable"), None)
                if not skill:
                    raise ValueError("请选择一个有运行入口的 Skill。")
                plan = guided_planner.propose(self.server.journal, data, skill)
                flow = self.server.guided.create(folder, skill["id"], plan["action"], plan["params"],
                                                 summary=plan["summary"], request_id=plan["request_id"],
                                                 hints=plan["hints"], guide=plan["guide"],
                                                 instruction=data["instruction"], search_only=plan.get("search_only", False),
                                                 pinned_config=(data.get("params") or {}).get("config") or "")
                return {"workflow": flow}
            if path == "/api/guided/confirm":
                flow = self.server.guided.confirm(data["id"], data["step"], data["revision"],
                                                  choices=data.get("choices"))
                return {"workflow": compare_results.with_results(flow, store)}
            if path == "/api/guided/cancel":
                return {"workflow": self.server.guided.cancel(data["id"], data["revision"])}
            if path == "/api/prepare/preview":
                return preparation.preview(data)
            if path == "/api/prepare/create":
                return preparation.create(data)
            file_actions = {"/api/fileops/read": fileops.read, "/api/fileops/save": fileops.save,
                            "/api/fileops/copy": fileops.copy, "/api/fileops/move": fileops.move}
            if path in file_actions:
                return file_actions[path](data)
            if path == "/api/mkdir":
                return create_folder(local_path(data.get("folder")), data.get("name"))
            if path == "/api/upload/check":
                return check_upload(local_path(data.get("folder")), data.get("name"))
            if path in ("/api/connect", "/api/preview"):
                folder, skill, action, params = self.target(data)
                if path == "/api/connect":
                    return {"entry": store.connect(folder, skill, action, params)}
                argv, _ = catalog.build(skill, action, Path(folder), params)
                return {"command": shlex.join([str(arg) for arg in argv]), "folder": folder}
            if path == "/api/run":
                entry = store.get_entry(data["entry"])
                if entry["skill"] == structure_projection.SKILL:
                    return structure_projection.submit(store, entry["params"])
                return {"job": store.run(data["entry"], catalog.build)}
            if path == "/api/stop":
                return {"job": store.stop(data["id"])}
            if path == "/api/remove":
                store.remove(data["id"])
                return {"ok": True}
            if path == "/api/deepseek/test":
                return DeepSeekCall(self.server.journal, "test", data).run()
            if path == "/api/deepseek/chat":
                return DeepSeekCall(self.server.journal, "chat", data).run()
        raise KeyError("API 路径或方法")

    def log_message(self, format, *args):
        # Polling and request parameters need not be persisted in service logs.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--browser-port", type=int, help="Windows 本机转发不可用时使用的备用端口")
    args = parser.parse_args()
    if not all(1 <= p <= 65535 for p in (args.port, args.browser_port) if p is not None):
        parser.error("端口须在 1–65535 范围内。")
    for resource in STATIC_MIME:
        if not (HERE / "static" / resource).is_file():
            parser.exit(1, f"缺少界面文件 {HERE / 'static' / resource}\n")
    state = Path(os.environ.get("SKILL_WORKBENCH_STATE") or HOME/".local/state/skill-workbench").expanduser()
    store = Store(state)
    with ExitStack() as stack:
        server = stack.enter_context(Server(("127.0.0.1", args.port), Handler))
        listeners = [server]
        if args.browser_port and args.browser_port != args.port:
            try:
                listeners.append(stack.enter_context(Server(("127.0.0.1", args.browser_port), Handler)))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
        journal, workflows = Journal(state), guided.Guided(store)
        canvas = workflow_engine.Workflows(store, workflows)
        for listener in listeners:
            listener.store, listener.journal, listener.guided = store, journal, workflows
            listener.canvas = canvas
        if len(listeners) > 1:
            alternate = listeners[1]
            threading.Thread(target=alternate.serve_forever, daemon=True).start()
            stack.callback(alternate.shutdown)
        print(f"{datetime.now().isoformat()}  http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
