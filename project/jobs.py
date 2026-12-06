"""Persistent WSL task entries and detached, locally supervised subprocesses."""
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid


ACTIVE = ("queued", "running")
TAIL_BYTES = 64 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def process_start(pid):
    """Return Linux start ticks for a live PID, including processes with ')' in comm."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[19].decode("ascii") if fields[0] not in (b"Z", b"X") else None


def entry_info(row):
    result = dict(row)
    result["params"] = json.loads(result["params"])
    return result


def job_info(row):
    result = {key: row[key] for key in (
        "id", "entry", "folder", "skill", "action", "status", "created",
        "started", "finished", "exit_code", "message"
    )}
    result["stop_requested"] = bool(row["stop_requested"])
    result["params"] = json.loads(row["params"])
    return result


def child_env(overrides):
    env = dict(os.environ)
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.pop("DEEPSEEK_API_KEY", None)
    return env


class Store:
    def __init__(self, state_dir=None):
        if state_dir is None:
            state_dir = os.environ.get("SKILL_WORKBENCH_STATE") or "~/.local/state/skill-workbench"
        self.root = Path(state_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.logs = self.root / "logs"
        self.logs.mkdir(exist_ok=True, mode=0o700)
        self.database = self.root / "history.sqlite3"
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS entries(
                    id TEXT PRIMARY KEY, folder TEXT NOT NULL, skill TEXT NOT NULL,
                    action TEXT NOT NULL, params TEXT NOT NULL, created TEXT NOT NULL,
                    UNIQUE(folder, skill, action)
                );
                CREATE TABLE IF NOT EXISTS jobs(
                    id TEXT PRIMARY KEY, entry TEXT NOT NULL, folder TEXT NOT NULL,
                    skill TEXT NOT NULL, action TEXT NOT NULL, params TEXT NOT NULL,
                    status TEXT NOT NULL, created TEXT NOT NULL, started TEXT, finished TEXT,
                    exit_code INTEGER, message TEXT, stop_requested INTEGER NOT NULL DEFAULT 0,
                    worker_pid INTEGER, worker_start TEXT, boot TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_entry ON jobs(entry)
                    WHERE status IN ('queued', 'running');
                CREATE INDEX IF NOT EXISTS recent_jobs ON jobs(created);
            """)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.database, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _recover(self, db):
        """A dashboard restart leaves its independent workers alive; a WSL reboot does not."""
        rows = db.execute("SELECT * FROM jobs WHERE status IN ('queued','running')").fetchall()
        for row in rows:
            if (row["boot"] != self.boot_id or not row["worker_pid"] or not row["worker_start"] or
                    process_start(row["worker_pid"]) != row["worker_start"]):
                db.execute("UPDATE jobs SET status='failed', finished=?, message=? WHERE id=?",
                           (utc_now(), "任务监控进程已退出，无法取得命令退出码。", row["id"]))

    def connect(self, folder, skill, action, params):
        path = Path(folder).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise ValueError(f"任务路径应为目录：{path}")
        if not isinstance(params, dict) or not all(isinstance(v, str) and v.strip() for v in (skill, action)):
            raise ValueError("需提供 skill、action 和参数对象。")
        payload = json.dumps(params, ensure_ascii=False, allow_nan=False)
        with self._db(write=True) as db:
            db.execute("""
                INSERT INTO entries(id, folder, skill, action, params, created) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(folder, skill, action) DO UPDATE SET params=excluded.params
            """, (uuid.uuid4().hex, str(path), skill, action, payload, utc_now()))
            return entry_info(db.execute("SELECT * FROM entries WHERE folder=? AND skill=? AND action=?",
                                         (str(path), skill, action)).fetchone())

    def entries(self):
        with self._db() as db:
            return [entry_info(row) for row in db.execute("SELECT * FROM entries ORDER BY created DESC, rowid DESC")]

    def get_entry(self, entry_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
        if row is None:
            raise KeyError(entry_id)
        return entry_info(row)

    def remove(self, entry_id):
        with self._db(write=True) as db:
            self._recover(db)
            if db.execute("SELECT 1 FROM jobs WHERE entry=? AND status IN ('queued','running')",
                          (entry_id,)).fetchone():
                raise ValueError("该连接有正在执行的任务。")
            if db.execute("DELETE FROM entries WHERE id=?", (entry_id,)).rowcount != 1:
                raise KeyError(entry_id)

    def run(self, entry_id, builder_func, *, job_id=None):
        item = self.get_entry(entry_id)
        argv, overrides = builder_func(item["skill"], item["action"], Path(item["folder"]), item["params"])
        if not isinstance(argv, (list, tuple)) or not argv:
            raise ValueError("任务命令需要参数列表。")
        argv = [os.fsdecode(arg) for arg in argv]
        if not os.path.isabs(argv[0]) or any("\x00" in arg for arg in argv):
            raise ValueError("任务可执行文件须为绝对路径，参数须为有效字符串。")
        overrides = dict(overrides or {})
        overrides.pop("DEEPSEEK_API_KEY", None)
        for key, value in overrides.items():
            if (not isinstance(key, str) or not key or "=" in key or "\x00" in key
                    or value is not None and (not isinstance(value, str) or "\x00" in value)):
                raise ValueError("环境变量名称或值无效。")

        if job_id is None:
            job_id = uuid.uuid4().hex
        elif not isinstance(job_id, str) or len(job_id) != 32 or any(ch not in '0123456789abcdef' for ch in job_id):
            raise ValueError("任务编号无效。")
        with self._db(write=True) as db:
            self._recover(db)
            actual = db.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
            if actual is None:
                raise KeyError(entry_id)
            if entry_info(actual)["params"] != item["params"]:
                raise ValueError("连接参数已更新，请重新提交。")
            if db.execute("SELECT 1 FROM jobs WHERE entry=? AND status IN ('queued','running')",
                          (entry_id,)).fetchone():
                raise ValueError("该连接已有待运行或正在运行的任务。")
            db.execute("""
                INSERT INTO jobs(id, entry, folder, skill, action, params, status, created, boot)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)
            """, (job_id, entry_id, item["folder"], item["skill"], item["action"], actual["params"],
                  utc_now(), self.boot_id))
            # Hand the worker an anonymous input file. Command arguments and environment
            # overrides never appear in the supervisor's process title or in the log.
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as spec, self._log_path(job_id).open("xb") as log:
                json.dump({"argv": argv, "env": overrides}, spec, ensure_ascii=False)
                spec.seek(0)
                try:
                    worker = subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                               "--worker", str(self.root), job_id],
                                              stdin=spec, stdout=log, stderr=subprocess.STDOUT,
                                              env=child_env({}), start_new_session=True, close_fds=True)
                except OSError as exc:
                    log.write(f"无法启动监控进程：{exc}\n".encode())
                    db.execute("UPDATE jobs SET status='failed', finished=?, message=? WHERE id=?",
                               (utc_now(), str(exc), job_id))
                else:
                    db.execute("UPDATE jobs SET worker_pid=?, worker_start=? WHERE id=?",
                               (worker.pid, process_start(worker.pid), job_id))
                    threading.Thread(target=worker.wait, daemon=True).start()
            return job_info(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def _log_path(self, job_id):
        return self.logs / f"{job_id}.log"

    def jobs(self):
        with self._db(write=True) as db:
            self._recover(db)
            rows = db.execute("SELECT * FROM jobs ORDER BY created DESC, rowid DESC")
            return [job_info(row) for row in rows]

    def active_jobs(self):
        with self._db(write=True) as db:
            self._recover(db)
            rows = db.execute("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created")
            return [job_info(row) for row in rows]

    def log(self, job_id, *, from_start=False):
        with self._db(write=True) as db:
            self._recover(db)
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        with self._log_path(row["id"]).open("rb") as stream:
            if not from_start:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - TAIL_BYTES))
            text = stream.read(TAIL_BYTES).decode("utf-8", errors="replace")
        return job_info(row), text

    def stop(self, job_id):
        with self._db(write=True) as db:
            self._recover(db)
            db.execute("UPDATE jobs SET stop_requested=1 WHERE id=? AND status IN ('queued','running')", (job_id,))
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            return job_info(row)


def become_subreaper():
    # Linux reparents orphaned descendants (also setsid/double-fork children) to
    # this per-job worker, allowing cancellation without looking up unrelated PIDs.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    if prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def adopted_children(leader):
    pid = os.getpid()
    children_file = Path(f"/proc/self/task/{pid}/children")
    # Reaping a child can reveal newly adopted grandchildren that were not part of
    # the first snapshot. Recheck before declaring a finished leader's tree empty.
    while True:
        live = []
        reaped = False
        for text_pid in children_file.read_text().split():
            child = int(text_pid)
            if child == leader:
                continue
            try:
                if os.waitpid(child, os.WNOHANG)[0] == 0:
                    live.append(child)
                else:
                    reaped = True
            except ChildProcessError:
                continue
        if live or not reaped:
            return live


def monitor(store, job_id, command):
    cancelled = False
    first_signal = None
    group_signal = None
    child_signals = {}
    while True:
        finished = os.waitid(os.P_PID, command.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        with store._db() as db:
            requested = db.execute("SELECT stop_requested FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
        children = adopted_children(command.pid) if finished or requested else []
        if finished and not children:
            break
        if requested:
            cancelled = True
            now = time.monotonic()
            if first_signal is None:
                first_signal = now
            sig = signal.SIGTERM if now - first_signal < 2 else signal.SIGKILL
            if sig != group_signal:
                # WNOWAIT above pins this process's PID/PGID even after its exit.
                try:
                    os.killpg(command.pid, sig)
                except ProcessLookupError:
                    pass
                group_signal = sig
            for child in children:
                if child_signals.get(child) != sig:
                    try:
                        os.kill(child, sig)
                    except ProcessLookupError:
                        pass
            child_signals = dict.fromkeys(children, sig)
        time.sleep(.2)
    code = command.wait()
    status = "cancelled" if cancelled else ("succeeded" if code == 0 else "failed")
    return status, code


def worker_main(root, job_id):
    store = Store(root)
    spec = json.load(sys.stdin.buffer)
    with store._db(write=True) as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if (row is None or row["status"] != "queued" or row["worker_pid"] != os.getpid()
                or row["boot"] != store.boot_id or row["worker_start"] != process_start(os.getpid())):
            return
        command = None
        returncode = None
        message = None
        if row["stop_requested"]:
            status = "cancelled"
        else:
            try:
                become_subreaper()
                command = subprocess.Popen(spec["argv"], cwd=row["folder"], env=child_env(spec["env"]),
                                           stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
            except (OSError, ValueError) as exc:
                print(f"无法启动任务：{exc}", flush=True)
                status, message = "failed", str(exc)
            else:
                db.execute("UPDATE jobs SET status='running', started=? WHERE id=?", (utc_now(), job_id))
        if command is None:
            db.execute("UPDATE jobs SET status=?, finished=?, message=? WHERE id=?",
                       (status, utc_now(), message, job_id))
            return

    try:
        status, returncode = monitor(store, job_id, command)
    except Exception as exc:
        traceback.print_exc()
        status, message = "failed", str(exc)
        # Still the same direct child: monitor only reaps it immediately before returning.
        if command.returncode is None:
            try:
                os.killpg(command.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            returncode = command.wait()
            while True:
                children = adopted_children(command.pid)
                if not children:
                    break
                for child in children:
                    try:
                        os.kill(child, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                time.sleep(.05)
    with store._db(write=True) as db:
        db.execute("UPDATE jobs SET status=?, exit_code=?, finished=?, message=? WHERE id=?",
                   (status, returncode, utc_now(), message, job_id))


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("jobs.py 由工作台调用。")
    worker_main(sys.argv[2], sys.argv[3])
