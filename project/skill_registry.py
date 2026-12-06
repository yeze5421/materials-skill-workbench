"""Persist links to user-selected skill folders and their original entry files."""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import uuid

from paths import local_path, resolve_path


def _database():
    state = os.environ.get("SKILL_WORKBENCH_STATE") or "~/.local/state/skill-workbench"
    return Path(state).expanduser() / "skill-library.sqlite3"


@contextmanager
def _connect():
    database = _database()
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(database, timeout=20)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS skills (
                id TEXT PRIMARY KEY, path TEXT NOT NULL, entry TEXT NOT NULL,
                name TEXT NOT NULL, UNIQUE(path, entry)
            )""")
            yield db
    finally:
        db.close()


def records():
    if not _database().is_file():
        return []
    with _connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM skills ORDER BY rowid")]


def get(skill_id):
    if not _database().is_file():
        return None
    with _connect() as db:
        row = db.execute("SELECT * FROM skills WHERE id=?", (skill_id,)).fetchone()
    return dict(row) if row else None


def guide_name(folder):
    for name in ("SKILL.md", "README.md"):
        path = folder / name
        if path.is_file() and path.resolve().is_relative_to(folder):
            return name
    return ""


def entry_file(folder, entry):
    script = resolve_path(entry, base=folder)
    if not script.is_relative_to(folder):
        raise ValueError("入口脚本需要位于所选 Skill 目录内。")
    if script.suffix.lower() not in (".py", ".sh", ".bash"):
        raise ValueError("入口脚本请选择 Python（.py）或 Bash（.sh、.bash）文件。")
    if not script.is_file():
        raise ValueError(f"找不到入口脚本：{script}")
    return script


def register(path, entry, name):
    folder = local_path(path)
    if not isinstance(entry, str) or not isinstance(name, str):
        raise ValueError("入口路径和显示名称应为文本。")
    name = name.strip()
    if len(name) > 120 or (name and not name.isprintable()):
        raise ValueError("显示名称请使用不超过 120 个字符的单行文本。")
    entry = entry.strip()
    if entry:
        entry = str(entry_file(folder, entry).relative_to(folder))
    elif not guide_name(folder):
        raise ValueError("这个文件夹没有 SKILL.md 或 README.md，请选择一个入口脚本。")
    with _connect() as db:
        db.execute("""INSERT INTO skills (id, path, entry, name) VALUES (?, ?, ?, ?)
                     ON CONFLICT(path, entry) DO UPDATE SET name = excluded.name
                     WHERE excluded.name != ''""",
                   ("local-" + uuid.uuid4().hex, str(folder), entry, name))
        row = db.execute("SELECT * FROM skills WHERE path=? AND entry=?", (str(folder), entry)).fetchone()
    return dict(row)


def remove(skill_id):
    if not isinstance(skill_id, str) or not _database().is_file():
        raise ValueError("请选择已添加到工作台的 Skill。")
    with _connect() as db:
        if db.execute("DELETE FROM skills WHERE id=?", (skill_id,)).rowcount != 1:
            raise ValueError("该 Skill 没有自定义登记记录。")
