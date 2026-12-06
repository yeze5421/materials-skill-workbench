"""Publish a user-reviewed draft as the selected folder's INPUT."""
import codecs
import io
import re
import stat

import fileops
import input_agent
from paths import local_path
from transfers import receive_file


def baseline(folder):
    """Return the same version token the workbench editor uses for this file."""
    path = local_path(folder) / "INPUT"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False, None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("当前目录的 INPUT 是链接、目录或特殊文件。请选择存放普通配置文件的目录。")
    return True, fileops._config(path)[2]


def save(folder, data, skills):
    # The writer also reads the baseline when a draft starts.
    from input_writer import inspect_content

    folder = local_path(folder)
    path = folder / "INPUT"
    expected = data.get("base_hash")
    if "base_hash" not in data or (expected is not None and
            (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected))):
        raise ValueError("缺少有效的 INPUT 预览版本，请重新生成草稿。")
    content = data.get("content")
    if not isinstance(content, str) or not content.strip() or "\0" in content:
        raise ValueError("请输入有效的 INPUT 草稿文本。")
    content = content.removeprefix("\ufeff")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("INPUT 含无效字符，请使用 UTF-8 文本。") from None
    if len(encoded) > input_agent.LIMIT:
        raise ValueError("INPUT 草稿超过 96 KiB。")
    checked = inspect_content(folder, skills, data.get("skill"), content)
    with fileops.SAVE_LOCK:
        existing, current = baseline(folder)
        if current != expected:
            raise fileops.ConflictError("生成草稿后目录中的 INPUT 已发生变化，请保留修改并重新预览。")
        if existing:
            if data.get("replace") is not True:
                raise fileops.ConflictError("目录中已有 INPUT，请先确认替换该文件。")
            # The editor preserves the original BOM and line endings, which can
            # increase the number of bytes relative to the browser's preview.
            raw, old_text, version, _ = fileops._config(path)
            if version != expected:
                raise fileops.ConflictError("INPUT 已被修改，请重新预览。")
            if len(fileops._encode(content, old_text, raw.startswith(codecs.BOM_UTF8))) > input_agent.LIMIT:
                raise ValueError("保存原文件的编码和换行后，INPUT 将超过 96 KiB。")
            fileops.save({"path": str(path), "text": content, "version": expected})
        else:
            try:
                receive_file(folder, "INPUT", io.BytesIO(encoded), len(encoded))
            except FileExistsError:
                raise fileops.ConflictError("保存时目录中出现了 INPUT，请重新预览。") from None
    return {**checked, "path": str(path)}
