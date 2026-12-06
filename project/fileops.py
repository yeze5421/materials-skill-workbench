"""Local file management for the WSL workbench."""
import base64
import codecs
import ctypes
from difflib import SequenceMatcher
import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from threading import RLock

from paths import local_path
from transfers import _entry_name

LIMIT = 128 * 1024
SUFFIXES = {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".in", ".path", ".txt", ".md"}
NAMES = {"INPUT", "INCAR", "KPOINTS"}
SAVE_LOCK = RLock()


class ConflictError(ValueError):
    """The selected revision or file identity no longer matches."""


def item_path(raw):
    """Resolve the parent while retaining the selected entry, including symbolic links."""
    if not isinstance(raw, str) or not raw or len(raw) > 4096 or "\0" in raw:
        raise ValueError("请选择一个文件或子文件夹。")
    if raw.startswith("/") and not raw.startswith("//"):
        raw_path = Path(raw)
    else:
        raw_path = Path(raw.replace("\\", "/"))
    if raw_path.name in ("", ".", "..") or str(raw_path.parent) == ".":
        raise ValueError("请选择文件或子文件夹的完整路径。")
    parent = str(raw_path.parent)
    if re.fullmatch(r"[a-zA-Z]:", parent):
        parent += "/"
    path = local_path(parent) / raw_path.name
    path.lstat()
    return path


def editable(path):
    path = Path(path)
    info = path.lstat()
    return (stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT
            and (path.name in NAMES or path.suffix.lower() in SUFFIXES))


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _config(path):
    if path.is_symlink():
        raise ValueError("这是符号链接。请打开原文件编辑，或在原文件所在目录复制独立配置。")
    if not editable(path):
        raise ValueError("编辑器支持 128 KiB 以内的文本配置。")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode):
            raise ValueError("请选择普通文本文件。")
        raw = stream.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("文本大小超过 128 KiB。")
        if _identity(initial) != _identity(os.fstat(fd)):
            raise ConflictError("读取时文件发生变化，请重新打开。")
    if b"\0" in raw:
        raise ValueError("文件包含二进制内容，不能作为配置编辑。")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("当前配置使用其他字符编码，编辑器支持 UTF-8。") from None
    version = hashlib.sha256(repr(_identity(initial)).encode() + raw).hexdigest()
    return raw, text, version, initial


def read(data):
    path = item_path(data.get("path"))
    _, text, version, _ = _config(path)
    return {"path": str(path), "text": text.replace("\r\n", "\n").replace("\r", "\n"), "version": version}


def _encode(new, old, bom):
    if not isinstance(new, str) or "\0" in new:
        raise ValueError("请输入有效的配置文本。")
    endings = re.findall(r"\r\n|\r|\n", old)
    usual = max(dict.fromkeys(endings), key=endings.count) if endings else "\n"
    lines = new.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    updated = [usual] * (len(lines) - 1)
    if any(end != usual for end in endings):
        old_lines = re.split(r"\r\n|\r|\n", old)
        for action, i, j, k, l in SequenceMatcher(None, old_lines, lines).get_opcodes():
            if action in ("equal", "replace"):
                for offset in range(min(j-i, l-k, len(endings)-i, len(updated)-k)):
                    updated[k+offset] = endings[i+offset]
    text = "".join(line + end for line, end in zip(lines, updated)) + lines[-1]
    result = (codecs.BOM_UTF8 if bom else b"") + text.encode("utf-8")
    if len(result) > LIMIT:
        raise ValueError("文本大小超过 128 KiB。")
    return result


def _commit_config(temp, path, original, info, encoded):
    # Keep the exact displaced entry until its bytes are verified. A file can
    # be replaced by an external editor between the last version check and commit.
    previous = temp
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if not rename or rename(-100, os.fsencode(temp), -100, os.fsencode(path), 2):
        code = ctypes.get_errno() if rename else errno.ENOSYS
        if _disk_path(path) and code in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
            previous = temp.with_suffix(".previous")
            _powershell_move("[IO.File]::Replace(" + ",".join(map(_win_literal, (temp, path, previous))) + ")", path)
        else:
            raise OSError(code, os.strerror(code), str(path))
    try:
        displaced = previous.lstat()
        if (_identity(displaced)[:-1] == _identity(info)[:-1] and previous.read_bytes() == original):
            previous.unlink()
            return
        # When there was a further outside edit, preserve both versions and give
        # the user the recoverable path. Ordinary stale writes restore the latest disk file.
        if path.is_symlink() or not path.is_file() or path.stat().st_size != len(encoded) or path.read_bytes() != encoded:
            raise ConflictError("保存时文件再次被修改。")
        os.replace(previous, path)
        raise ConflictError("保存时文件被其他程序修改，请重新载入当前版本。")
    finally:
        if os.path.lexists(previous):
            raise ConflictError(f"有并发修改，先前占用此路径的版本已保留在 {previous}。")


def save(data):
    path = item_path(data.get("path"))
    with SAVE_LOCK:
        original, old_text, version, info = _config(path)
        if data.get("version") != version:
            raise ConflictError("打开后文件已被修改，请保留自己的文本并重新载入当前版本。")
        encoded = _encode(data.get("text"), old_text, original.startswith(codecs.BOM_UTF8))
        if encoded != original:
            if not os.access(path, os.W_OK):
                raise PermissionError(str(path))
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".edit-", delete=False) as f:
                temp = Path(f.name)
                stage_id = os.fstat(f.fileno())
            try:
                with temp.open("wb") as output:
                    output.write(encoded)
                    output.flush()
                    os.fsync(output.fileno())
                owner = temp.stat()
                if (owner.st_uid, owner.st_gid) != (info.st_uid, info.st_gid):
                    os.chown(temp, info.st_uid, info.st_gid)
                shutil.copystat(path, temp, follow_symlinks=False)
                os.utime(temp, None)
                if _config(path)[2] != version:
                    raise ConflictError("保存前文件发生变化，请重新载入当前版本。")
                _commit_config(temp, path, original, info, encoded)
            finally:
                if os.path.lexists(temp) and os.path.samestat(temp.lstat(), stage_id):
                    temp.unlink()
        return {"path": str(path), "version": _config(path)[2]}


def _disk_path(path):
    parts = path.parts
    if len(parts) >= 3 and parts[1] == "mnt" and re.fullmatch("[a-zA-Z]", parts[2]):
        return parts[2].upper() + ":\\" + "\\".join(parts[3:])
    return None


def _win_literal(path):
    return "'" + _disk_path(path).replace("'", "''") + "'"


def _powershell_move(statement, target):
    code = "try {" + statement + ";exit 0} catch {exit ($_.Exception.GetBaseException().HResult -band 255)}"
    encoded = base64.b64encode(code.encode("utf-16le")).decode("ascii")
    executable = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode:
        if result.returncode in (80, 183):
            raise FileExistsError(str(target))
        raise OSError(errno.EIO, f"Windows 文件操作失败，系统错误 {result.returncode}", str(target))


def _windows_rename(source, target):
    # DrvFS can reject renameat2 flags. .NET invokes a native no-replace move.
    kind = "Directory" if source.is_dir() and not source.is_symlink() else "File"
    cmd = "[IO." + kind + "]::Move(" + _win_literal(source) + "," + _win_literal(target) + ")"
    _powershell_move(cmd, target)


def _rename(source, target):
    fn = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if fn and fn(-100, os.fsencode(source), -100, os.fsencode(target), 1) == 0:
        return
    code = ctypes.get_errno() if fn else errno.ENOSYS
    if code in (errno.EEXIST, errno.ENOTEMPTY):
        raise FileExistsError(str(target))
    if code in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS) and _disk_path(source) and _disk_path(target):
        return _windows_rename(source, target)
    raise OSError(code, os.strerror(code), str(target))


def _snapshot(root, target_folder):
    result = {}
    def visit(path):
        info = path.lstat()
        relative = path.relative_to(root)
        _entry_name(target_folder, path.name)
        result[relative] = _identity(info)
        if stat.S_ISDIR(info.st_mode):
            if path != root and path.is_mount():
                raise ValueError(f"目录内含其他挂载点，请单独操作：{path}")
            for entry in path.iterdir():
                visit(entry)
        elif not (stat.S_ISLNK(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise ValueError(f"目录含特殊设备或管道，不能复制：{path}")
    visit(root)
    return result


def _copy_file(source, target):
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as inp:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ConflictError("复制期间源文件类型发生变化。")
        with open(target, "xb") as out:
            shutil.copyfileobj(inp, out, 1024 * 1024)
            out.flush()
            os.fsync(out.fileno())
    shutil.copystat(source, target, follow_symlinks=False)
    return target


def _copy_item(source, stage):
    if source.is_symlink():
        stage.symlink_to(os.readlink(source))
    elif source.is_dir():
        links = {}
        def copy_member(src, dst):
            record = os.lstat(src)
            key = (record.st_dev, record.st_ino)
            if record.st_nlink > 1 and key in links:
                try:
                    os.link(links[key], dst)
                    return dst
                except OSError as exc:
                    if exc.errno not in (errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS):
                        raise
            _copy_file(src, dst)
            if record.st_nlink > 1:
                links[key] = dst
            return dst
        shutil.copytree(source, stage, symlinks=True, copy_function=copy_member)
    else:
        _copy_file(source, stage)


def _retire(source, existing):
    # Isolate the verified source before removal; additions are never removed by rmtree.
    directory = Path(tempfile.mkdtemp(prefix=".move-", dir=source.parent))
    stash = directory / "source"
    try:
        _rename(source, stash)
        try:
            actual = _snapshot(stash, source.parent)
            root = Path(".")
            if actual.keys() != existing.keys() or actual[root][:-1] != existing[root][:-1]:
                raise ConflictError("复制期间源项目发生变化，已保留两处文件。")
            if any(actual[key] != existing[key] for key in actual if key != root):
                raise ConflictError("源目录的内容已变化，已保留两处文件。")
            if stash.is_dir() and not stash.is_symlink():
                unlinked = set()
                for folder, children, files, fd in os.fwalk(stash, topdown=False, follow_symlinks=False):
                    relative = Path(folder).relative_to(stash)
                    for name in files + children:
                        expected = existing.get(relative / name)
                        now = os.stat(name, dir_fd=fd, follow_symlinks=False)
                        if not expected or (now.st_dev, now.st_ino) != expected[:2]:
                            raise ConflictError("源目录发生变化，目标副本已保存。")
                        if stat.S_ISDIR(now.st_mode):
                            os.rmdir(name, dir_fd=fd)
                        else:
                            identity = _identity(now)
                            # Removing another hard link changes the inode ctime.
                            if identity[:-1] != expected[:-1] or (identity != expected and expected[:2] not in unlinked):
                                raise ConflictError("源文件发生变化，目标副本已保存。")
                            os.unlink(name, dir_fd=fd)
                            if now.st_nlink > 1:
                                unlinked.add(expected[:2])
                stash.rmdir()
            else:
                stash.unlink()
        except BaseException as failure:
            try:
                _rename(stash, source)
            except OSError:
                raise ConflictError(f"目标副本已保存，原位置未能恢复，源项目保留在 {stash}。") from failure
            raise ConflictError(f"目标副本已保存，原位置仍有源文件。{failure}") from failure
    finally:
        if not os.path.lexists(stash):
            directory.rmdir()


def _transfer(data, move_item):
    source = item_path(data.get("path"))
    folder = local_path(data.get("folder"))
    target = folder / _entry_name(folder, source.name)
    is_dir = source.is_dir() and not source.is_symlink()
    if source.is_mount() and not source.is_symlink():
        raise ValueError("请选择挂载点内的一个文件或子目录。")
    if is_dir and any(source.samefile(parent) for parent in (folder, *folder.parents)):
        raise ValueError("目标不能是源文件夹本身或它的子目录。")
    if os.path.lexists(target):
        raise FileExistsError(str(target))
    result = {"path": str(target), "folder": str(folder), "name": source.name}
    if move_item and source.lstat().st_dev == folder.stat().st_dev:
        try:
            _rename(source, target)
            return result
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
    before = _snapshot(source, folder)
    with tempfile.TemporaryDirectory(prefix=".copy-", dir=folder) as tmp:
        stage = Path(tmp) / source.name
        _copy_item(source, stage)
        if _snapshot(source, folder) != before:
            raise ConflictError("复制期间源项目发生变化，请稍后重试。")
        _rename(stage, target)
    if move_item:
        _retire(source, before)
    return result


def copy(data):
    return _transfer(data, False)


def move(data):
    return _transfer(data, True)

