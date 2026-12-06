"""Stream desktop uploads into the chosen WSL directory and publish without replacing files."""
from contextlib import contextmanager
import ctypes
import errno
import os
from pathlib import Path
from uuid import uuid4


def _entry_name(folder, name):
    if (not isinstance(name, str) or not name.strip() or name in (".", "..")
            or any(ch in "/\\" or ord(ch) < 32 or ord(ch) == 127 for ch in name)):
        raise ValueError("请输入一个文件或文件夹名称；名称不能包含路径分隔符或控制字符。")
    # DrvFS exposes Windows device names, NTFS streams and trailing-dot aliases.
    parts = folder.parts
    if len(parts) >= 3 and parts[1] == "mnt" and len(parts[2]) == 1 and parts[2].isalpha():
        device_name = name.split(".", 1)[0].rstrip(" ").upper()
        devices = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
        devices.update(prefix + n for prefix in ("COM", "LPT") for n in "0123456789¹²³")
        if name.endswith((" ", ".")) or any(c in '<>:"|?*' for c in name) or device_name in devices:
            raise ValueError("该名称不能用于 Windows 盘，请换一个名称。")
    return name


@contextmanager
def _open_directory(folder):
    directory = os.open(folder, os.O_PATH | os.O_DIRECTORY)
    try:
        yield directory
    finally:
        os.close(directory)


def _exists_error(name):
    return FileExistsError(errno.EEXIST, "目标目录中已有同名文件或文件夹", name)


def create_folder(folder, name):
    folder = Path(folder)
    name = _entry_name(folder, name)
    with _open_directory(folder) as directory:
        try:
            os.mkdir(name, dir_fd=directory)
        except FileExistsError:
            raise _exists_error(name) from None
    return {"name": name, "path": str(folder / name), "kind": "dir", "size": None}


def _publish(directory, temporary, name):
    try:
        os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        return False
    except FileExistsError:
        raise _exists_error(name) from None
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.ENOSYS):
            raise

    # On filesystems without hard links, use Linux's atomic no-replace rename.
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is not None:
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(directory, os.fsencode(temporary), directory, os.fsencode(name), 1) == 0:
            return True
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise _exists_error(name)
        if error not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
            raise OSError(error, os.strerror(error), name)
    raise OSError(errno.EOPNOTSUPP, "此文件系统无法安全发布上传文件，请选择其他目录。")


def check_upload(folder, name):
    """Check a proposed name before the browser starts sending the file body."""
    folder = Path(folder)
    name = _entry_name(folder, name)
    with _open_directory(folder) as directory:
        try:
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise _exists_error(name)
    return {"ok": True}


def receive_file(folder, name, reader, size):
    folder = Path(folder)
    name = _entry_name(folder, name)
    if type(size) is not int or size < 0:
        raise ValueError("上传文件的字节数无效。")
    with _open_directory(folder) as directory:
        temporary = f".skill-upload-{uuid4().hex}.part"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        renamed = False
        try:
            with os.fdopen(descriptor, "wb") as dest:
                remaining = size
                while remaining:
                    chunk = reader.read(min(remaining, 1024 * 1024))
                    if not chunk or len(chunk) > remaining:
                        raise ValueError("收到的文件长度与声明的大小不一致，请重新上传。")
                    dest.write(chunk)
                    remaining -= len(chunk)
                dest.flush()
                os.fsync(dest.fileno())
            renamed = _publish(directory, temporary, name)
        finally:
            if not renamed:
                os.unlink(temporary, dir_fd=directory)
    return {"name": name, "path": str(folder / name), "kind": "file", "size": size}
