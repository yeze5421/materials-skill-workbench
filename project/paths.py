"""Resolve WSL, drive-letter and current-distribution UNC paths on the WSL host."""
import os
from pathlib import Path
import posixpath
import re


def resolve_path(raw, *, base=None, strict=False):
    """Return a WSL absolute Path; a relative input requires an explicit base."""
    if isinstance(raw, Path):
        raw = str(raw)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or len(raw) > 4096:
        raise ValueError("请输入有效的目录或文件路径。")
    value = raw.strip()
    drive = re.match(r"^([A-Za-z]):", value)
    if drive:
        rest = value[2:].replace("\\", "/")
        if not rest.startswith("/"):
            raise ValueError("盘符后需要斜线，请使用 H:\\Project 形式的绝对路径。")
        tail = posixpath.normpath("/" + rest.lstrip("/")).lstrip("/")
        path = Path("/mnt") / drive.group(1).lower() / tail
    elif value.startswith(("\\\\", "//")):
        network = value.replace("\\", "/")[2:].split("/", 2)
        distro = os.environ.get("WSL_DISTRO_NAME") or os.environ.get("SKILL_WSL_DISTRO") or "Ubuntu"
        if (len(network) < 2 or network[0].lower() not in ("wsl.localhost", "wsl$")
                or network[1].casefold() != distro.casefold()):
            raise ValueError(f"UNC 路径请使用当前 WSL 发行版 \\\\wsl.localhost\\{distro}。")
        tail = network[2] if len(network) == 3 else ""
        path = Path(posixpath.normpath("/" + tail.lstrip("/")))
    elif value.startswith("\\"):
        raise ValueError("Windows 根路径需要盘符，例如 H:\\Project。")
    else:
        # Absolute Linux filenames may contain a literal backslash.
        if not value.startswith("/"):
            value = value.replace("\\", "/")
        try:
            path = Path(value).expanduser()
        except RuntimeError as exc:
            raise ValueError("无法解析该用户的主目录。") from exc
        if not path.is_absolute():
            if base is None:
                raise ValueError("请输入绝对路径，或使用 ~/ 开头的路径。")
            base_path = Path(base)
            if not base_path.is_absolute():
                raise ValueError("相对路径需要以任务目录的绝对路径为起点。")
            path = base_path / path
    try:
        return path.resolve(strict=strict)
    except RuntimeError as exc:
        raise ValueError(f"路径含无法解析的符号链接：{path}") from exc


def local_path(raw, *, directory=True):
    """Validate an existing absolute directory or a browser-selected file path."""
    path = resolve_path(raw, strict=True)
    if directory and not path.is_dir():
        raise ValueError("选择的路径应为文件夹。")
    return path
