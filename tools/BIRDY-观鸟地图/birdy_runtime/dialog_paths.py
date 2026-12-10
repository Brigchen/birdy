# -*- coding: utf-8 -*-
"""文件/文件夹选择对话框的起始目录解析。

原则：
1. 优先使用该入口上一次成功选择的位置；
2. 路径已失效时，使用当前业务输入/输出路径；
3. 再回退到本机常见的照片导入、图片、视频或输出目录；
4. 最后才使用用户主目录，绝不把代码目录当作照片默认位置。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

try:
    from PyQt5.QtCore import QStandardPaths
except ImportError:  # 纯函数测试/无 GUI 环境
    QStandardPaths = None


def _existing_dir(path: Any) -> str:
    text = str(path or "").strip().strip('"')
    if not text:
        return ""
    try:
        p = Path(text).expanduser()
        if p.is_dir():
            return str(p.resolve())
        if p.is_file():
            p = p.parent
        elif p.suffix:
            # 保存对话框选中的新文件尚不存在；只要父目录存在即可使用。
            p = p.parent
        if p.is_dir():
            return str(p.resolve())
    except (OSError, ValueError):
        return ""
    return ""


def _system_dir(location: Any) -> str:
    if QStandardPaths is None:
        return ""
    try:
        values = QStandardPaths.standardLocations(location)
    except Exception:
        return ""
    for value in values:
        found = _existing_dir(value)
        if found:
            return found
    return ""


def common_photo_dirs() -> Iterable[str]:
    """本机常见的照片导入/暂存位置，按优先级排列。"""
    home = Path.home()
    candidates = [
        os.environ.get("BIRDY_PHOTO_IMPORT_DIR", ""),
        r"D:\photo",
        r"D:\Photos",
        r"D:\DCIM",
        r"E:\photo",
        r"E:\DCIM",
        str(home / "Pictures"),
        str(home / "DCIM"),
        str(home / "Desktop"),
    ]
    for value in candidates:
        found = _existing_dir(value)
        if found:
            yield found
    pictures = _system_dir(QStandardPaths.PicturesLocation if QStandardPaths else None)
    if pictures:
        yield pictures
    desktop = _system_dir(QStandardPaths.DesktopLocation if QStandardPaths else None)
    if desktop:
        yield desktop


def common_video_dirs() -> Iterable[str]:
    home = Path.home()
    yield from common_photo_dirs()
    for value in (
        str(home / "Videos"),
        r"D:\Videos",
        r"D:\video",
    ):
        found = _existing_dir(value)
        if found:
            yield found
    movies = _system_dir(QStandardPaths.MoviesLocation if QStandardPaths else None)
    if movies:
        yield movies


def common_output_dirs() -> Iterable[str]:
    """归档/水印/导出等输出目录的常见位置。"""
    home = Path.home()
    candidates = [
        os.environ.get("BIRDY_PHOTO_OUTPUT_DIR", ""),
        str(home / "Pictures" / "Photo_Output"),
        str(home / "Pictures" / "watermarked"),
        r"D:\Photo_Output",
        r"D:\photo_output",
    ]
    for value in candidates:
        found = _existing_dir(value)
        if found:
            yield found
    pictures_home = _existing_dir(str(home / "Pictures"))
    if pictures_home:
        yield pictures_home
    yield from common_photo_dirs()


def first_existing(*candidates: Any) -> str:
    """返回第一个存在的目录；文件路径自动取父目录。"""
    for candidate in candidates:
        if isinstance(candidate, (list, tuple, set)):
            found = first_existing(*candidate)
        else:
            found = _existing_dir(candidate)
        if found:
            return found
    return ""


def resolve_start_dir(
    last_path: Any = None,
    *business_paths: Any,
    kind: str = "photo",
    fallback: Any = None,
) -> str:
    """解析对话框起始目录，始终返回一个当前存在的目录。

    ``last_path`` 可以是目录、完整文件路径或配置中的原始路径。
    ``kind`` 为 photo / video / output / gpx / generic。
    """
    found = first_existing(last_path, *business_paths)
    if found:
        return found

    if fallback:
        found = first_existing(fallback)
        if found:
            return found

    if kind == "video":
        search = common_video_dirs()
    elif kind == "output":
        search = common_output_dirs()
    elif kind in ("photo", "gpx"):
        search = common_photo_dirs()
    else:
        search = ()

    found = first_existing(*search)
    if found:
        return found

    home = first_existing(str(Path.home()))
    if home:
        return home
    return os.getcwd()


def config_last_dir(config: Optional[Dict[str, Any]], key: str) -> str:
    if not isinstance(config, dict):
        return ""
    return str(config.get(f"dialog_last_dir_{key}") or "").strip()


def remember_selected_dir(
    config: Optional[Dict[str, Any]], key: str, selected_path: Any
) -> str:
    """把用户成功选择的目录/文件父目录写回配置，并返回该目录。"""
    directory = _existing_dir(selected_path)
    if directory and isinstance(config, dict):
        config[f"dialog_last_dir_{key}"] = directory
    return directory


def initial_file_name(start_dir: str, default_name: str = "") -> str:
    """保存对话框：有默认文件名时拼接目录，否则只给目录。"""
    name = str(default_name or "").strip()
    if not start_dir:
        return name
    if name:
        return os.path.join(start_dir, name)
    return start_dir
