# -*- coding: utf-8 -*-
"""地图常见种（菜鸟）清单。

清单只控制是否在地图/海拔剖面显示鸟图，不参与物种数统计。
每行一个物种中文名；# 开头为注释，空行忽略。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Set

DEFAULT_COMMON_SPECIES = (
    "喜鹊",
    "麻雀",
    "灰喜鹊",
    "珠颈斑鸠",
    "乌鸫",
    "八哥",
    "丝光椋鸟",
    "黑领椋鸟",
    "白头鹎",
    "白鹭",
    "大白鹭",
    "苍鹭",
    "夜鹭",
    "池鹭",
)

_FILE_HEADER = """# 观鸟地图常见种清单
# 每行一个物种中文名；# 开头为注释，空行忽略。
# 清单内物种不在地图和海拔剖面显示鸟图，但仍计入种数。
# 修改保存后，重新生成轨迹图即可生效。

"""


def default_common_species_path() -> Path:
    """返回可编辑清单路径：显式配置 → 源码 data 目录 → 用户配置目录。"""
    override = os.environ.get("BIRDY_COMMON_SPECIES_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    data_dir = Path(__file__).resolve().parents[1] / "data"
    tool_data_dir = Path(__file__).resolve().parent / "data"
    candidates = [
        data_dir / "map_common_species.txt",
        data_dir / "species" / "map_common_species.txt",
        tool_data_dir / "map_common_species.txt",
        Path(__file__).resolve().parent / "map_common_species.txt",
    ]
    for candidate in candidates:
        if candidate.parent.is_dir():
            return candidate
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Birdy" / "map_common_species.txt"
    return Path.home() / ".birdy" / "map_common_species.txt"


def ensure_common_species_file(path: str | os.PathLike | None = None) -> Path:
    p = Path(path).expanduser() if path else default_common_species_path()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _FILE_HEADER + "\n".join(DEFAULT_COMMON_SPECIES) + "\n",
            encoding="utf-8-sig",
        )
    return p


def normalize_species_name(name: str) -> str:
    import re
    s = str(name or "").strip()
    s = re.sub(r"[（(].*?[）)]", "", s)
    return s.replace(" ", "").replace("　", "").replace("·", "")


def load_common_species(path: str | os.PathLike | None = None) -> Set[str]:
    p = Path(path).expanduser() if path else default_common_species_path()
    if not p.is_file():
        return {normalize_species_name(x) for x in DEFAULT_COMMON_SPECIES}
    names: Set[str] = set()
    try:
        text = p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        try:
            text = p.read_text(encoding="gb18030")
        except OSError:
            return set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # 兼容从表格复制的“物种名,记录数”，只取第一列。
        line = line.split("\t", 1)[0].split(",", 1)[0].split("，", 1)[0].strip()
        name = normalize_species_name(line)
        if name:
            names.add(name)
    return names


def is_common_species(name: str, common: Iterable[str]) -> bool:
    target = normalize_species_name(name)
    return bool(target) and target in {normalize_species_name(x) for x in common}


def open_common_species_in_editor(path: str | os.PathLike | None = None) -> Path:
    """用系统默认文本编辑器打开；Windows 下显式使用记事本，避免关联编辑器阻塞。"""
    p = ensure_common_species_file(path)
    if sys.platform.startswith("win"):
        subprocess.Popen(["notepad.exe", str(p)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-e", str(p)])
    else:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "xdg-open"
        subprocess.Popen([editor, str(p)])
    return p
