# -*- coding: utf-8 -*-
"""工具目录路径。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_TOOL_DIR = Path(__file__).resolve().parents[1]
_BIRDY_SRC = _TOOL_DIR.parent.parent / "src"


def tool_dir() -> Path:
    return _TOOL_DIR


def default_output_dir() -> Path:
    return _TOOL_DIR / "output"


def config_path() -> Path:
    return _TOOL_DIR / "config.json"


def setup_import_paths() -> None:
    tool = str(_TOOL_DIR)
    src = str(_BIRDY_SRC)
    if tool not in sys.path:
        sys.path.insert(0, tool)
    if _BIRDY_SRC.is_dir() and src not in sys.path:
        sys.path.insert(0, src)
    os.environ["MTF_METER_DIR"] = tool


def find_window_icon() -> Path | None:
    assets = _TOOL_DIR / "assets"
    repo_res = _TOOL_DIR.parent.parent / "resources"
    for base in (assets, _TOOL_DIR, repo_res):
        for name in ("birdy_logo_128.png", "birdy_logo_640.png", "logo.png"):
            p = base / name
            if p.is_file():
                return p
    return None
