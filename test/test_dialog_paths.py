# -*- coding: utf-8 -*-
"""文件对话框起始目录与最近位置记忆测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dialog_paths import (
    config_last_dir,
    initial_file_name,
    remember_selected_dir,
    resolve_start_dir,
)


def test_last_file_uses_parent(tmp_path):
    photo = tmp_path / "photos"
    photo.mkdir()
    image = photo / "DSC0001.jpg"
    image.write_bytes(b"x")
    assert resolve_start_dir(str(image), kind="photo") == str(photo.resolve())


def test_missing_last_path_falls_back_to_business_dir(tmp_path):
    missing = tmp_path / "old_machine" / "photos"
    current = tmp_path / "current"
    current.mkdir()
    assert resolve_start_dir(str(missing), str(current), kind="photo") == str(current.resolve())


def test_missing_all_business_paths_uses_existing_common_photo_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BIRDY_PHOTO_IMPORT_DIR", str(tmp_path / "import"))
    (tmp_path / "import").mkdir()
    result = resolve_start_dir(str(tmp_path / "gone"), kind="photo")
    assert result == str((tmp_path / "import").resolve())


def test_output_kind_prefers_output_root(tmp_path):
    output_root = tmp_path / "Photo_Output"
    output_root.mkdir()
    result = resolve_start_dir("", output_root, kind="output")
    assert result == str(output_root.resolve())


def test_remember_selection_and_config_read(tmp_path):
    config = {}
    selected = tmp_path / "a" / "b.jpg"
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b"x")
    directory = remember_selected_dir(config, "image", selected)
    assert directory == str(selected.parent.resolve())
    assert config_last_dir(config, "image") == directory


def test_invalid_selection_does_not_overwrite(tmp_path):
    config = {"dialog_last_dir_image": str(tmp_path)}
    missing = tmp_path / "missing_dir" / "missing.jpg"
    assert remember_selected_dir(config, "image", missing) == ""
    assert config_last_dir(config, "image") == str(tmp_path)


def test_new_save_file_remembers_existing_parent(tmp_path):
    config = {}
    new_file = tmp_path / "not_created_yet.gpx"
    directory = remember_selected_dir(config, "gpx_save", new_file)
    assert directory == str(tmp_path.resolve())
    assert config_last_dir(config, "gpx_save") == str(tmp_path.resolve())


def test_initial_file_name_joins_directory(tmp_path):
    assert initial_file_name(str(tmp_path), "merged.gpx") == os.path.join(str(tmp_path), "merged.gpx")
    assert initial_file_name("", "merged.gpx") == "merged.gpx"


def test_fallback_never_uses_nonexistent_code_dir(tmp_path):
    result = resolve_start_dir("", "", kind="photo")
    assert Path(result).is_dir()
