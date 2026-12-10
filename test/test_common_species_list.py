# -*- coding: utf-8 -*-
"""常见种清单解析与地图计数口径测试。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common_species_list import (
    DEFAULT_COMMON_SPECIES,
    ensure_common_species_file,
    is_common_species,
    load_common_species,
)
from gpx_track.photo_collect import BirdPhoto
from gpx_track.track_map import _distinct_species_count, _route_placement_hint


def test_default_list_contains_requested_species(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "BIRDY_COMMON_SPECIES_FILE", str(tmp_path / "common_species.txt")
    )
    path = ensure_common_species_file()
    names = load_common_species(path)
    assert set(DEFAULT_COMMON_SPECIES).issubset(names)
    assert {"喜鹊", "麻雀", "白鹭", "池鹭", "丝光椋鸟"}.issubset(names)


def test_comments_blank_and_csv_columns(tmp_path):
    p = tmp_path / "common.txt"
    p.write_text("# 注释\n\n喜鹊\n白鹭,123\n夜鹭\t4\n", encoding="utf-8-sig")
    names = load_common_species(p)
    assert names == {"喜鹊", "白鹭", "夜鹭"}


def test_name_normalization(tmp_path):
    p = tmp_path / "common.txt"
    p.write_text("珠颈斑鸠\n", encoding="utf-8")
    names = load_common_species(p)
    assert is_common_species("珠颈斑鸠（指名亚种）", names)


def test_hidden_species_still_counted():
    photos = [
        BirdPhoto("a.jpg", "麻雀", None, 24.5, 118.0),
        BirdPhoto("b.jpg", "白鹭", None, 24.5, 118.0),
        BirdPhoto("c.jpg", "红隼", None, 24.5, 118.0),
    ]
    hidden = {"麻雀", "白鹭"}
    visible = [p for p in photos if p.species_cn not in hidden]
    assert _distinct_species_count(photos) == 3
    assert _distinct_species_count(visible) == 1


def test_generate_map_hides_common_but_keeps_species_count(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from PIL import Image
    import piexif
    from gpx_track.track_map import generate_track_maps

    photo_root = tmp_path / "photos"
    for species in ("麻雀", "红隼"):
        d = photo_root / species
        d.mkdir(parents=True)
        p = d / f"{species}.jpg"
        Image.new("RGB", (80, 80), (70, 110, 90)).save(p)
        exif = {"0th": {}, "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2026:10:01 16:10:00"}, "GPS": {}, "1st": {}, "thumbnail": None}
        piexif.insert(piexif.dump(exif), str(p))
    gpx = tmp_path / "track.gpx"
    gpx.write_text(
        """<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>
<trkpt lat="24.5000" lon="118.0000"><time>2026-10-01T08:00:00Z</time></trkpt>
<trkpt lat="24.5200" lon="118.0200"><time>2026-10-01T09:00:00Z</time></trkpt>
</trkseg></trk></gpx>""",
        encoding="utf-8",
    )
    common = tmp_path / "common.txt"
    common.write_text("麻雀\n", encoding="utf-8")
    written = generate_track_maps(
        reports_dir=str(tmp_path / "reports"), gpx_paths=[str(gpx)],
        photo_folder=str(photo_root), use_gpx_track=True, use_exif_gps=False,
        include_elevation=False, basemap_style="none", preview_only=True,
        common_species_file=str(common),
    )
    assert written["map_common_species_hidden_photos"] == "1"
    assert "隐藏常见种 1" in written["map_photo_stats"]
    assert "绘制 1" in written["map_photo_stats"]
    assert Path(written["track_png"]).is_file()

    # 关闭“不显示常见种”后，清单内鸟种照常绘制，也不能再出现隐藏提示
    written2 = generate_track_maps(
        reports_dir=str(tmp_path / "reports_on"), gpx_paths=[str(gpx)],
        photo_folder=str(photo_root), use_gpx_track=True, use_exif_gps=False,
        include_elevation=False, basemap_style="none", preview_only=True,
        common_species_file=str(common), hide_common_species=False,
    )
    assert written2["map_common_species_hidden_photos"] == "0"
    assert "隐藏常见种" not in written2["map_photo_stats"]
    assert "绘制 2" in written2["map_photo_stats"]


def test_hidden_note_uses_actual_species_names():
    from gpx_track.track_map import _common_species_hidden_note

    assert (
        _common_species_hidden_note(["麻雀", "喜鹊", "灰喜鹊"])
        == "注：隐藏了极常见的鸟种（如麻雀、喜鹊、灰喜鹊）"
    )
    assert _common_species_hidden_note([]) == ""
    many = _common_species_hidden_note(
        ["麻雀", "喜鹊", "灰喜鹊", "珠颈斑鸠", "乌鸫", "八哥", "白头鹎"]
    )
    assert many.endswith("八哥等）")


def test_route_progress_and_loop_outward_direction():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    fig.canvas.draw()
    line = [(1.0, 5.0), (3.0, 5.0), (5.0, 5.0), (7.0, 5.0)]
    h1 = _route_placement_hint(ax, (2.0, 5.0), line)
    h2 = _route_placement_hint(ax, (6.0, 5.0), line)
    assert h2.progress > h1.progress
    plt.close(fig)


def test_loop_is_detected_and_radial():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    fig.canvas.draw()
    loop = []
    import math
    for i in range(33):
        a = 2 * math.pi * i / 32
        loop.append((5 + 3 * math.cos(a), 5 + 3 * math.sin(a)))
    hint = _route_placement_hint(ax, (8.2, 5.0), loop)
    assert hint.is_loop
    assert hint.outward_x > 0.8
    plt.close(fig)
