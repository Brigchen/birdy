#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
瞰鸟 (Birdy) - 图形用户界面
支持：参数配置、进度显示、文件夹选择、处理监控

作者: brigchen@gmail.com
版权说明: 基于开源协议，仅限爱好者、公益、科研等非盈利用途，请勿用于商业用途
"""

import sys
import os
import json
import time
import shutil
import threading
import traceback
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any, Tuple

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QLineEdit, QPushButton, QTextEdit, QProgressBar, QFileDialog,
        QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QTabWidget,
        QGroupBox, QFormLayout, QMessageBox, QTableWidget, QTableWidgetItem,
        QDialog, QDialogButtonBox, QRadioButton, QButtonGroup, QScrollArea, QFrame,
        QCompleter,
        QSizePolicy, QSlider, QShortcut, QProgressDialog, QListWidget,
    )
    from PyQt5.QtCore import (
        Qt, QThread, pyqtSignal, pyqtSlot, QTimer, QUrl, QObject,
        QMutex, QMutexLocker, QWaitCondition,
    )
    from PyQt5.QtGui import QColor, QTextCursor, QIcon, QPalette, QDesktopServices, QKeySequence
except ImportError:
    print("错误: 未安装PyQt5。请运行: pip install PyQt5")
    sys.exit(1)

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from burst_grouping import process_folder, get_kept_images, screened_paths_for_kept_images
from geo_encoder import batch_write_gps_exif, geocode_location
from location_history import (
    load_location_history,
    lookup_location,
    remember_location,
)
from detect_bird_and_eye import (
    BirdAndEyeDetector,
    LOCAL_SPECIES_MODEL_EFFICIENTNET,
    LOCAL_SPECIES_MODEL_MNV4S,
    LOCAL_SPECIES_MODEL_RESNET34,
    SPECIES_GEO_MODE_AUTO,
    SPECIES_GEO_MODE_CHINA,
    SPECIES_GEO_MODE_NONE,
    SPECIES_GEO_MODE_PROVINCE,
    archive_identified_crop_file,
    group_crop_records_by_source,
    normalize_bird_detect_mode,
    normalize_local_species_model,
    normalize_species_geo_mode,
    save_instance_crops_to_staging,
    save_union_crop_for_birds,
)
from api_config_defaults import ensure_doubao_api_config_file, ensure_amap_api_config_file
from record_submit import export_from_classification
from record_submit.record_portals import (
    CHINA_BIRD_RECORD_HOME_URL,
    EBIRD_IMPORT_URL,
)
from gpx_track import (
    batch_write_gps_from_gpx,
    generate_track_maps,
    show_track_map_preview,
    merge_gpx_files,
    resolve_gpx_path_list,
)
from gpx_track.track_map import format_key_place_alerts, iter_skipped_photo_log_lines
from gpx_track.timezone_util import (
    DEFAULT_EXIF_TZ,
    DEFAULT_GPX_TZ,
    normalize_tz_name,
    read_combo_timezone,
    set_combo_timezone,
    timezone_combo_entries,
)
from watermark_generator import (
    WatermarkOptions,
    build_full_species_collage,
    choose_default_watermark_source,
    collect_images_recursive,
    generate_watermarks,
    normalize_collage_mode,
    render_watermark_for_image,
)
from image_clean import ImageCleanOptions, clean_bird_images, clean_image_list
from image_io import all_supported_extensions, file_filter_all_images, imread_bgr
from dual_format import extensions_for_dual_mode
from flow_eta import (
    FlowEtaEstimator,
    build_eta_phase_estimates,
)
from burst_webp_dialog import open_burst_webp_dialog
from video_stabilize_dialog import open_video_stabilize_dialog
from dialog_paths import (
    config_last_dir,
    initial_file_name,
    remember_selected_dir,
    resolve_start_dir,
)
from common_species_list import (
    default_common_species_path,
    open_common_species_in_editor,
)


def _open_local_file(path: str) -> None:
    """在资源管理器/系统默认编辑器中打开本地文件（跨平台）。"""
    path = os.path.abspath(path)
    if sys.platform == "win32":
        os.startfile(path)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def soft_break_long_text(text: str, every: int = 8) -> str:
    """在路径分隔符与长串后插入零宽空格，让 QLabel 能换行，避免撑破左栏。"""
    if not text:
        return ""
    out: List[str] = []
    run = 0
    for ch in str(text):
        out.append(ch)
        if ch in "/\\-_.:":
            out.append("\u200b")
            run = 0
        elif ch == "\n":
            run = 0
        else:
            run += 1
            if run >= max(4, int(every)):
                out.append("\u200b")
                run = 0
    return "".join(out)


def _make_vertical_scroll(parent: Optional[QWidget] = None) -> QScrollArea:
    """与旧版相同：只纵向滚动，内容按自身宽度参与左右分栏，不被视口锁窄。"""
    scroll = QScrollArea(parent)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setStyleSheet(
        "QScrollArea { border: none; background: transparent; }"
        "QScrollArea > QWidget > QWidget { background: transparent; }"
    )
    return scroll


class _WatermarkRenderWorker(QObject):
    """水印渲染后台 worker：在独立 QThread 中执行 render_watermark_for_image。

    避免在预览时阻塞 Qt 主事件循环（启用 AI 降噪/锐化时单张可达数秒）。
    通过 pyqtSignal 把 PIL.Image（或 None）回传主线程。
    """

    finished = pyqtSignal(object)  # PIL.Image | None
    failed = pyqtSignal(str)

    def __init__(self, image_path: str, source_folder: str, opts: "WatermarkOptions"):
        super().__init__()
        self._image_path = image_path
        self._source_folder = source_folder
        self._opts = opts

    @pyqtSlot()
    def run(self) -> None:
        try:
            out = render_watermark_for_image(
                image_path=self._image_path,
                source_folder=self._source_folder,
                options=self._opts,
                prefer_folder_name_as_species=True,
            )
            self.finished.emit(out)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(str(e))



def _count_images_for_eta(folder: str, dual_format_mode: str = "off") -> int:
    """与连拍/物种步骤同级的图片数量预估（递归）。"""
    if not folder or not os.path.isdir(folder):
        return 0
    return len(_collect_image_paths_under(folder, dual_format_mode))


def _apply_gui_flow_policy(config: Dict) -> None:
    """GUI：不生成连拍/物种 HTML 报告；物种步骤始终裁剪归档。"""
    config["generate_burst_report"] = False
    config["generate_species_report"] = False
    if config.get("enable_species_detection", True):
        config["enable_crop"] = True


def _record_export_dirs_from_config(config: Dict) -> Tuple[str, str]:
    """从配置解析分类归档目录与观鸟记录导出目录。"""
    classification = (
        config.get("record_export_classification_folder", "") or ""
    ).strip()
    if not classification:
        classification = (config.get("crop_output_folder", "") or "").strip()
    out = (config.get("record_export_output_folder", "") or "").strip()
    if not out:
        root = (config.get("output_root_folder", "") or "").strip()
        reports = (config.get("reports_output_folder", "") or "").strip()
        if root:
            out = os.path.join(root, "reports", "record_export")
        elif reports:
            out = os.path.join(reports, "record_export")
        else:
            out = os.path.join(
                os.path.dirname(classification or "."), "record_export"
            )
    return classification, out


def _config_gpx_paths(config: Dict) -> List[str]:
    return resolve_gpx_path_list(
        config.get("gpx_file_path"),
        config.get("gpx_file_paths"),
    )


def _record_export_kwargs(config: Dict) -> Dict:
    """观鸟记录导出：批次去重、GPX 空间聚类与 GPX 里程参数。"""
    gpx_paths = _config_gpx_paths(config)
    prefer = config.get("record_export_prefer_spatial_gps")
    if prefer is None:
        prefer = config.get("gps_write_mode") == "gpx" and bool(gpx_paths)
    else:
        prefer = bool(prefer)
    out: Dict = {
        "count_individuals": bool(
            config.get("record_export_count_individuals", True)
        ),
        "prefer_spatial_gps": prefer,
        "spatial_threshold_km": float(
            config.get("record_export_spatial_km", 0.1) or 0.1
        ),
        "time_threshold_minutes": float(
            config.get("record_export_location_time_minutes", 30) or 30
        ),
        "individual_time_threshold_minutes": float(
            config.get("record_export_time_minutes", 60) or 60
        ),
        "merge_single_checklist": True,
    }
    out["location_name"] = (config.get("location_name") or "").strip()
    out["province_cn"] = (config.get("province") or "").strip()
    out["city_cn"] = (config.get("city") or "").strip()
    if gpx_paths:
        out["gpx_file_path"] = gpx_paths[0]
        out["gpx_file_paths"] = gpx_paths
        out["gpx_exif_tz"] = normalize_tz_name(
            config.get("gpx_match_exif_tz")
            or config.get("track_map_exif_tz")
            or DEFAULT_EXIF_TZ
        )
        out["gpx_track_tz"] = normalize_tz_name(
            config.get("gpx_match_gpx_tz")
            or config.get("track_map_gpx_tz")
            or DEFAULT_GPX_TZ
        )
    return out


def _collect_image_paths_under(root: str, dual_format_mode: str = "off") -> List[str]:
    """递归收集 root 下图片路径（双格式模式下可仅 JPG）。"""
    import os

    if not root or not os.path.isdir(root):
        return []
    exts = extensions_for_dual_mode(dual_format_mode)
    out: List[str] = []
    for walk_root, _dirs, files in os.walk(root):
        for file in files:
            suf = Path(file).suffix.lower()
            if suf in exts:
                p = os.path.join(walk_root, file)
                if p not in out:
                    out.append(p)
    return out


def resolve_species_batch_source(
    species_input_folder: str, image_folder: str
) -> str:
    """单独裁切识别：优先指定目录，否则相片文件夹。"""
    src = (species_input_folder or "").strip()
    if src:
        return src
    return (image_folder or "").strip()


def _session_slug_from_image_folder(image_folder: str) -> str:
    """
    由「原始相片目录」最后一段文件夹名生成会话标签，用于
    screened_<slug> / classification_<slug> 子目录名。
    """
    p = (image_folder or "").strip()
    if not p:
        return "session"
    base = os.path.basename(os.path.normpath(p))
    if not base or base in (".", ".."):
        return "session"
    bad = '<>:"/\\|?*'
    parts = []
    for ch in base:
        if ch in bad or ord(ch) < 32:
            parts.append("_")
        elif ch.isspace():
            parts.append("_")
        else:
            parts.append(ch)
    s = "".join(parts).strip("._") or "session"
    return s


def _reports_dir_from_config(config: Dict) -> str:
    """HTML 报告目录：若配置了 reports_output_folder 则用之，否则 output_folder/reports。"""
    r = (config.get("reports_output_folder") or "").strip()
    if r:
        return r
    return os.path.join((config.get("output_folder") or "./outputs").strip(), "reports")


def _config_paths_snapshot(
    *,
    output_root_folder: str = "",
    image_folder: str = "",
    output_folder: str = "",
    crop_output_folder: str = "",
) -> Dict[str, str]:
    """
    由当前 UI/配置推导会话路径（与 _sync_config_from_ui 一致）。
    启用「输出根目录」时，分类/Screened 路径不在 legacy 输入框中显示，须由此函数解析。
    """
    root = (output_root_folder or "").strip()
    img = (image_folder or "").strip()
    if root:
        slug = _session_slug_from_image_folder(img)
        screened_root = os.path.join(root, f"screened_{slug}")
        classification = os.path.join(root, f"classification_{slug}")
        reports = os.path.join(root, "reports")
        return {
            "output_folder": screened_root,
            "crop_output_folder": classification,
            "reports_output_folder": reports,
            "screened_images": os.path.join(screened_root, "Screened_images"),
        }
    out = (output_folder or "").strip()
    crop = (crop_output_folder or "").strip()
    reports = os.path.join(out, "reports") if out else ""
    return {
        "output_folder": out,
        "crop_output_folder": crop,
        "reports_output_folder": reports,
        "screened_images": os.path.join(out, "Screened_images") if out else "",
    }


def _track_map_location_from_config(config: Dict) -> str:
    """轨迹图标题地点：与水印「人工地点」一致，优先 wm_location_text。"""
    manual = (config.get("wm_location_text") or "").strip()
    if manual:
        return manual
    return (config.get("location_name") or "").strip()


def _flow_enabled_flags(config: Dict) -> Dict[str, bool]:
    """当前主流程各阶段是否勾选「加入主流程」。"""
    return {
        "burst": bool(config.get("enable_burst_detection", True)),
        "gps": bool(config.get("enable_gps_write")),
        "species": bool(config.get("enable_species_detection", True)),
        "watermark": bool(config.get("enable_watermark_generation", False)),
        "record_export": bool(config.get("enable_record_export_auto", False)),
        "track_map": bool(config.get("enable_track_map_auto", False)),
    }


def _emit_burst_skipped_status(emit, config: Dict) -> None:
    """连拍未加入主流程时，按实际后续步骤说明数据来源目录。"""
    flags = _flow_enabled_flags(config)
    if flags["burst"]:
        return
    uses: List[str] = []
    if flags["species"]:
        screened = os.path.join(
            (config.get("output_folder") or "").strip(), "Screened_images"
        )
        uses.append(f"物种识别 → Screened_images（{screened}）")
    class_dir = (config.get("crop_output_folder") or "").strip()
    if flags["track_map"] and flags["record_export"] and class_dir:
        uses.append(f"轨迹图 / 观鸟记录导出 → 分类归档（{class_dir}）")
    elif flags["track_map"] and class_dir:
        uses.append(f"轨迹图 → 分类归档（{class_dir}）")
    elif flags["record_export"] and class_dir:
        uses.append(f"观鸟记录导出 → 分类归档（{class_dir}）")
    if flags["watermark"]:
        uses.append("水印生成（见水印卡片输入/输出目录）")
    if uses:
        emit(
            "已跳过连拍检测；"
            + "；".join(uses)
        )
    else:
        emit("已跳过连拍检测")


def _build_processing_stats(
    results: Dict, config: Dict
) -> List[Tuple[str, str]]:
    """仅汇总本次实际执行步骤的统计项。"""
    stats: List[Tuple[str, str]] = []
    if "total_images" in results:
        stats.extend(
            [
                ("连拍·总图片", results.get("total_images", 0)),
                ("连拍·保留", results.get("kept_images", 0)),
                ("连拍·丢弃", results.get("discarded_images", 0)),
            ]
        )
    if "gps_written" in results:
        stats.append(("GPS 已写入", results.get("gps_written", 0)))
    if "crop_result" in results:
        cr = results["crop_result"]
        stats.append(("裁剪归档文件", cr.get("total_crops", 0)))
        stats.append(
            ("物种识别耗时", f"{cr.get('processing_time', 0):.2f} 秒")
        )
    if "record_export" in results:
        written = results["record_export"]
        stats.append(("观鸟记录导出", f"{len(written)} 个文件"))
        for k, p in written.items():
            stats.append((f"  · {k}", os.path.basename(str(p))))
    if "track_map" in results:
        written = results["track_map"]
        stats.append(("轨迹图输出", f"{len(written)} 个文件"))
        for k, p in written.items():
            stats.append((f"  · {k}", os.path.basename(str(p))))
    if "watermark_result" in results:
        wm = results["watermark_result"]
        stats.append(("水印·总数", wm.get("total", 0)))
        stats.append(("水印·成功", wm.get("ok", 0)))
        stats.append(("水印·失败", wm.get("fail", 0)))
    if not stats:
        stats.append(("本次执行", "无统计项（请检查是否勾选了主流程步骤）"))
    return stats


def _build_output_path_logs(results: Dict, config: Dict) -> List[str]:
    """完成时仅列出本次步骤相关的输出路径。"""
    lines: List[str] = []
    if "total_images" in results:
        lines.append(f"📁 连拍输出: {config.get('output_folder', '')}")
    if "crop_result" in results:
        lines.append(f"📁 分类归档: {config.get('crop_output_folder', '')}")
    if "track_map" in results:
        class_dir = (config.get("crop_output_folder") or "").strip()
        if class_dir:
            lines.append(f"🗺 轨迹图鸟图源: {class_dir}")
        lines.append(f"🗺 轨迹图保存: {_reports_dir_from_config(config)}")
    if "record_export" in results:
        _, out_dir = _record_export_dirs_from_config(config)
        lines.append(f"📤 观鸟记录导出: {out_dir}")
    if "watermark_result" in results:
        out_wm = (config.get("watermark_output_folder") or "").strip()
        if out_wm:
            lines.append(f"🖼 水印输出: {out_wm}")
    return lines


def _main_flow_write_gps(config: Dict, screened_dir: str) -> Tuple[int, str]:
    """
    主流程 GPS 写入（二选一）。
    返回 (写入张数, 模式说明)。
    """
    mode = config.get("gps_write_mode", "fixed")
    if mode == "gpx":
        gpx_paths = _config_gpx_paths(config)
        if not gpx_paths:
            raise FileNotFoundError(
                "主流程已选「GPX 按拍摄时间」，但未配置有效 GPX 文件。"
            )
        stats = batch_write_gps_from_gpx(
            screened_dir,
            gpx_paths=gpx_paths,
            exif_tz=normalize_tz_name(config.get("gpx_match_exif_tz", DEFAULT_EXIF_TZ)),
            gpx_tz=normalize_tz_name(config.get("gpx_match_gpx_tz", DEFAULT_GPX_TZ)),
            prefer_exif_gps=False,
        )
        n = int(stats.get("written", 0))
        detail = (
            f"GPX 时间匹配：JPEG {stats.get('total', 0)} 张，"
            f"匹配 {stats.get('matched', 0)} 张，写入 {n} 张"
        )
        return n, detail
    gps_count = batch_write_gps_exif(
        image_folder=screened_dir,
        latitude=config["gps_latitude"],
        longitude=config["gps_longitude"],
        altitude=config.get("gps_altitude", 0),
    )
    return int(gps_count), "指定地点统一经纬度"


def _run_species_crop_clean_identify(
    worker: "WorkerThread",
    detector: BirdAndEyeDetector,
    image_files: List[str],
    output_root: str,
    config: Dict,
    start_time: float,
    emit_phase_progress,
    results: Dict,
    manual_province: Optional[str],
    manual_city: Optional[str],
) -> None:
    """逐张大图：检鸟切割 → 只去模糊 → 认种归档（不做跨图去重）。"""
    staging_dir = os.path.join(output_root, "_crop_staging")
    if os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)

    n_src = len(image_files)
    total_units = max(1, n_src * 3)
    worker.eta_checkpoint.emit({"kind": "species_begin", "n": n_src})

    # 此模式只做「鸟体模糊」过滤：切割图按鸟框切出、鸟必然在图，不做鸟检；
    # 逐图流水线处理，不做跨大图去重（去重需要等全部切割图齐了才能算，
    # 会堵住流水线）。
    clean_opts = ImageCleanOptions(
        remove_no_bird=False,
        remove_blurry=bool(config.get("image_clean_remove_blurry", True)),
        dedupe=False,
        min_clarity=float(config.get("image_clean_min_clarity", 35)),
        dup_similarity=float(config.get("image_clean_dup_similarity", 92)),
        use_full_frame_for_clarity=True,
    )

    archive_counter = {"n": 0}
    total_crops = 0
    clean_totals = {
        "total": 0,
        "kept": 0,
        "removed_no_bird": 0,
        "removed_blurry": 0,
        "removed_duplicate": 0,
        "failed": 0,
        "removed": 0,
    }

    for idx, image_file in enumerate(image_files):
        if not worker.is_running:
            break
        base = os.path.basename(image_file)
        worker.status_updated.emit(
            f"切割鸟体: {base} ({idx + 1}/{n_src})"
        )

        records: List[Dict[str, Any]] = []
        try:
            _vis, detection_results = detector.detect(
                image_file,
                manual_province=manual_province,
                manual_city=manual_city,
                skip_species=True,
            )
            birds = detection_results.get("birds") or []
            orig_img = detection_results.get("original_image")
            if orig_img is None:
                orig_img = detector.load_image(image_file)
            records = save_instance_crops_to_staging(
                orig_img,
                birds,
                staging_dir,
                image_file,
                province=detection_results.get("province"),
                city=detection_results.get("city"),
            )
        except Exception as e:
            worker.status_updated.emit(f"⚠ 切割失败 {base}: {e}")
        emit_phase_progress("species", idx * 3 + 1, total_units)

        crop_paths = [
            r["path"] for r in records if os.path.isfile(r.get("path") or "")
        ]
        if crop_paths:
            clean_res = clean_image_list(
                crop_paths,
                clean_opts,
                should_cancel=lambda: not worker.is_running,
                skip_bird_detection=True,
            )
            cd = clean_res.as_dict()
            for key in clean_totals:
                clean_totals[key] += int(cd.get(key, 0))
            worker.status_updated.emit(
                f"清洗切割图: {base} ({idx + 1}/{n_src}) "
                f"保留 {cd.get('kept', 0)}/{cd.get('total', 0)}"
            )
        emit_phase_progress("species", idx * 3 + 2, total_units)

        survivors = [r for r in records if os.path.isfile(r.get("path") or "")]
        if crop_paths and not survivors:
            worker.status_updated.emit(f"⚠ {base} 的切割图全部判为模糊，已跳过识别。")
        n_id = len(survivors)
        kept_for_union: List[Dict[str, Any]] = []

        for j, rec in enumerate(survivors):
            if not worker.is_running:
                break
            crop_path = rec["path"]
            worker.status_updated.emit(
                f"识别切割图: {os.path.basename(crop_path)} ({j + 1}/{n_id})"
            )
            try:
                crop_bgr = imread_bgr(crop_path)
                if crop_bgr is None:
                    raise ValueError("无法读取切割图")
                identified = detector.classify_bird_crop(
                    crop_bgr,
                    rec.get("province") or manual_province,
                    rec.get("city") or manual_city,
                    log_index=j + 1,
                )
                rec.update(identified)
                saved = archive_identified_crop_file(
                    crop_path,
                    rec,
                    output_root,
                    rec.get("source_path") or "",
                    province=rec.get("province"),
                    city=rec.get("city"),
                    counter=archive_counter,
                    inst_i=int(rec.get("inst") or 1),
                )
                if saved:
                    total_crops += 1
                    kept_for_union.append(rec)
            except Exception as e:
                worker.status_updated.emit(
                    f"⚠ 识别失败 {os.path.basename(crop_path)}: {e}"
                )
        emit_phase_progress("species", idx * 3 + 3, total_units)

        # 同一张大图里识别出多只鸟时，额外输出一张合并切割图（与原逻辑一致）
        for source, recs in group_crop_records_by_source(kept_for_union).items():
            if len(recs) < 2:
                continue
            orig = None
            if source and os.path.isfile(source):
                try:
                    orig = detector.load_image(source)
                except Exception:
                    orig = None
            if orig is None:
                continue
            birds = [
                {
                    "bbox": r.get("bbox") or [0, 0, 1, 1],
                    "species": r.get("species") or [],
                    "classification": r.get("classification") or {},
                }
                for r in recs
            ]
            union = save_union_crop_for_birds(
                orig,
                birds,
                output_root,
                source,
                min_species_accept_confidence=detector.min_species_accept_confidence,
                counter=archive_counter,
            )
            if union:
                total_crops += 1

        worker.eta_checkpoint.emit(
            {
                "kind": "species_tick",
                "done": idx + 1,
                "total": max(1, n_src),
            }
        )

    results["image_clean_result"] = clean_totals
    if clean_totals["removed_blurry"]:
        worker.status_updated.emit(
            "切割图模糊过滤完成："
            f"保留 {clean_totals['kept']}/{clean_totals['total']}，"
            f"模糊 {clean_totals['removed_blurry']}"
        )

    shutil.rmtree(staging_dir, ignore_errors=True)
    processing_time = time.time() - start_time
    worker.status_updated.emit(
        f"✓ 已输出 {total_crops} 个裁剪归档文件，耗时 {processing_time:.2f} 秒"
    )
    results["crop_result"] = {
        "total_crops": total_crops,
        "species_method": detector.get_species_method(),
        "processing_time": processing_time,
    }


def _apply_processing_output_map(
    image_files: List[str], output_map: Dict[str, str]
) -> List[str]:
    """用 DxO/Topaz 生成图替换对应 RAW，并剔除生成图自身。"""
    if not output_map:
        return list(image_files)
    out_set = {str(Path(v).resolve()) for v in output_map.values() if v}
    out: List[str] = []
    for p in image_files:
        rp = str(Path(p).resolve())
        if rp in out_set:
            continue
        out.append(output_map.get(p, output_map.get(rp, p)))
    return out


class WorkerThread(QThread):
    """后台工作线程 - 处理图片分析"""
    
    # 信号定义
    progress_updated = pyqtSignal(int)  # 进度百分比
    status_updated = pyqtSignal(str)    # 状态信息
    error_occurred = pyqtSignal(str)    # 错误信息
    finished = pyqtSignal(dict)         # 完成，返回结果统计
    eta_checkpoint = pyqtSignal(dict)   # 剩余时间模型：阶段起止、物种逐张进度
    dxo_decision_required = pyqtSignal(dict)  # DxO 失败后询问用户如何处理

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.is_running = True
        self._dxo_mutex = QMutex()
        self._dxo_wait = QWaitCondition()
        self._dxo_decision: Optional[str] = None

    def _ask_dxo_decision(
        self, reason: str, pending: int, total: int, raw_paths: List[str]
    ) -> str:
        """阻塞等待主线程弹窗返回：retry / topaz / jpeg / cancel。"""
        self._dxo_decision = None
        self.dxo_decision_required.emit(
            {
                "reason": reason,
                "pending": int(pending),
                "total": int(total),
                "raw_paths": list(raw_paths),
            }
        )
        with QMutexLocker(self._dxo_mutex):
            while self._dxo_decision is None and self.is_running:
                self._dxo_wait.wait(self._dxo_mutex, 200)
        if not self.is_running:
            return "cancel"
        return self._dxo_decision or "cancel"

    def set_dxo_decision(self, decision: str) -> None:
        with QMutexLocker(self._dxo_mutex):
            self._dxo_decision = str(decision or "cancel")
            self._dxo_wait.wakeAll()
    
    def run(self):
        """执行主要处理流程"""
        try:
            import os
            config = self.config
            _apply_gui_flow_policy(config)
            try:
                from image_io import set_force_embedded_jpeg

                set_force_embedded_jpeg(False)
            except Exception:
                pass
            burst_on = config.get("enable_burst_detection", True)
            do_species = config.get("enable_species_detection", True)
            flow_flags = _flow_enabled_flags(config)
            total_steps = 0
            if config.get("enable_gps_write"):
                total_steps += 1
            if burst_on:
                total_steps += 1
            if do_species:
                total_steps += 1
            dxo_on = bool(config.get("enable_dxo_pureraw")) and do_species
            if dxo_on:
                total_steps += 1
            if config.get("enable_watermark_generation", False):
                total_steps += 1
            if config.get("enable_record_export_auto", False):
                total_steps += 1
            if config.get("enable_track_map_auto", False):
                total_steps += 1
            if total_steps < 1:
                total_steps = 1
            current_step = 0
            results: Dict[str, Any] = {"_flow_flags": flow_flags}
            burst_filter_applied = False
            if dxo_on:
                self.status_updated.emit(
                    "已启用 DxO PureRAW 降噪：识别前将处理 Screened_images 中的 RAW"
                )
            phase_weights: Dict[str, float] = {
                "gps": 0.08,
                "burst": 0.47,
                "species": 0.35,
                "watermark": 0.10,
                "record_export": 0.06,
                "track_map": 0.08,
            }
            enabled_phases: List[str] = []
            if burst_on:
                enabled_phases.append("burst")
            if config.get("enable_gps_write"):
                enabled_phases.append("gps")
            if dxo_on:
                enabled_phases.append("dxo")
            if do_species:
                enabled_phases.append("species")
            if config.get("enable_watermark_generation", False):
                enabled_phases.append("watermark")
            if config.get("enable_record_export_auto", False):
                enabled_phases.append("record_export")
            if config.get("enable_track_map_auto", False):
                enabled_phases.append("track_map")
            if not enabled_phases:
                for _p, _k in (
                    ("track_map", "enable_track_map_auto"),
                    ("record_export", "enable_record_export_auto"),
                    ("watermark", "enable_watermark_generation"),
                    ("species", "enable_species_detection"),
                    ("burst", "enable_burst_detection"),
                ):
                    if config.get(_k, False if _k != "enable_species_detection" else True):
                        enabled_phases.append(_p)
                        break
                if not enabled_phases:
                    enabled_phases = ["track_map"]

            weight_sum = sum(float(phase_weights.get(p, 0.0)) for p in enabled_phases)
            if weight_sum <= 0:
                weight_sum = float(len(enabled_phases))

            phase_ranges: Dict[str, Tuple[float, float]] = {}
            acc = 0.0
            for p in enabled_phases:
                w = float(phase_weights.get(p, 1.0 / len(enabled_phases)))
                slot = 100.0 * (w / weight_sum)
                phase_ranges[p] = (acc, min(100.0, acc + slot))
                acc += slot

            def _emit_phase_progress(phase: str, done: int, total: int) -> None:
                start, end = phase_ranges.get(phase, (0.0, 100.0))
                span = max(0.0, end - start)
                frac = float(done) / float(max(1, total))
                frac = min(1.0, max(0.0, frac))
                v = int(min(99.0, start + span * frac))
                self.progress_updated.emit(v)

            n_eta = int(config.get("_eta_image_estimate", 0) or 0)
            if n_eta <= 0:
                n_eta = _count_images_for_eta(
                    config.get("image_folder", ""),
                    config.get("dual_format_mode", "off"),
                )
            phase_ests, eta_meta = build_eta_phase_estimates(config, n_eta)
            self.eta_checkpoint.emit(
                {
                    "kind": "start",
                    "n_images": n_eta,
                    "n_species_expected": int(eta_meta.get("n_species_expected") or 0),
                    "burst_sec_per": eta_meta.get("burst_sec_per"),
                    "species_sec_per": eta_meta.get("species_sec_per"),
                    "burst_keep_ratio": eta_meta.get("burst_keep_ratio"),
                    "burst_keep_min": eta_meta.get("burst_keep_min"),
                    "phases": [
                        {"name": n, "est": float(e)} for n, e in phase_ests
                    ],
                }
            )

            # GPS 在连拍筛选并复制到 Screened_images 之后再写入（见 burst 分支内）

            if not self.is_running:
                self.finished.emit({"_aborted": True})
                return

            screened_dir = os.path.join(config["output_folder"], "Screened_images")

            def _on_burst_progress(d: Dict) -> None:
                kind = str(d.get("kind") or "")
                if kind == "groups":
                    n = int(d.get("groups_total") or 0)
                    self.status_updated.emit(f"连拍组共 {n}")
                elif kind == "group":
                    done_g = int(d.get("groups_done") or 0)
                    total_g = int(d.get("groups_total") or 0)
                    self.status_updated.emit(f"连拍组 {done_g}/{total_g} 已完成")
                if kind in ("start", "tick", "done"):
                    _emit_phase_progress(
                        "burst",
                        int(d.get("done", 0)),
                        int(d.get("total", 1)),
                    )
                if kind in ("tick", "done"):
                    self.eta_checkpoint.emit({
                        "kind": "phase_tick",
                        "phase": "burst",
                        "done": int(d.get("done", 0)),
                        "total": max(1, int(d.get("total", 1))),
                    })

            if burst_on:
                # 第二步：连拍识别和筛选
                current_step += 1
                self.status_updated.emit(
                    f"[步骤 {current_step}/{total_steps}] 连拍识别与筛选..."
                )
                _emit_phase_progress("burst", 0, 1)
                self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "burst"})

                try:
                    if not os.path.exists(config["image_folder"]):
                        self.error_occurred.emit(
                            f"错误: 图片文件夹不存在: {config['image_folder']}"
                        )
                        results["total_images"] = 0
                        results["kept_images"] = 0
                        results["discarded_images"] = 0
                    else:
                        burst_result = process_folder(
                            image_folder=config["image_folder"],
                            time_threshold=config["time_threshold"],
                            burst_keep_ratio=float(
                                config.get("burst_keep_ratio", 0.2)
                            ),
                            burst_keep_min=int(
                                config.get(
                                    "burst_keep_min",
                                    config.get("keep_top_n", 2),
                                )
                            ),
                            use_bird_detection=config["use_bird_detection"],
                            use_eye_detection=config.get("use_eye_detection", False),
                            output_report=os.path.join(
                                config["output_folder"], "burst_analysis.json"
                            ),
                            fast_mode=config["use_fast_mode"],
                            fast_sample_ratio=float(
                                config.get("fast_mode_sample_ratio", 0.5)
                            ),
                            bird_center_pass=(
                                normalize_bird_detect_mode(
                                    config.get("bird_detect_mode", "normal")
                                )
                                == "fine"
                            ),
                            screened_output_dir=screened_dir,
                            dual_format_mode=config.get("dual_format_mode", "off"),
                            focus_score_weight=float(
                                config.get("focus_score_weight", 9.0)
                            ),
                            area_score_weight=float(
                                config.get("area_score_weight", 1.0)
                            ),
                            progress_callback=_on_burst_progress,
                            should_cancel=lambda: not self.is_running,
                        )
                        self.status_updated.emit(
                            f"✓ 处理 {burst_result['total_images']} 张图片，保留 {burst_result['kept_images']} 张"
                        )
                        results.update(burst_result)
                        burst_filter_applied = True
                        self.eta_checkpoint.emit(
                            {
                                "kind": "burst_result",
                                "total": int(burst_result.get("total_images") or 0),
                                "kept": int(burst_result.get("kept_images") or 0),
                            }
                        )
                        n_raw = int(burst_result.get("raw_companions_copied") or 0)
                        if n_raw:
                            raw_dir = burst_result.get("screened_raw_dir") or ""
                            self.status_updated.emit(
                                f"✓ 已复制 {n_raw} 个配对 RAW 至 Screened_raw_images"
                            )
                except Exception as e:
                    self.error_occurred.emit(f"连拍识别失败: {str(e)}")
                    traceback.print_exc()
                _emit_phase_progress("burst", 1, 1)
                self.eta_checkpoint.emit({"kind": "phase_done", "phase": "burst"})

                if not self.is_running:
                    self.finished.emit({"_aborted": True})
                    return

                if config.get("enable_gps_write"):
                    current_step += 1
                    gps_mode = config.get("gps_write_mode", "fixed")
                    mode_cn = (
                        "GPX 时间匹配"
                        if gps_mode == "gpx"
                        else "指定地点"
                    )
                    self.status_updated.emit(
                        f"[步骤 {current_step}/{total_steps}] 向 Screened_images 写入 GPS（{mode_cn}）…"
                    )
                    _emit_phase_progress("gps", 0, 1)
                    self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "gps"})
                    try:
                        gps_count, gps_detail = _main_flow_write_gps(
                            config, screened_dir
                        )
                        self.status_updated.emit(
                            f"✓ GPS 已写入 Screened_images：{gps_detail}"
                        )
                        results["gps_written"] = gps_count
                    except Exception as e:
                        self.error_occurred.emit(f"GPS 写入失败: {str(e)}")
                        results["gps_written"] = 0
                    _emit_phase_progress("gps", 1, 1)
                    self.eta_checkpoint.emit({"kind": "phase_done", "phase": "gps"})

                if not self.is_running:
                    self.finished.emit({"_aborted": True})
                    return
            else:
                _emit_burst_skipped_status(self.status_updated.emit, config)

            if config.get("enable_gps_write") and not burst_on:
                if os.path.isdir(screened_dir):
                    current_step += 1
                    gps_mode = config.get("gps_write_mode", "fixed")
                    mode_cn = (
                        "GPX 时间匹配"
                        if gps_mode == "gpx"
                        else "指定地点"
                    )
                    self.status_updated.emit(
                        f"[步骤 {current_step}/{total_steps}] 向 Screened_images 写入 GPS（{mode_cn}）…"
                    )
                    _emit_phase_progress("gps", 0, 1)
                    self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "gps"})
                    try:
                        gps_count, gps_detail = _main_flow_write_gps(
                            config, screened_dir
                        )
                        self.status_updated.emit(
                            f"✓ GPS 已写入 Screened_images：{gps_detail}"
                        )
                        results["gps_written"] = gps_count
                    except Exception as e:
                        self.error_occurred.emit(f"GPS 写入失败: {str(e)}")
                        results["gps_written"] = 0
                    _emit_phase_progress("gps", 1, 1)
                    self.eta_checkpoint.emit({"kind": "phase_done", "phase": "gps"})
                else:
                    self.status_updated.emit(
                        "GPS：未找到 Screened_images 目录，已跳过（无连拍筛选时请先准备该目录）。"
                    )
                    results["gps_written"] = 0

            # 可选：识别前用 DxO PureRAW 对 Screened 中的 RAW 降噪（无人值守 batch）。
            # 注意：DxO 失败时不能静默回退到内置 JPEG（画质很差），必须让用户
            # 选择：在 DxO 中处理完再继续 / 改用 Topaz 批量 / 使用内置 JPEG / 取消。
            dxo_outputs_map: Dict[str, str] = {}
            topaz_outputs_map: Dict[str, str] = {}
            if dxo_on and os.path.isdir(screened_dir):
                from dxo_pureraw import find_pureraw_exe, map_sources_to_outputs
                from image_io import RAW_EXTENSIONS, set_force_embedded_jpeg

                raw_paths = [
                    str(p)
                    for p in Path(screened_dir).rglob("*")
                    if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
                ]
                if not raw_paths:
                    self.status_updated.emit(
                        "DxO PureRAW：Screened_images 中没有 RAW 文件，跳过。"
                    )
                else:
                    exe = find_pureraw_exe()
                    failure_reason = (
                        ""
                        if exe is not None
                        else "未检测到 DxO PureRAW（可能未安装，或程序路径未配置）"
                    )
                    if exe is not None:
                        current_step += 1
                        self.status_updated.emit(
                            f"[步骤 {current_step}/{total_steps}] "
                            "DxO PureRAW 降噪 Screened RAW…"
                        )
                        _emit_phase_progress("dxo", 0, 1)
                        self.eta_checkpoint.emit(
                            {"kind": "phase_begin", "phase": "dxo"}
                        )
                        try:
                            from dxo_pureraw import run_pureraw_batch

                            dxo_stat = run_pureraw_batch(
                                raw_paths,
                                log_cb=self.status_updated.emit,
                                should_cancel=lambda: not self.is_running,
                            )
                            results["dxo_pureraw"] = {
                                "ok": int(dxo_stat.get("ok", 0)),
                                "fail": int(dxo_stat.get("fail", 0)),
                                "total": int(dxo_stat.get("total", 0)),
                            }
                            total_dxo = int(dxo_stat.get("total", len(raw_paths)))
                            ok_dxo = int(dxo_stat.get("ok", 0))
                            self.status_updated.emit(
                                f"{'✓' if ok_dxo >= total_dxo else '⚠'} "
                                f"DxO PureRAW：成功 {ok_dxo}/{total_dxo} 张"
                            )
                            if total_dxo and ok_dxo < total_dxo:
                                failure_reason = (
                                    f"DxO 只成功处理 {ok_dxo}/{total_dxo} 张，"
                                    "仍有 RAW 没有降噪输出"
                                )
                        except Exception as e:
                            failure_reason = f"DxO 调用失败：{e}"
                        finally:
                            _emit_phase_progress("dxo", 1, 1)
                            self.eta_checkpoint.emit(
                                {"kind": "phase_done", "phase": "dxo"}
                            )

                    if failure_reason:
                        while self.is_running:
                            found = map_sources_to_outputs(raw_paths)
                            missing = [
                                p
                                for p in raw_paths
                                if p not in found
                                and str(Path(p).resolve()) not in found
                            ]
                            if not missing:
                                break
                            decision = self._ask_dxo_decision(
                                failure_reason, len(missing), len(raw_paths),
                                raw_paths,
                            )
                            results["dxo_decision"] = decision
                            if decision == "cancel":
                                self.status_updated.emit(
                                    "已取消：DxO 处理失败后选择不继续。"
                                )
                                results["cancelled"] = True
                                self.finished.emit(results)
                                return
                            if decision == "retry":
                                found = map_sources_to_outputs(raw_paths)
                                still = [
                                    p
                                    for p in raw_paths
                                    if p not in found
                                    and str(Path(p).resolve()) not in found
                                ]
                                if not still:
                                    self.status_updated.emit(
                                        "✓ 已找到 DxO 输出，继续后续识别。"
                                    )
                                    break
                                failure_reason = (
                                    f"仍未检测到 {len(still)} 张 RAW 的 DxO 输出，"
                                    "请确认已在 DxO 中完成导出"
                                )
                                continue
                            if decision == "topaz":
                                try:
                                    from topaz_batch import run_topaz_batch

                                    out_dir = (
                                        Path(screened_dir).parent
                                        / f"{Path(screened_dir).name}_topaz"
                                    )
                                    stat = run_topaz_batch(
                                        raw_paths,
                                        str(out_dir),
                                        log_cb=self.status_updated.emit,
                                        should_cancel=lambda: not self.is_running,
                                    )
                                    topaz_outputs_map = dict(
                                        stat.get("outputs") or {}
                                    )
                                    results["topaz_batch"] = {
                                        "ok": int(stat.get("ok", 0)),
                                        "fail": int(stat.get("fail", 0)),
                                        "total": int(stat.get("total", 0)),
                                        "output_dir": str(out_dir),
                                    }
                                    if topaz_outputs_map:
                                        self.status_updated.emit(
                                            f"✓ Topaz 处理完成："
                                            f"{len(topaz_outputs_map)}/"
                                            f"{len(raw_paths)} 张"
                                        )
                                        break
                                    failure_reason = (
                                        "Topaz 未生成可用输出，请检查 Topaz "
                                        "是否已登录并支持当前 RAW 机型"
                                    )
                                except Exception as te:
                                    failure_reason = f"Topaz 处理失败：{te}"
                                continue
                            if decision == "jpeg":
                                set_force_embedded_jpeg(True)
                                results["dxo_fallback"] = "embedded_jpeg"
                                self.status_updated.emit(
                                    "已按选择使用内置 JPEG 继续处理"
                                    "（画质会明显下降）。"
                                )
                                break

            # 下一步：物种识别与裁剪归档
            if do_species:
                current_step += 1
                self.status_updated.emit(
                    f"[步骤 {current_step}/{total_steps}] 物种检测、裁剪与归档..."
                )
                _emit_phase_progress("species", 0, 1)
                self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "species"})
                
                try:
                    import time
                    start_time = time.time()

                    # 仅豆包API模式才读取配置文件（本地模型无需读取）
                    doubao_config = None
                    if not config.get('use_local_model', True):
                        import json
                        doubao_path = ensure_doubao_api_config_file(
                            Path(__file__).resolve().parent
                        )
                        with open(doubao_path, "r", encoding="utf-8") as f:
                            doubao_config = json.load(f)

                    # 初始化检测器（支持混合识别模式）
                    min_species_thr = None
                    if config.get('species_conf_threshold_enabled', False):
                        min_species_thr = float(
                            config.get('min_species_accept_confidence', 0.5)
                        )
                    detector = BirdAndEyeDetector(
                        enable_species=do_species,
                        use_local_model=config.get('use_local_model', True),
                        local_species_model=config.get(
                            'local_species_model', LOCAL_SPECIES_MODEL_MNV4S
                        ),
                        doubao_config=doubao_config,
                        geo_mode=normalize_species_geo_mode(
                            config.get('species_geo_mode', SPECIES_GEO_MODE_AUTO)
                        ),
                        min_species_accept_confidence=min_species_thr,
                        bird_detect_mode=normalize_bird_detect_mode(
                            config.get("bird_detect_mode", "normal")
                        ),
                    )
                    
                    # 连拍成功后仅处理筛选保留的图片；连拍失败则回退为扫描整个输入目录
                    output_root = config['crop_output_folder']
                    _img_exts = all_supported_extensions()

                    if burst_filter_applied:
                        image_files = screened_paths_for_kept_images(
                            results,
                            config["image_folder"],
                            screened_dir,
                        )
                        if not image_files:
                            self.status_updated.emit(
                                "⚠ 未在 Screened_images 中找到与筛选保留对应的文件，"
                                "物种步骤将回退为原库路径。"
                            )
                            image_files = [
                                p
                                for p in get_kept_images(results)
                                if os.path.isfile(p)
                            ]
                        else:
                            self.status_updated.emit(
                                f"物种识别/归档使用 Screened_images 共 {len(image_files)} 张"
                                "（与连拍筛选副本一致，可读取已写入的 GPS 以启用地理约束）"
                            )
                    elif not burst_on:
                        image_files = _collect_image_paths_under(screened_dir)
                        if not image_files:
                            msg = (
                                "输出文件夹下的 Screened_images 中未找到图片。\n"
                                f"路径：{screened_dir}\n"
                                "请先完成连拍筛选并生成该目录，或在连拍处理中勾选「加入主流程」。"
                            )
                            self.status_updated.emit(f"⚠ {msg}")
                            self.error_occurred.emit(msg)
                            return
                        self.status_updated.emit(
                            f"物种识别/归档：使用已筛选目录，共 {len(image_files)} 张"
                        )
                    else:
                        image_folder = config['image_folder']
                        _dual = config.get("dual_format_mode", "off")
                        _img_exts = extensions_for_dual_mode(_dual)
                        image_files = []
                        for root, dirs, files in os.walk(image_folder):
                            for file in files:
                                if Path(file).suffix.lower() in _img_exts:
                                    image_path = os.path.join(root, file)
                                    if image_path not in image_files:
                                        image_files.append(image_path)
                        image_files = list(set(image_files))
                        self.status_updated.emit(
                            "物种识别/归档：连拍步骤未成功完成，扫描全部输入图片"
                        )

                    # 无论是否勾选 DxO：同时存在 ARW 与其 DxO 生成图时，
                    # 一律优先用生成图、跳过 ARW（勾选只决定是否新跑批量）
                    if image_files:
                        try:
                            if topaz_outputs_map:
                                image_files = _apply_processing_output_map(
                                    image_files, topaz_outputs_map
                                )
                                self.status_updated.emit(
                                    f"来源选择：{len(topaz_outputs_map)} 张使用 "
                                    "Topaz 生成图"
                                )
                            from dxo_pureraw import map_and_filter

                            image_files, dxo_outputs_map = map_and_filter(
                                image_files
                            )
                            if dxo_outputs_map:
                                self.status_updated.emit(
                                    f"来源选择：{len(dxo_outputs_map)} 张存在 "
                                    "DxO 生成图，已优先使用并跳过对应 ARW"
                                )
                        except Exception as e:
                            self.status_updated.emit(
                                f"⚠ DxO 输出映射失败，改用 RAW 解码: {e}"
                            )

                    def _cfg_geo_str(v):
                        if v is None:
                            return None
                        s = str(v).strip()
                        return s or None

                    manual_province = _cfg_geo_str(config.get("province"))
                    manual_city = _cfg_geo_str(config.get("city"))

                    if not image_files:
                        self.status_updated.emit(
                            "⚠ 待处理图片列表为空，已跳过物种识别。"
                        )
                        results["crop_result"] = {
                            "total_crops": 0,
                            "processing_time": time.time() - start_time,
                        }
                    elif config.get("enable_image_clean_before_species", False):
                        self.status_updated.emit(
                            f"逐张切割大图（{len(image_files)} 张）："
                            "切割 → 只去模糊 → 识别鸟种…"
                        )
                        _run_species_crop_clean_identify(
                            self,
                            detector,
                            image_files,
                            output_root,
                            config,
                            start_time,
                            _emit_phase_progress,
                            results,
                            manual_province,
                            manual_city,
                        )
                    else:
                        total_crops = 0
                        archive_counter = {"n": 0}
                        n_spec = len(image_files)
                        self.eta_checkpoint.emit({"kind": "species_begin", "n": n_spec})

                        for idx, image_file in enumerate(image_files):
                            if not self.is_running:
                                break

                            self.status_updated.emit(
                                f"处理中: {os.path.basename(image_file)} ({idx+1}/{len(image_files)})"
                            )

                            try:
                                result_image, detection_results = detector.detect(
                                    image_file,
                                    manual_province=manual_province,
                                    manual_city=manual_city,
                                )

                                if detection_results.get("birds"):
                                    province = detection_results.get("province")
                                    city = detection_results.get("city")
                                    orig_img = detection_results.get("original_image")
                                    if orig_img is None:
                                        orig_img = detector.load_image(image_file)
                                    saved_paths = detector.crop_species(
                                        image=orig_img,
                                        birds=detection_results["birds"],
                                        output_dir=output_root,
                                        source_path=image_file,
                                        province=province,
                                        city=city,
                                        counter=archive_counter,
                                    )
                                    total_crops += len(saved_paths)
                            except Exception as e:
                                self.status_updated.emit(
                                    f"⚠ {os.path.basename(image_file)}: {str(e)}"
                                )
                            self.eta_checkpoint.emit(
                                {
                                    "kind": "species_tick",
                                    "done": idx + 1,
                                    "total": max(1, n_spec),
                                }
                            )
                            if n_spec > 0:
                                _emit_phase_progress("species", idx + 1, n_spec)

                        processing_time = time.time() - start_time
                        self.status_updated.emit(
                            f"✓ 已输出 {total_crops} 个裁剪归档文件，耗时 {processing_time:.2f} 秒"
                        )
                        results["crop_result"] = {
                            "total_crops": total_crops,
                            "species_method": detector.get_species_method(),
                            "processing_time": processing_time,
                        }

                except Exception as e:
                    self.error_occurred.emit(f"物种检测/归档失败: {str(e)}")
                    traceback.print_exc()
                _emit_phase_progress("species", 1, 1)
                self.eta_checkpoint.emit({"kind": "phase_done", "phase": "species"})

            if not self.is_running:
                self.finished.emit({"_aborted": True})
                return

            if config.get("enable_record_export_auto", False):
                current_step += 1
                self.status_updated.emit(
                    f"[步骤 {current_step}/{total_steps}] 导出观鸟记录（eBird / 观鸟记录中心）..."
                )
                _emit_phase_progress("record_export", 0, 1)
                self.eta_checkpoint.emit(
                    {"kind": "phase_begin", "phase": "record_export"}
                )
                try:
                    class_root, out_dir = _record_export_dirs_from_config(config)
                    if class_root and os.path.isdir(class_root):
                        written = export_from_classification(
                            class_root,
                            out_dir,
                            write_ebird_csv=bool(
                                config.get("record_export_ebird", True)
                            ),
                            write_china_bird_record_xls=bool(
                                config.get("record_export_birdreport", True)
                            ),
                            ebird_country=str(
                                config.get("record_export_ebird_country", "CN")
                                or "CN"
                            ),
                            ebird_state=str(
                                config.get("record_export_ebird_state", "FJ")
                                or "FJ"
                            ),
                            **_record_export_kwargs(config),
                        )
                        for _k, _p in written.items():
                            self.status_updated.emit(
                                f"  ✓ {_k}: {os.path.basename(_p)}"
                            )
                        self.status_updated.emit(
                            "  提示：请在导出文件中核对并自行修改数量后再上传各平台。"
                        )
                        results["record_export"] = written
                    else:
                        self.status_updated.emit(
                            "⚠ 跳过观鸟记录自动导出：分类归档目录不存在或为空"
                        )
                except Exception as e:
                    self.error_occurred.emit(f"观鸟记录导出失败: {str(e)}")
                _emit_phase_progress("record_export", 1, 1)
                self.eta_checkpoint.emit(
                    {"kind": "phase_done", "phase": "record_export"}
                )

            if not self.is_running:
                self.finished.emit({"_aborted": True})
                return

            if config.get("enable_track_map_auto", False):
                current_step += 1
                self.status_updated.emit(
                    f"[步骤 {current_step}/{total_steps}] 生成轨迹图..."
                )
                _emit_phase_progress("track_map", 0, 1)
                self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "track_map"})
                try:
                    reports_dir = _reports_dir_from_config(config)
                    photo_folder = config.get("crop_output_folder", "").strip()
                    if config.get("track_map_photo_source") == "screened":
                        photo_folder = os.path.join(
                            config.get("output_folder", ""), "Screened_images"
                        )
                    gpx_paths = _config_gpx_paths(config)
                    use_gpx = bool(config.get("track_map_use_gpx", True))
                    use_exif = bool(config.get("track_map_use_exif", True))
                    if not use_gpx:
                        use_exif = True
                    written = generate_track_maps(
                        reports_dir=reports_dir,
                        gpx_paths=gpx_paths if use_gpx else None,
                        photo_folder=photo_folder,
                        use_gpx_track=use_gpx,
                        use_exif_gps=use_exif,
                        radius_km=float(config.get("track_map_radius_km", 1.0)),
                        include_elevation=bool(
                            config.get("track_map_include_elevation", True)
                        ),
                        basemap_style=str(
                            config.get("track_map_basemap_style", "normal")
                        ),
                        exif_tz=normalize_tz_name(
                            config.get("gpx_match_exif_tz")
                            or config.get("track_map_exif_tz", DEFAULT_EXIF_TZ)
                        ),
                        gpx_tz=normalize_tz_name(
                            config.get("gpx_match_gpx_tz")
                            or config.get("track_map_gpx_tz", DEFAULT_GPX_TZ)
                        ),
                        location_name=_track_map_location_from_config(config),
                        province=str(config.get("province") or ""),
                        city=str(config.get("city") or ""),
                        logo_path=str(config.get("wm_logo_path", "") or ""),
                        logo_width_ratio=float(
                            config.get("wm_logo_width_ratio", 0.30)
                        ),
                        show_key_places=bool(
                            config.get("track_map_show_key_places", False)
                        ),
                        key_places_text=str(
                            config.get("track_map_key_places", "") or ""
                        ),
                        adaptive_rotate=bool(
                            config.get("track_map_adaptive_rotate", False)
                        ),
                        common_species_file=str(
                            config.get("track_map_common_species_file", "") or ""
                        ),
                        hide_common_species=bool(
                            config.get("track_map_hide_common_species", True)
                        ),
                        preview_only=False,
                    )
                    for k, p in written.items():
                        self.status_updated.emit(f"  ✓ {k}: {os.path.basename(p)}")
                    results["track_map"] = written
                except Exception as e:
                    self.error_occurred.emit(f"轨迹图生成失败: {str(e)}")
                _emit_phase_progress("track_map", 1, 1)
                self.eta_checkpoint.emit({"kind": "phase_done", "phase": "track_map"})

            if not self.is_running:
                self.finished.emit({"_aborted": True})
                return

            # 水印生成
            if config.get("enable_watermark_generation", False):
                current_step += 1
                self.status_updated.emit(
                    f"[步骤 {current_step}/{total_steps}] 生成水印图片..."
                )
                _emit_phase_progress("watermark", 0, 1)
                self.eta_checkpoint.emit({"kind": "phase_begin", "phase": "watermark"})
                try:
                    # 主流程模式下：优先使用文件夹设置自动生成的 classification 目录（crop_output_folder），
                    # 确保与物种识别归档目录一致；仅在 classification 目录无效时才 fallback 到 watermark_input_folder
                    crop_folder = config.get("crop_output_folder", "").strip()
                    wm_manual_folder = config.get("watermark_input_folder", "").strip()

                    # 优先使用 classification 目录（如果存在且包含图片）
                    if crop_folder and os.path.isdir(crop_folder):
                        imgs_in_crop = collect_images_recursive(crop_folder)
                        if imgs_in_crop:
                            source_folder = crop_folder
                        else:
                            # classification 目录为空，尝试 manual folder 或默认选择
                            source_folder = wm_manual_folder or choose_default_watermark_source(
                                image_folder=config.get("image_folder", ""),
                                crop_output_folder=crop_folder,
                                output_folder=config.get("output_folder", ""),
                            )
                    else:
                        # classification 目录不存在，使用手动设置或默认选择
                        source_folder = wm_manual_folder or choose_default_watermark_source(
                            image_folder=config.get("image_folder", ""),
                            crop_output_folder=crop_folder,
                            output_folder=config.get("output_folder", ""),
                        )
                    output_folder = (
                        config.get("watermark_output_folder", "").strip()
                        or os.path.join(config.get("output_folder", "./outputs"), "watermarked")
                    )
                    _wm_st = str(config.get("wm_watermark_style", "frame") or "frame")
                    if _wm_st not in ("frame", "inline"):
                        _wm_st = "frame"
                    _wm_ai_dn_model = str(
                        config.get("wm_ai_denoise_model", "realesrgan") or "realesrgan"
                    )
                    if _wm_ai_dn_model not in ("realesrgan", "nafnet"):
                        _wm_ai_dn_model = "realesrgan"
                    wopt = WatermarkOptions(
                        enable_location=bool(config.get("wm_enable_location", True)),
                        location_text=str(config.get("wm_location_text", "") or ""),
                        use_gps_city=bool(config.get("wm_use_gps_city", True)),
                        enable_date=bool(config.get("wm_enable_date", True)),
                        enable_species=bool(config.get("wm_enable_species", True)),
                        enable_camera_params=bool(config.get("wm_enable_camera", True)),
                        logo_path=str(config.get("wm_logo_path", "") or ""),
                        logo_width_ratio=float(config.get("wm_logo_width_ratio", 0.30)),
                        watermark_style=_wm_st,  # type: ignore[arg-type]
                        enable_auto_enhance=False,
                        enable_ai_exposure=bool(config.get("wm_enable_ai_exposure", False)),
                        ai_exposure_strength=float(config.get("wm_ai_exposure_strength", 1.0)),
                        enable_ai_denoise=bool(config.get("wm_enable_ai_denoise", False)),
                        enable_ai_sharpen=bool(config.get("wm_enable_ai_sharpen", False)),
                        ai_denoise_model=_wm_ai_dn_model,
                        ai_denoise_strength=float(config.get("wm_ai_denoise_strength", 0.5)),
                        ai_sharpen_strength=float(config.get("wm_ai_sharpen_strength", 0.5)),
                        ai_tile_size=int(config.get("wm_ai_tile_size", 512)),
                        collage_mode=normalize_collage_mode(
                            config.get("wm_collage_mode", "off")
                        ),
                        collage_allow_one_all=bool(
                            config.get("wm_collage_allow_one_all", False)
                        ),
                        collage_multi_species=bool(
                            config.get("wm_collage_multi_species", False)
                        ),
                    )
                    wm_result = generate_watermarks(
                        source_folder=source_folder,
                        output_folder=output_folder,
                        options=wopt,
                        prefer_folder_name_as_species=True,
                        progress_callback=lambda d: _emit_phase_progress(
                            "watermark",
                            int(d.get("done", 0)),
                            int(d.get("total", 1)),
                        ),
                        should_cancel=lambda: not self.is_running,
                        random_per_species=(
                            int(config.get("wm_random_per_species_count", 3))
                            if config.get("wm_random_per_species", False)
                            else None
                        ),
                    )
                    self.status_updated.emit(
                        f"✓ 水印生成完成: 共 {wm_result['total']}，成功 {wm_result['ok']}，失败 {wm_result['fail']}"
                    )
                    results["watermark_result"] = wm_result
                except Exception as e:
                    self.error_occurred.emit(f"水印生成失败: {str(e)}")
                _emit_phase_progress("watermark", 1, 1)
                self.eta_checkpoint.emit({"kind": "phase_done", "phase": "watermark"})
            
            self.progress_updated.emit(100)
            self.status_updated.emit("✓ 处理完成！")
            self.finished.emit(results)
            
        except Exception as e:
            self.error_occurred.emit(f"发生异常: {str(e)}\n{traceback.format_exc()}")
        finally:
            try:
                from image_io import set_force_embedded_jpeg

                set_force_embedded_jpeg(False)
            except Exception:
                pass
    
    def stop(self):
        """停止处理"""
        self.is_running = False
        with QMutexLocker(self._dxo_mutex):
            self._dxo_wait.wakeAll()


class WatermarkBatchThread(QThread):
    """在后台线程运行批量水印，避免阻塞 GUI。"""

    progress = pyqtSignal(int, int, int, int)  # percent(0-100), elapsed_sec, remaining_sec, done
    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        source_folder: str,
        output_folder: str,
        options: WatermarkOptions,
        parent=None,
        random_per_species: Optional[int] = None,
    ):
        super().__init__(parent)
        self._source_folder = source_folder
        self._output_folder = output_folder
        self._options = options
        self._random_per_species = random_per_species
        self._last_log_pct = -1
        self._t_start: float = 0.0
        self._last_pct: int = -1

    def run(self) -> None:
        import time as _t
        self._last_log_pct = -1
        self._last_pct = -1
        self._t_start = _t.time()

        def _emit(pct: int, done: int, total: int) -> None:
            pct = max(0, min(100, pct))
            if pct == self._last_pct and pct < 100:
                return
            self._last_pct = pct
            elapsed = int(_t.time() - self._t_start)
            if pct > 0:
                total_est = elapsed / (pct / 100.0)
                remaining = max(0, int(total_est - elapsed))
            else:
                remaining = 0
            self.progress.emit(pct, elapsed, remaining, done)

        def _cb(d: Dict) -> None:
            k = d.get("kind")
            tot = max(1, int(d.get("total", 1)))
            if k == "start":
                extra = ""
                _cm = normalize_collage_mode(
                    getattr(self._options, "collage_mode", "off")
                )
                if self._random_per_species and int(self._random_per_species) > 0:
                    if _cm != "off":
                        extra = (
                            f"（每物种≤{int(self._random_per_species)} 张成品："
                            f"先分横/竖再各池抽格，不跑鸟检）"
                        )
                    else:
                        extra = (
                            f"（每物种目录≤{int(self._random_per_species)} 张，"
                            f"半按像素面积、半随机，不跑鸟检）"
                        )
                if _cm != "off":
                    extra += f"；拼图 {_cm}"
                self.log_line.emit(f"水印批量：开始，共 {tot} 张{extra}…")
                _emit(0, 0, tot)
            elif k == "tick":
                done = int(d.get("done", 0))
                pct = min(100, (100 * done) // tot)
                _emit(pct, done, tot)
                if pct >= self._last_log_pct + 5 or done >= tot:
                    self.log_line.emit(f"水印批量：进度 {done}/{tot}（{pct}%）")
                    self._last_log_pct = pct
            elif k == "done":
                _emit(100, tot, tot)
            elif k == "status":
                msg = str(d.get("message") or "").strip()
                if msg:
                    self.log_line.emit(msg)

        try:
            r = generate_watermarks(
                source_folder=self._source_folder,
                output_folder=self._output_folder,
                options=self._options,
                prefer_folder_name_as_species=True,
                progress_callback=_cb,
                random_per_species=self._random_per_species,
            )
            self.log_line.emit(
                f"水印批量：结束，成功 {r.get('ok', 0)}，失败 {r.get('fail', 0)}。"
            )
            self.finished_ok.emit(r)
        except Exception as e:
            self.failed.emit(str(e))


class FullCollageThread(QThread):
    """全拼图：每个物种一张，不走主流程。"""

    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        source_folder: str,
        output_folder: str,
        background_path: str,
        place: str,
        when: str,
        species_count: str,
        duration: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._source_folder = source_folder
        self._output_folder = output_folder
        self._background_path = background_path
        self._place = place
        self._when = when
        self._species_count = species_count
        self._duration = duration

    def run(self) -> None:
        try:
            dest = build_full_species_collage(
                self._source_folder,
                self._output_folder,
                self._background_path,
                self._place,
                self._when,
                self._species_count,
                self._duration,
            )
            self.finished_ok.emit(dest)
        except Exception as e:
            self.failed.emit(str(e))


class SpeciesBatchThread(QThread):
    """单独对指定文件夹做鸟体裁切与物种识别（不走主流程）。"""

    progress = pyqtSignal(int, int, int, int)
    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)
    status_updated = pyqtSignal(str)
    eta_checkpoint = pyqtSignal(object)
    dxo_decision_required = pyqtSignal(dict)

    def __init__(
        self,
        source_folder: str,
        output_folder: str,
        config: Dict[str, Any],
        parent=None,
    ):
        super().__init__(parent)
        self._source_folder = source_folder
        self._output_folder = output_folder
        self._config = dict(config)
        self.is_running = True
        self._t_start = 0.0
        self._last_pct = -1
        self._dxo_mutex = QMutex()
        self._dxo_wait = QWaitCondition()
        self._dxo_decision: Optional[str] = None

    def _ask_dxo_decision(
        self, reason: str, pending: int, total: int, raw_paths: List[str]
    ) -> str:
        self._dxo_decision = None
        self.dxo_decision_required.emit(
            {
                "reason": reason,
                "pending": int(pending),
                "total": int(total),
                "raw_paths": list(raw_paths),
            }
        )
        with QMutexLocker(self._dxo_mutex):
            while self._dxo_decision is None and self.is_running:
                self._dxo_wait.wait(self._dxo_mutex, 200)
        if not self.is_running:
            return "cancel"
        return self._dxo_decision or "cancel"

    def set_dxo_decision(self, decision: str) -> None:
        with QMutexLocker(self._dxo_mutex):
            self._dxo_decision = str(decision or "cancel")
            self._dxo_wait.wakeAll()

    def stop(self) -> None:
        self.is_running = False
        with QMutexLocker(self._dxo_mutex):
            self._dxo_wait.wakeAll()

    def run(self) -> None:
        import time as _t

        self.is_running = True
        self._t_start = _t.time()
        config = self._config
        try:
            from image_io import set_force_embedded_jpeg

            set_force_embedded_jpeg(False)
        except Exception:
            pass
        source_folder = self._source_folder
        output_root = self._output_folder

        def _emit(pct: int, done: int, total: int) -> None:
            pct = max(0, min(100, int(pct)))
            if pct == self._last_pct and pct < 100:
                return
            self._last_pct = pct
            elapsed = int(_t.time() - self._t_start)
            if pct > 0:
                remaining = max(0, int(elapsed / (pct / 100.0) - elapsed))
            else:
                remaining = 0
            self.progress.emit(pct, elapsed, remaining, done)

        def _emit_phase_progress(_phase: str, done: int, total: int) -> None:
            tot = max(1, int(total))
            _emit(min(100, (100 * int(done)) // tot), int(done), tot)

        def _log(msg: str) -> None:
            self.log_line.emit(msg)

        try:
            Path(output_root).mkdir(parents=True, exist_ok=True)
            image_files = _collect_image_paths_under(
                source_folder,
                str(config.get("dual_format_mode", "off") or "off"),
            )
            if not image_files:
                raise FileNotFoundError(f"目录中没有可处理的图片：{source_folder}")

            doubao_config = None
            if not config.get("use_local_model", True):
                import json

                doubao_path = ensure_doubao_api_config_file(
                    Path(__file__).resolve().parent
                )
                with open(doubao_path, "r", encoding="utf-8") as f:
                    doubao_config = json.load(f)

            min_species_thr = None
            if config.get("species_conf_threshold_enabled", False):
                min_species_thr = float(
                    config.get("min_species_accept_confidence", 0.5)
                )
            detector = BirdAndEyeDetector(
                enable_species=True,
                use_local_model=config.get("use_local_model", True),
                local_species_model=config.get(
                    "local_species_model", LOCAL_SPECIES_MODEL_MNV4S
                ),
                doubao_config=doubao_config,
                geo_mode=normalize_species_geo_mode(
                    config.get("species_geo_mode", SPECIES_GEO_MODE_AUTO)
                ),
                min_species_accept_confidence=min_species_thr,
                bird_detect_mode=normalize_bird_detect_mode(
                    config.get("bird_detect_mode", "normal")
                ),
            )

            def _cfg_geo_str(v):
                if v is None:
                    return None
                s = str(v).strip()
                return s or None

            manual_province = _cfg_geo_str(config.get("province"))
            manual_city = _cfg_geo_str(config.get("city"))
            results: Dict[str, Any] = {}
            start_time = _t.time()

            # 可选：识别前用 DxO PureRAW 降噪 RAW。失败时必须让用户选择：
            # 在 DxO 中处理完再继续 / 改用 Topaz / 内置 JPEG / 取消。
            topaz_outputs_map: Dict[str, str] = {}
            if config.get("enable_dxo_pureraw"):
                from dxo_pureraw import (
                    find_pureraw_exe,
                    map_sources_to_outputs,
                )
                from image_io import is_raw_path, set_force_embedded_jpeg

                raw_paths = [p for p in image_files if is_raw_path(p)]
                if not raw_paths:
                    _log("DxO PureRAW：输入目录中没有 RAW 文件，跳过。")
                else:
                    exe = find_pureraw_exe()
                    failure_reason = (
                        ""
                        if exe is not None
                        else "未检测到 DxO PureRAW（可能未安装，或程序路径未配置）"
                    )
                    if exe is not None:
                        _log(
                            f"DxO PureRAW：降噪 {len(raw_paths)} 张 RAW"
                            "（按上次预设，处理期间界面可继续）…"
                        )
                        try:
                            from dxo_pureraw import run_pureraw_batch

                            dxo_stat = run_pureraw_batch(
                                raw_paths,
                                log_cb=_log,
                                should_cancel=lambda: not self.is_running,
                            )
                            results["dxo_pureraw"] = {
                                "ok": int(dxo_stat.get("ok", 0)),
                                "fail": int(dxo_stat.get("fail", 0)),
                                "total": int(dxo_stat.get("total", 0)),
                            }
                            total_dxo = int(
                                dxo_stat.get("total", len(raw_paths))
                            )
                            ok_dxo = int(dxo_stat.get("ok", 0))
                            _log(
                                f"{'✓' if ok_dxo >= total_dxo else '⚠'} "
                                f"DxO PureRAW：成功 {ok_dxo}/{total_dxo} 张"
                            )
                            if total_dxo and ok_dxo < total_dxo:
                                failure_reason = (
                                    f"DxO 只成功处理 {ok_dxo}/{total_dxo} 张，"
                                    "仍有 RAW 没有降噪输出"
                                )
                        except Exception as e:
                            failure_reason = f"DxO 调用失败：{e}"

                    if failure_reason:
                        while self.is_running:
                            found = map_sources_to_outputs(raw_paths)
                            missing = [
                                p
                                for p in raw_paths
                                if p not in found
                                and str(Path(p).resolve()) not in found
                            ]
                            if not missing:
                                break
                            decision = self._ask_dxo_decision(
                                failure_reason, len(missing), len(raw_paths),
                                raw_paths,
                            )
                            results["dxo_decision"] = decision
                            if decision == "cancel":
                                _log("已取消：DxO 处理失败后选择不继续。")
                                results["cancelled"] = True
                                self.finished_ok.emit(results)
                                return
                            if decision == "retry":
                                found = map_sources_to_outputs(raw_paths)
                                still = [
                                    p
                                    for p in raw_paths
                                    if p not in found
                                    and str(Path(p).resolve()) not in found
                                ]
                                if not still:
                                    _log("✓ 已找到 DxO 输出，继续后续识别。")
                                    break
                                failure_reason = (
                                    f"仍未检测到 {len(still)} 张 RAW 的 DxO "
                                    "输出，请确认已在 DxO 中完成导出"
                                )
                                continue
                            if decision == "topaz":
                                try:
                                    from topaz_batch import run_topaz_batch

                                    out_dir = (
                                        Path(output_root).parent
                                        / f"{Path(output_root).name}_topaz"
                                    )
                                    stat = run_topaz_batch(
                                        raw_paths,
                                        str(out_dir),
                                        log_cb=_log,
                                        should_cancel=lambda: not self.is_running,
                                    )
                                    topaz_outputs_map = dict(
                                        stat.get("outputs") or {}
                                    )
                                    if topaz_outputs_map:
                                        _log(
                                            f"✓ Topaz 处理完成："
                                            f"{len(topaz_outputs_map)}/"
                                            f"{len(raw_paths)} 张"
                                        )
                                        break
                                    failure_reason = (
                                        "Topaz 未生成可用输出，请检查 Topaz "
                                        "是否已登录并支持当前 RAW 机型"
                                    )
                                except Exception as te:
                                    failure_reason = f"Topaz 处理失败：{te}"
                                continue
                            if decision == "jpeg":
                                set_force_embedded_jpeg(True)
                                results["dxo_fallback"] = "embedded_jpeg"
                                _log(
                                    "已按选择使用内置 JPEG 继续处理"
                                    "（画质会明显下降）。"
                                )
                                break

            # 无论是否勾选 DxO：目录里同时存在 ARW 与其 DxO 生成图时，
            # 一律优先用生成图、跳过 ARW（勾选只决定是否新跑 PureRAW 批量）
            try:
                if topaz_outputs_map:
                    image_files = _apply_processing_output_map(
                        image_files, topaz_outputs_map
                    )
                    _log(
                        f"来源选择：{len(topaz_outputs_map)} 张使用 Topaz 生成图"
                    )
                from dxo_pureraw import map_and_filter

                image_files, dxo_map = map_and_filter(image_files)
                if dxo_map:
                    _log(
                        f"来源选择：{len(dxo_map)} 张存在 DxO 生成图，"
                        "已优先使用并跳过对应 ARW"
                    )
            except Exception as e:
                _log(f"⚠ DxO 输出映射失败，改用 RAW 解码: {e}")

            _log(
                f"单独裁切识别：开始，共 {len(image_files)} 张 → {output_root}"
            )
            _emit(0, 0, len(image_files))

            if config.get("enable_image_clean_before_species", False):
                _run_species_crop_clean_identify(
                    self,
                    detector,
                    image_files,
                    output_root,
                    config,
                    start_time,
                    _emit_phase_progress,
                    results,
                    manual_province,
                    manual_city,
                )
            else:
                total_crops = 0
                archive_counter = {"n": 0}
                n_spec = len(image_files)
                for idx, image_file in enumerate(image_files):
                    if not self.is_running:
                        break
                    _log(
                        f"处理中: {os.path.basename(image_file)} "
                        f"({idx + 1}/{n_spec})"
                    )
                    try:
                        _vis, detection_results = detector.detect(
                            image_file,
                            manual_province=manual_province,
                            manual_city=manual_city,
                        )
                        if detection_results.get("birds"):
                            orig_img = detection_results.get("original_image")
                            if orig_img is None:
                                orig_img = detector.load_image(image_file)
                            saved_paths = detector.crop_species(
                                image=orig_img,
                                birds=detection_results["birds"],
                                output_dir=output_root,
                                source_path=image_file,
                                province=detection_results.get("province"),
                                city=detection_results.get("city"),
                                counter=archive_counter,
                            )
                            total_crops += len(saved_paths)
                    except Exception as e:
                        _log(f"⚠ {os.path.basename(image_file)}: {e}")
                    _emit_phase_progress("species", idx + 1, n_spec)
                processing_time = _t.time() - start_time
                results["crop_result"] = {
                    "total_crops": total_crops,
                    "species_method": detector.get_species_method(),
                    "processing_time": processing_time,
                }
                _log(
                    f"✓ 已输出 {total_crops} 个裁剪归档文件，"
                    f"耗时 {processing_time:.2f} 秒"
                )

            if not self.is_running:
                results["_aborted"] = True
            cr = results.get("crop_result") or {}
            cr["total"] = len(image_files)
            cr["output_folder"] = output_root
            results["crop_result"] = cr
            _emit(100, len(image_files), len(image_files))
            self.finished_ok.emit(results)
        except Exception as e:
            self.failed.emit(str(e))
        finally:
            try:
                from image_io import set_force_embedded_jpeg

                set_force_embedded_jpeg(False)
            except Exception:
                pass


class ImageCleanThread(QThread):
    """后台清洗鸟图目录，避免阻塞 GUI。"""

    progress = pyqtSignal(int, int)  # done, total
    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        folder: str,
        options: ImageCleanOptions,
        parent=None,
    ):
        super().__init__(parent)
        self._folder = folder
        self._options = options
        self.is_running = True

    def stop(self):
        """异步停止：清洗循环在下一张图前退出。"""
        self.is_running = False

    def run(self) -> None:
        try:
            def _cb(d: Dict) -> None:
                k = d.get("kind")
                tot = max(1, int(d.get("total", 1)))
                done = int(d.get("done", 0))
                if k == "start":
                    self.log_line.emit(f"图片清洗：开始扫描，共 {tot} 张…")
                elif k == "tick":
                    self.progress.emit(done, tot)
                    if done == tot or done % 10 == 0:
                        phase = d.get("phase", "")
                        self.log_line.emit(
                            f"图片清洗：进度 {done}/{tot}"
                            + (f"（{phase}）" if phase else "")
                        )
                elif k == "done":
                    self.progress.emit(tot, tot)

            r = clean_bird_images(
                self._folder,
                self._options,
                progress_callback=_cb,
                should_cancel=lambda: not self.is_running,
            )
            d = r.as_dict()
            self.log_line.emit(
                "图片清洗完成："
                f"总计 {d['total']}，保留 {d['kept']}，"
                f"无鸟体 {d['removed_no_bird']}，模糊 {d['removed_blurry']}，"
                f"重复 {d['removed_duplicate']}，失败 {d['failed']}"
            )
            self.finished_ok.emit(d)
        except Exception as e:
            self.failed.emit(str(e))


class BatchGpsThread(QThread):
    """后台批量写入照片 GPS（统一坐标 / GPX 时间匹配），避免阻塞 GUI。"""

    progress = pyqtSignal(int, int, str)  # done, total, filename
    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, params: Dict[str, Any], parent=None):
        super().__init__(parent)
        self._params = dict(params)
        self._total = 0

    def run(self) -> None:
        try:
            def _progress(done: int, total: int, name: str) -> None:
                self._total = int(total)
                self.progress.emit(int(done), int(total), str(name or ""))

            def _log(msg: str) -> None:
                self.log_line.emit(str(msg))

            p = self._params
            if p.get("mode") == "gpx":
                stats = batch_write_gps_from_gpx(
                    p["folder"],
                    gpx_paths=p["gpx_paths"],
                    exif_tz=p["exif_tz"],
                    gpx_tz=p["gpx_tz"],
                    # GPX 模式下以 GPX 插值坐标为准，覆盖照片中已有/被污染的 GPS
                    prefer_exif_gps=False,
                    progress_cb=_progress,
                    log_cb=_log,
                )
                stats["mode"] = "gpx"
                stats["folder"] = p["folder"]
                self.finished_ok.emit(stats)
            else:
                count = batch_write_gps_exif(
                    p["folder"],
                    p["lat"],
                    p["lon"],
                    p.get("alt"),
                    progress_cb=_progress,
                    log_cb=_log,
                )
                self.finished_ok.emit(
                    {
                        "mode": "fixed",
                        "folder": p["folder"],
                        "lat": p["lat"],
                        "lon": p["lon"],
                        "written": int(count),
                        "total": self._total,
                    }
                )
        except Exception as e:
            self.failed.emit(str(e))


class TrackMapThread(QThread):
    """子进程生成轨迹图，避免 matplotlib 与 Qt 同线程死锁。"""

    log_line = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, kwargs: Dict[str, Any], parent=None):
        super().__init__(parent)
        self._kwargs = dict(kwargs)

    @staticmethod
    def _subprocess_popen_kwargs() -> Dict[str, Any]:
        """Windows 下隐藏控制台窗口，避免「闪一下像退出」。"""
        import subprocess as sp

        kw: Dict[str, Any] = {}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(sp, "CREATE_NO_WINDOW", 0)
        return kw

    def run(self) -> None:
        import json
        import subprocess
        import tempfile
        import time

        self.log_line.emit("轨迹图：已启动生成子进程…")
        use_gpx_track = bool(self._kwargs.get("use_gpx_track", True))
        if use_gpx_track:
            self.log_line.emit("轨迹图：GPX 时间匹配模式")
        else:
            self.log_line.emit("轨迹图：照片 EXIF GPS 模式（不使用 GPX）")
        src_dir = Path(__file__).resolve().parent
        try:
            with tempfile.TemporaryDirectory(prefix="birdy_trackmap_") as td:
                kin = Path(td) / "kwargs.json"
                kout = Path(td) / "result.json"
                kin.write_text(
                    json.dumps(self._kwargs, ensure_ascii=False),
                    encoding="utf-8",
                )
                cmd = [
                    sys.executable,
                    "-m",
                    "gpx_track.generate_worker",
                    str(kin),
                    str(kout),
                ]
                env = os.environ.copy()
                env["PYTHONPATH"] = str(src_dir) + os.pathsep + env.get(
                    "PYTHONPATH", ""
                )
                popen_kw = self._subprocess_popen_kwargs()
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=str(src_dir),
                    env=env,
                    **popen_kw,
                )
                last_ping = time.monotonic()
                ping_msg = (
                    "轨迹图：仍在生成中（匹配 GPX、下载底图、绘制 PNG）…"
                    if use_gpx_track
                    else "轨迹图：仍在生成中（读取照片 GPS、下载底图、绘制 PNG）…"
                )
                while proc.poll() is None:
                    now = time.monotonic()
                    if now - last_ping >= 3.0:
                        self.log_line.emit(ping_msg)
                        last_ping = now
                    time.sleep(0.25)
                stdout, stderr = proc.communicate(timeout=30)
                if proc.returncode != 0:
                    err_body = (stderr or stdout or "").strip()
                    if kout.is_file():
                        try:
                            payload = json.loads(kout.read_text(encoding="utf-8"))
                            if payload.get("error"):
                                err_body = str(payload["error"]).strip()
                        except Exception:
                            pass
                    self.failed.emit(
                        err_body or f"子进程退出码 {proc.returncode}"
                    )
                    return
                if not kout.is_file():
                    self.failed.emit("轨迹图子进程未生成结果文件")
                    return
                written = json.loads(kout.read_text(encoding="utf-8"))
                if written.get("error"):
                    self.failed.emit(str(written["error"]))
                    return
                self.log_line.emit("轨迹图：子进程绘制完成，正在载入结果…")
                self.finished_ok.emit(written)
        except subprocess.TimeoutExpired:
            self.failed.emit("轨迹图生成超时（超过 10 分钟）")
        except Exception as e:
            self.failed.emit(f"{e}\n{traceback.format_exc()}")


class BirdDetectionGUI(QMainWindow):
    """瞰鸟 (Birdy) GUI 主程序"""

    _APP_NAME_CN = "瞰鸟"
    _APP_NAME_EN = "Birdy"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Birdy")
        self.setGeometry(100, 100, 1200, 800)
        self.app_version = self._load_skill_version()

        # 窗口与任务栏图标（优先使用 birdy_logo_128.png）
        self._set_window_icon()
        
        # 初始化变量
        self.worker_thread: Optional[WorkerThread] = None
        self._wm_batch_thread: Optional[WatermarkBatchThread] = None
        self._full_collage_thread: Optional[FullCollageThread] = None
        self._species_batch_thread: Optional[SpeciesBatchThread] = None
        self._image_clean_thread: Optional[ImageCleanThread] = None
        self._track_map_thread: Optional[TrackMapThread] = None
        self._track_map_progress: Optional[QProgressDialog] = None
        self._track_map_preview_dialog = None
        self.config: Dict = self._get_default_config()
        self._process_start_monotonic: Optional[float] = None
        self._process_time_timer = QTimer(self)
        self._process_time_timer.setInterval(500)
        self._process_time_timer.timeout.connect(self._refresh_process_time_labels)
        self._eta_phases: List[Dict[str, Any]] = []
        self._flow_eta = FlowEtaEstimator()
        self._eta_species_t0: Optional[float] = None
        self._eta_species_done = 0
        self._eta_species_total = 0
        self._ema_sec_per_species: Optional[float] = None
        self._eta_ema_alpha = 0.35
        
        # 设置全局样式
        self._set_global_style()
        
        # 构建UI
        self._init_ui()
        self._load_config()
        
        # 默认最大化窗口
        self.showMaximized()

    @staticmethod
    def _load_skill_version() -> str:
        try:
            info = Path(__file__).resolve().parent.parent / "version-info.json"
            if info.exists():
                with open(info, "r", encoding="utf-8") as f:
                    d = json.load(f)
                v = str(d.get("version", "2.0.7"))
                rd = str(d.get("release_date", "") or "").strip()
                if rd:
                    return f"{v}（{rd}）"
                return v
        except Exception:
            pass
        return "2.0.7"

    @staticmethod
    def _primary_screen_dpr() -> float:
        app = QApplication.instance()
        if app:
            scr = app.primaryScreen()
            if scr is not None:
                return max(1.0, float(scr.devicePixelRatio()))
        return 1.0

    @staticmethod
    def _logo_search_directories() -> List[Path]:
        """
        可能存放 Birdy logo 的目录（去重）。
        兼容：从项目根启动、从 src 启动、工作目录在根或 src、resources 在根或误放在 src 下。
        """
        here = Path(__file__).resolve()
        src_dir = here.parent
        root_dir = src_dir.parent
        cwd = Path.cwd()
        candidates = [
            root_dir / "resources",
            root_dir,
            src_dir / "resources",
            src_dir,
            cwd / "resources",
            cwd,
            cwd / "src" / "resources",
            cwd.parent / "resources",
            cwd.parent,
        ]
        out: List[Path] = []
        seen = set()
        for d in candidates:
            try:
                key = str(d.resolve())
            except Exception:
                continue
            if key in seen:
                continue
            seen.add(key)
            out.append(d)
        return out

    @staticmethod
    def _resolve_birdy_logo_asset(names: Tuple[str, ...]) -> Optional[Path]:
        for d in BirdDetectionGUI._logo_search_directories():
            for name in names:
                p = d / name
                if p.is_file():
                    return p
        return None

    @staticmethod
    def _logo_path_for_icon() -> Optional[Path]:
        """软件 Birdy 图标（任务栏/窗口），勿用版权人 logo。"""
        return BirdDetectionGUI._resolve_birdy_logo_asset(
            (
                "birdy_logo.ico",
                "birdy_logo_128.png",
                "birdy_logo_640.png",
            )
        )

    @staticmethod
    def _logo_path_for_banner() -> Optional[Path]:
        """顶栏 Banner：仅 Birdy 品牌图。"""
        return BirdDetectionGUI._resolve_birdy_logo_asset(
            (
                "birdy_logo_640.png",
                "birdy_logo_128.png",
            )
        )

    @staticmethod
    def _copyright_holder_logo_path() -> Optional[Path]:
        """版权说明区：仅版权人提供的 logo（默认 resources/logo.png）。"""
        return BirdDetectionGUI._resolve_birdy_logo_asset(("logo.png", "logo.ico"))

    def _set_window_icon(self):
        """任务栏与标题栏左侧图标（多尺寸，利于 Windows 壳）"""
        try:
            from PyQt5.QtGui import QPixmap, QPainter, QColor, QIcon, QPolygon
            from PyQt5.QtCore import QPoint
            from PyQt5.QtWidgets import QStyle

            path = self._logo_path_for_icon()
            if path is not None:
                pm = QPixmap(str(path))
                if not pm.isNull():
                    # Windows 任务栏对非方形 pixmap 兼容差：先缩放到方形透明画布再入 QIcon
                    icon = QIcon()
                    for s in (16, 24, 32, 48, 64, 128, 256):
                        canvas = QPixmap(s, s)
                        canvas.fill(Qt.transparent)
                        painter = QPainter(canvas)
                        scaled = pm.scaled(
                            s, s, Qt.KeepAspectRatio, Qt.SmoothTransformation
                        )
                        x = (s - scaled.width()) // 2
                        y = (s - scaled.height()) // 2
                        painter.drawPixmap(x, y, scaled)
                        painter.end()
                        icon.addPixmap(canvas)
                    self.setWindowIcon(icon)
                    return

            pixmap = QPixmap(256, 256)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(QColor(46, 139, 87))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(60, 100, 140, 100)
            painter.drawEllipse(150, 70, 60, 60)
            painter.setBrush(QColor(39, 118, 73))
            painter.drawEllipse(70, 120, 80, 60)
            painter.setBrush(QColor(255, 255, 255))
            painter.drawEllipse(175, 85, 18, 18)
            painter.setBrush(QColor(0, 0, 0))
            painter.drawEllipse(180, 90, 10, 10)
            painter.setBrush(QColor(255, 140, 0))
            painter.drawPolygon(
                QPolygon([QPoint(205, 95), QPoint(245, 100), QPoint(205, 105)])
            )
            painter.end()
            self.setWindowIcon(QIcon(pixmap))
        except Exception as e:
            print(f"设置图标时出错: {e}")
            from PyQt5.QtWidgets import QStyle
            self.setWindowIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))
    
    def _set_global_style(self):
        """设置全局样式

        字体统一用 pt（点）而非 px：高 DPI 下 px 易偏小，且 QSS 会覆盖 setFont()，
        改 QFont 若未同步样式表会看不到效果。
        """
        style = """
            QMainWindow {
                background-color: #f4f4f5;
            }

            QWidget {
                font-family: 'Segoe UI', 'Microsoft YaHei UI', sans-serif;
                font-size: 10pt;
                color: #171717;
            }

            QLabel {
                color: #171717;
                background: transparent;
            }

            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #ffffff;
                border: 1px solid rgba(23, 23, 23, 0.10);
                border-radius: 8px;
                padding: 4px 8px;
                color: #171717;
                font-size: 10pt;
                min-height: 24px;
            }

            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border: 1px solid #1f6b45;
            }

            QPushButton {
                background-color: #ffffff;
                border: 1px solid rgba(23, 23, 23, 0.10);
                border-radius: 8px;
                padding: 4px 16px;
                color: #171717;
                font-weight: 500;
                font-size: 10pt;
                min-height: 28px;
            }

            QPushButton:hover {
                background-color: #f4f4f5;
                border: 1px solid rgba(23, 23, 23, 0.18);
            }

            QPushButton:pressed {
                background-color: #ececee;
            }

            QPushButton:disabled {
                background-color: #f4f4f5;
                color: #737373;
                border: 1px solid rgba(23, 23, 23, 0.08);
            }

            QCheckBox {
                spacing: 8px;
                font-size: 10pt;
                color: #171717;
            }

            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border: 1px solid rgba(23, 23, 23, 0.18);
                border-radius: 4px;
                background-color: #ffffff;
            }

            QCheckBox::indicator:checked {
                background-color: #1f6b45;
                border: 1px solid #1f6b45;
            }

            QCheckBox::indicator:hover {
                border: 1px solid #1f6b45;
            }

            QRadioButton {
                spacing: 8px;
                font-size: 10pt;
            }

            QRadioButton::indicator {
                width: 16px;
                height: 16px;
                border: 1px solid rgba(23, 23, 23, 0.18);
                border-radius: 8px;
                background-color: #ffffff;
            }

            QRadioButton::indicator:checked {
                background-color: #1f6b45;
                border: 1px solid #1f6b45;
            }

            QRadioButton::indicator:hover {
                border: 1px solid #1f6b45;
            }

            QProgressBar {
                background-color: #ececee;
                border: none;
                border-radius: 4px;
                text-align: center;
                height: 8px;
                font-size: 9pt;
                color: #525252;
            }

            QProgressBar::chunk {
                background-color: #1f6b45;
                border-radius: 4px;
            }

            QTextEdit {
                background-color: #ffffff;
                border: 1px solid rgba(23, 23, 23, 0.10);
                border-radius: 8px;
                padding: 8px;
                font-family: 'Cascadia Mono', 'Consolas', 'Microsoft YaHei UI', monospace;
                font-size: 9pt;
                color: #171717;
            }

            QTableWidget {
                background-color: #ffffff;
                border: 1px solid rgba(23, 23, 23, 0.10);
                border-radius: 8px;
                font-size: 10pt;
                gridline-color: rgba(23, 23, 23, 0.06);
            }

            QTableWidget::item {
                padding: 4px 8px;
            }

            QHeaderView::section {
                background-color: #f4f4f5;
                color: #525252;
                padding: 8px;
                border: none;
                border-bottom: 1px solid rgba(23, 23, 23, 0.08);
                font-size: 10pt;
                font-weight: 500;
            }
        """
        self.setStyleSheet(style)
    
    def _get_default_config(self) -> Dict:
        """获取默认配置"""
        return {
            'image_folder': '',
            'dual_format_mode': 'off',
            'output_root_folder': '',
            'output_folder': './outputs',
            'crop_output_folder': './crops',
            'enable_gps_write': True,
            'gps_latitude': 31.2304,  # 上海
            'gps_longitude': 121.4737,
            'gps_altitude': 0,
            'location_name': '上海',
            'province': '上海',
            'city': '上海',
            'time_threshold': 1.0,
            'burst_keep_ratio': 0.2,
            'burst_keep_min': 2,
            'keep_top_n': 2,
            'focus_score_weight': 9.0,
            'area_score_weight': 1.0,
            'enable_burst_detection': True,
            'use_bird_detection': True,
            'bird_detect_mode': 'normal',
            'use_eye_detection': False,
            'use_fast_mode': True,
            'fast_mode_sample_ratio': 0.5,
            'generate_burst_report': False,
            'enable_species_detection': True,
            'enable_crop': True,
            'generate_species_report': False,
            # 切割后识别前 / 分类目录图片清洗
            'enable_image_clean_before_species': False,
            'image_clean_remove_no_bird': True,
            'image_clean_remove_blurry': True,
            'image_clean_dedupe': True,
            'image_clean_min_clarity': 35,
            'image_clean_dup_similarity': 92,
            'image_clean_folder': '',
            'species_input_folder': '',
            # 物种识别模式配置
            'use_local_model': True,  # 默认使用本地模型
            'local_species_model': LOCAL_SPECIES_MODEL_MNV4S,
            # 地理约束：基准测试 ResNet34 在 auto/china/province 下约 87.7% top1（浦口集）
            'species_geo_mode': SPECIES_GEO_MODE_AUTO,
            'enable_doubao_api': False,  # 默认不启用豆包API
            'doubao_api_key': '',
            # 未知种类阈值：仅当 species_conf_threshold_enabled 为 True 时在地理后判顶一生效
            'species_conf_threshold_enabled': False,
            # 识别前用 DxO PureRAW 降噪 Screened 中的 RAW（需已安装 PureRAW 并配好预设）
            'enable_dxo_pureraw': False,
            'min_species_accept_confidence': 0.5,
            # 水印生成
            'enable_watermark_generation': False,
            'watermark_input_folder': '',
            'watermark_output_folder': './watermarked',
            'wm_logo_path': '',
            'wm_enable_location': True,
            'wm_location_text': '',
            'wm_use_gps_city': True,
            'wm_enable_date': True,
            'wm_enable_species': True,
            'wm_enable_camera': True,
            'wm_logo_width_ratio': 0.30,
            'wm_watermark_style': 'frame',
            'wm_random_per_species': False,
            'wm_random_per_species_count': 3,
            'wm_collage_mode': 'off',
            'wm_collage_allow_one_all': False,
            'wm_collage_multi_species': False,
            'wm_full_collage_bg': '',
            'wm_full_collage_place': '',
            'wm_full_collage_when': '',
            'wm_full_collage_duration': '',
            'wm_full_collage_count': '',
            # AI 增强（水印前曝光/降噪/锐化，流水线顺序：曝光→降噪→锐化）
            'wm_enable_ai_exposure': False,
            'wm_ai_exposure_strength': 1.0,
            'wm_enable_ai_denoise': False,
            'wm_enable_ai_sharpen': False,
            'wm_ai_denoise_model': 'realesrgan',  # "realesrgan" 或 "nafnet"
            'wm_ai_denoise_strength': 0.5,
            'wm_ai_sharpen_strength': 0.5,
            'wm_ai_tile_size': 512,
            # 观鸟记录导出（主流程自动导出默认关闭）
            'enable_record_export_auto': False,
            'record_export_classification_folder': '',
            'record_export_output_folder': '',
            'record_export_ebird': True,
            'record_export_birdreport': True,
            'record_export_ebird_country': 'CN',
            'record_export_ebird_state': 'FJ',
            'record_export_count_individuals': True,
            'record_export_spatial_km': 0.1,
            'record_export_time_minutes': 120.0,
            'record_export_location_time_minutes': 30.0,
            # 可折叠区块默认展开
            'ui_section_expanded_geo': True,
            'ui_section_expanded_burst': True,
            'ui_section_expanded_species': True,
            'ui_section_expanded_watermark': False,
            'ui_section_expanded_export': True,
            # GPX / 轨迹图
            'gpx_file_path': '',
            'gpx_file_paths': [],
            'gpx_apply_to_screened': True,
            'enable_track_map_auto': False,
            'track_map_use_gpx': True,
            'track_map_use_exif': True,
            'track_map_photo_source': 'classification',
            'track_map_photo_folder_override': '',
            'track_map_radius_km': 1.0,
            'track_map_include_elevation': True,
            'track_map_adaptive_rotate': False,
            'track_map_basemap_style': 'normal',
            'track_map_show_key_places': False,
            'track_map_key_places': '',
            'track_map_hide_common_species': True,
            'gps_write_mode': 'fixed',
            'gpx_match_exif_tz': DEFAULT_EXIF_TZ,
            'gpx_match_gpx_tz': DEFAULT_GPX_TZ,
            'ui_section_expanded_track_map': False,
        }
    
    def _init_ui(self):
        """初始化用户界面（顶栏固定，下方为可滚动的功能区）"""
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._create_top_banner())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setSpacing(16)
        body_layout.setContentsMargins(16, 16, 16, 16)
        settings_panel = self._create_settings_panel()
        settings_panel.setMinimumWidth(420)
        body_layout.addWidget(settings_panel, 1)
        body_layout.addWidget(self._create_status_panel(), 1)
        outer.addWidget(body, 1)

        self.setCentralWidget(central)

    def _create_top_banner(self) -> QWidget:
        """顶部固定品牌栏（不参与下方滚动）"""
        from PyQt5.QtGui import QPixmap

        banner = QWidget()
        banner.setObjectName("birdyTopBanner")
        banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        banner.setStyleSheet(
            "#birdyTopBanner { background-color: #fafafa; "
            "border-bottom: 1px solid rgba(23, 23, 23, 0.08); }"
        )

        row = QHBoxLayout(banner)
        row.setContentsMargins(16, 12, 24, 12)
        row.setSpacing(12)

        logo_h = 56
        logo_label = QLabel()
        logo_label.setAlignment(Qt.AlignCenter)
        logo_path = self._logo_path_for_banner()
        if logo_path is not None:
            pm = QPixmap(str(logo_path))
            if not pm.isNull():
                dpr = self._primary_screen_dpr()
                scaled = pm.scaledToHeight(
                    max(1, int(logo_h * dpr)), Qt.SmoothTransformation
                )
                scaled.setDevicePixelRatio(dpr)
                logo_label.setPixmap(scaled)
        logo_label.setFixedHeight(logo_h)
        logo_label.setMinimumWidth(logo_h)
        row.addWidget(logo_label, 0, Qt.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        text_col.setContentsMargins(0, 0, 0, 0)

        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_row.setContentsMargins(0, 0, 0, 0)
        mark = QLabel()
        mark.setFixedSize(8, 8)
        mark.setStyleSheet(
            "background-color: #1f6b45; border-radius: 4px;"
        )
        name_row.addWidget(mark, 0, Qt.AlignVCenter)
        cn = QLabel(self._APP_NAME_CN)
        cn.setStyleSheet(
            "color: #171717; font-size: 16px; font-weight: 600;"
        )
        name_row.addWidget(cn, 0, Qt.AlignVCenter)
        en = QLabel(self._APP_NAME_EN)
        en.setStyleSheet("color: #525252; font-size: 13px; font-weight: 400;")
        name_row.addWidget(en, 0, Qt.AlignVCenter)
        name_row.addStretch(1)
        text_col.addLayout(name_row)

        ver = QLabel(self.app_version)
        ver.setStyleSheet(
            "color: #737373; font-size: 12px; font-family: 'Cascadia Mono', Consolas, monospace;"
        )
        text_col.addWidget(ver)

        row.addLayout(text_col)
        row.addStretch(1)

        return banner
    
    def _create_settings_panel(self) -> QWidget:
        """创建设置面板（可滚动，避免大字/高 DPI 下纵向空间不足时控件被压扁裁切）"""
        scroll = _make_vertical_scroll()

        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(0, 0, 8, 0)

        # ═════ 文件夹设置 ═════
        folder_card, folder_group = self._create_card("文件夹")
        folder_layout = QFormLayout()
        folder_layout.setSpacing(8)
        folder_layout.setContentsMargins(12, 10, 12, 12)
        
        # 图片文件夹
        folder_row = QHBoxLayout()
        self.image_folder_input = QLineEdit()
        self.image_folder_input.setReadOnly(True)
        folder_btn = QPushButton("浏览...")
        folder_btn.clicked.connect(lambda: self._select_folder('image_folder'))
        folder_row.addWidget(self.image_folder_input, 1)
        folder_row.addWidget(folder_btn)
        folder_layout.addRow("图片文件夹:", folder_row)

        dual_format_row = QHBoxLayout()
        self.dual_format_combo = QComboBox()
        self.dual_format_combo.addItem("关", "off")
        self.dual_format_combo.addItem("仅 JPG", "jpg_only")
        self.dual_format_combo.addItem("JPG + 复制 RAW", "jpg_copy_raw")
        _df = self.config.get("dual_format_mode", "off")
        _dfi = self.dual_format_combo.findData(_df)
        self.dual_format_combo.setCurrentIndex(_dfi if _dfi >= 0 else 0)
        self.dual_format_combo.setToolTip(
            "RAW+JPG 同目录时使用：主流程只处理 JPG；"
            "「复制 RAW」在筛选后将配对 RAW 写入 Screened_raw_images。"
        )
        dual_format_row.addWidget(self.dual_format_combo, 1)
        folder_layout.addRow("RAW+JPG:", dual_format_row)

        # 输出根目录（固定本机路径；与相片文件夹名自动生成 screened_* / classification_* / reports）
        output_root_row = QHBoxLayout()
        self.output_root_input = QLineEdit()
        self.output_root_input.setText(self.config.get("output_root_folder", ""))
        self.output_root_input.setPlaceholderText("例如 D:/birdy/output（留空则使用下方手动路径）")
        output_root_btn = QPushButton("浏览...")
        output_root_btn.clicked.connect(lambda: self._select_folder("output_root_folder"))
        output_root_row.addWidget(self.output_root_input, 1)
        output_root_row.addWidget(output_root_btn)
        folder_layout.addRow("输出根目录:", output_root_row)

        self.derived_paths_label = QLabel("")
        self.derived_paths_label.setWordWrap(True)
        self.derived_paths_label.setMinimumWidth(0)
        self.derived_paths_label.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.derived_paths_label.setStyleSheet("color: #525252; font-size: 12px;")
        self.derived_paths_label.setVisible(False)
        folder_layout.addRow("自动生成:", self.derived_paths_label)

        # 手动路径（仅当输出根目录为空时使用）
        self._legacy_paths_container = QWidget()
        legacy_form = QFormLayout()
        legacy_form.setSpacing(8)
        legacy_form.setContentsMargins(0, 0, 0, 0)
        output_row = QHBoxLayout()
        self.output_folder_input = QLineEdit()
        self.output_folder_input.setText(self.config['output_folder'])
        output_btn = QPushButton("浏览...")
        output_btn.clicked.connect(lambda: self._select_folder('output_folder'))
        output_row.addWidget(self.output_folder_input, 1)
        output_row.addWidget(output_btn)
        legacy_form.addRow("输出文件夹:", output_row)
        crop_row = QHBoxLayout()
        self.crop_folder_input = QLineEdit()
        self.crop_folder_input.setText(self.config['crop_output_folder'])
        crop_btn = QPushButton("浏览...")
        crop_btn.clicked.connect(lambda: self._select_folder('crop_output_folder'))
        crop_row.addWidget(self.crop_folder_input, 1)
        crop_row.addWidget(crop_btn)
        legacy_form.addRow("分类归档文件夹:", crop_row)
        self._legacy_paths_container.setLayout(legacy_form)
        folder_layout.addRow(self._legacy_paths_container)

        self._refresh_derived_paths_display()
        self._refresh_track_map_path_ui()
        self.output_root_input.textChanged.connect(
            lambda _t: self._refresh_derived_paths_display()
        )
        self.output_root_input.textChanged.connect(
            lambda _t: self._refresh_track_map_path_ui()
        )
        self.dual_format_combo.currentIndexChanged.connect(
            lambda _i: self._refresh_derived_paths_display()
        )

        folder_group.setLayout(folder_layout)
        layout.addWidget(folder_card)
        
        # ═════ 地理位置（可收起；主流程勾选在标题栏）═════
        self.gps_write_checkbox = QCheckBox("加入主流程")
        self.gps_write_checkbox.setChecked(self.config["enable_gps_write"])
        self.gps_write_checkbox.setToolTip(
            "勾选后，连拍筛选完成时按下方「写入方式」自动写入 Screened_images：\n"
            "指定地点统一经纬度，或按 GPX 与 EXIF 时间匹配插值写入。"
        )
        self.gps_write_checkbox.stateChanged.connect(self._on_gps_write_changed)
        self._style_flow_header_checkbox(self.gps_write_checkbox)

        geo_card, geo_group = self._create_collapsible_card(
            "地理位置",
            "geo",
            header_widgets=[self.gps_write_checkbox],
        )
        geo_layout = QFormLayout()
        geo_layout.setSpacing(8)
        geo_layout.setContentsMargins(12, 10, 12, 12)

        geo_gps_hint = QLabel(
            "GPS 写入二选一（勾选「加入主流程」后自动执行）："
            "指定地点统一经纬度，或 GPX 按拍摄时间匹配。"
            "下方「批量写入照片 GPS」可随时单独对任意文件夹执行（方式与上方写入方式一致）。"
        )
        geo_gps_hint.setWordWrap(True)
        geo_gps_hint.setStyleSheet("color: #525252; font-size: 12px;")
        geo_layout.addRow(geo_gps_hint)

        self.gps_write_mode_group = QButtonGroup(self)
        mode_row = QHBoxLayout()
        self.gps_mode_fixed_radio = QRadioButton("指定地点统一写入")
        self.gps_mode_gpx_radio = QRadioButton("GPX 按拍摄时间匹配")
        self.gps_write_mode_group.addButton(self.gps_mode_fixed_radio, 0)
        self.gps_write_mode_group.addButton(self.gps_mode_gpx_radio, 1)
        _gps_mode = self.config.get("gps_write_mode", "fixed")
        if _gps_mode == "gpx":
            self.gps_mode_gpx_radio.setChecked(True)
        else:
            self.gps_mode_fixed_radio.setChecked(True)
        self.gps_mode_fixed_radio.setToolTip(
            "主流程：向 Screened_images 写入上方查询/填写的统一经纬度。"
        )
        self.gps_mode_gpx_radio.setToolTip(
            "主流程：按 GPX 轨迹与 EXIF 拍摄时间（见下方时区）插值后写入 GPS。"
        )
        self.gps_write_mode_group.buttonClicked.connect(
            self._on_gps_write_mode_changed
        )
        mode_row.addWidget(self.gps_mode_fixed_radio)
        mode_row.addWidget(self.gps_mode_gpx_radio)
        mode_row.addStretch(1)
        geo_layout.addRow("写入方式:", mode_row)

        amap_row = QHBoxLayout()
        amap_cfg_label = QLabel("高德API:")
        amap_cfg_label.setToolTip("地名转坐标优先走高德；密钥在 amap_api_config.json 中配置")
        amap_row.addWidget(amap_cfg_label)
        amap_cfg_btn = QPushButton("打开配置文件")
        amap_cfg_btn.setToolTip("编辑 amap_api_config.json，填写 api_key（与豆包配置方式相同）")
        amap_cfg_btn.clicked.connect(self._open_amap_config_file)
        amap_row.addWidget(amap_cfg_btn)
        amap_row.addStretch()
        geo_layout.addRow("", amap_row)
        
        # 地址输入：历史地点下拉，查过的地址自动保存
        location_row = QHBoxLayout()
        self._location_history_busy = False
        self.location_input = QComboBox()
        self.location_input.setEditable(True)
        self.location_input.setInsertPolicy(QComboBox.NoInsert)
        self.location_input.setMaxVisibleItems(12)
        self.location_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.location_input.setToolTip(
            "输入新地址后点「查询」或离开输入框，会联网查询并自动保存。\n"
            "下拉可直接选用以前查过的位置，填入经纬度，不再重新查询。"
        )
        location_edit = self.location_input.lineEdit()
        location_edit.setPlaceholderText("输入地址，或下拉选择历史位置")
        location_edit.editingFinished.connect(self._on_location_edit_finished)
        completer = self.location_input.completer()
        if completer is not None:
            completer.setFilterMode(Qt.MatchContains)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.location_input.activated.connect(self._on_location_history_picked)
        location_row.addWidget(self.location_input, 1)

        self.location_query_btn = QPushButton("查询")
        self.location_query_btn.clicked.connect(self._query_location_gps)
        self.location_query_btn.setToolTip(
            "新地址联网查询并自动保存；已保存的地址直接填入经纬度"
        )
        location_row.addWidget(self.location_query_btn)
        geo_layout.addRow("地址:", location_row)
        
        # 纬度
        self.lat_input = QLineEdit()
        self.lat_input.setPlaceholderText("例: 31.230416")
        self.lat_input.setText(str(self.config['gps_latitude']))
        self.lat_input.setMaxLength(12)
        geo_layout.addRow("纬度:", self.lat_input)

        # 经度
        self.lon_input = QLineEdit()
        self.lon_input.setPlaceholderText("例: 121.473682")
        self.lon_input.setText(str(self.config['gps_longitude']))
        self.lon_input.setMaxLength(13)
        geo_layout.addRow("经度:", self.lon_input)
        
        # 省市显示（只读）
        self.province_city_display = QLineEdit()
        self.province_city_display.setReadOnly(True)
        self.province_city_display.setPlaceholderText("查询后自动显示省市")
        geo_layout.addRow("省市:", self.province_city_display)

        self.gps_gpx_group = QGroupBox("GPX 轨迹与时间（主流程 GPX 模式 / 下方独立按钮）")
        gpx_form = QFormLayout()
        gpx_form.setSpacing(8)

        gpx_row = QHBoxLayout()
        self.gpx_list = QListWidget()
        self.gpx_list.setMaximumHeight(84)
        self.gpx_list.setToolTip(
            "可添加多个 GPX（分段记录），生成地图与 GPS 匹配时按时间合并"
        )
        gpx_add_btn = QPushButton("添加 GPX...")
        gpx_add_btn.clicked.connect(self._add_gpx_files)
        gpx_remove_btn = QPushButton("移除")
        gpx_remove_btn.clicked.connect(self._remove_selected_gpx)
        gpx_merge_btn = QPushButton("合并为文件...")
        gpx_merge_btn.setToolTip("将列表中的 GPX 合并保存为一个文件")
        gpx_merge_btn.clicked.connect(self._merge_gpx_files_dialog)
        gpx_btn_row = QHBoxLayout()
        gpx_btn_row.addWidget(gpx_add_btn)
        gpx_btn_row.addWidget(gpx_remove_btn)
        gpx_btn_row.addWidget(gpx_merge_btn)
        gpx_btn_row.addStretch(1)
        gpx_form.addRow("GPX 轨迹:", self.gpx_list)
        gpx_form.addRow("", gpx_btn_row)

        self.gpx_match_exif_tz_combo = self._create_timezone_combo(
            self._config_gpx_match_exif_tz()
        )
        self.gpx_match_exif_tz_combo.setToolTip(
            "EXIF DateTimeOriginal 所对应的 IANA 时区（可输入搜索，如 Asia/Shanghai）。\n"
            "与 GPX 时区一起换算到 UTC 后再匹配。"
        )
        gpx_form.addRow("EXIF 时区:", self.gpx_match_exif_tz_combo)

        self.gpx_match_gpx_tz_combo = self._create_timezone_combo(
            self._config_gpx_match_gpx_tz()
        )
        self.gpx_match_gpx_tz_combo.setToolTip(
            "GPX <time> 所对应的 IANA 时区（默认 UTC）。"
        )
        gpx_form.addRow("GPX 时区:", self.gpx_match_gpx_tz_combo)

        self.gpx_apply_screened_checkbox = QCheckBox(
            "写入到输出目录 Screened_images（否则写入图片文件夹）"
        )
        self.gpx_apply_screened_checkbox.setChecked(
            self.config.get("gpx_apply_to_screened", True)
        )
        gpx_form.addRow("", self.gpx_apply_screened_checkbox)

        self.gpx_apply_btn = QPushButton("批量写入照片 GPS")
        self.gpx_apply_btn.setToolTip(
            "不依赖「开始处理」：对所选文件夹批量写入 GPS。\n"
            "写入方式与上方「写入方式」一致：\n"
            "· 指定地点统一写入 → 使用上方经纬度\n"
            "· GPX 按拍摄时间匹配 → 使用 GPX 与 EXIF 时间（上方时区）"
        )
        self.gpx_apply_btn.clicked.connect(self._apply_batch_gps_to_photos)
        gpx_form.addRow("", self.gpx_apply_btn)

        self.gps_gpx_group.setLayout(gpx_form)
        geo_layout.addRow(self.gps_gpx_group)

        self._on_gps_write_mode_changed()
        
        geo_group.setLayout(geo_layout)
        layout.addWidget(geo_card)
        
        # ═════ 连拍处理（可收起；主流程勾选在标题栏）═════
        self.enable_burst_detection_checkbox = QCheckBox("加入主流程")
        self.enable_burst_detection_checkbox.setToolTip(
            "勾选：对「图片文件夹」做连拍分组与筛选，并写入 Screened_images。\n"
            "不勾选：跳过连拍，后续从已有 Screened_images 读取。"
        )
        self.enable_burst_detection_checkbox.setChecked(
            self.config.get("enable_burst_detection", True)
        )
        self.enable_burst_detection_checkbox.toggled.connect(
            self._on_burst_detection_toggled
        )
        self._style_flow_header_checkbox(self.enable_burst_detection_checkbox)

        process_card, process_group = self._create_collapsible_card(
            "连拍",
            "burst",
            header_widgets=[self.enable_burst_detection_checkbox],
        )
        process_layout = QFormLayout()
        process_layout.setSpacing(8)
        process_layout.setContentsMargins(12, 10, 12, 12)
        
        # 时间阈值
        self.time_threshold_input = QDoubleSpinBox()
        self.time_threshold_input.setRange(0.1, 10.0)
        self.time_threshold_input.setSingleStep(0.1)
        self.time_threshold_input.setValue(self.config['time_threshold'])
        self.time_threshold_input.setSuffix(" 秒")
        process_layout.addRow("连拍时间阈值:", self.time_threshold_input)
        
        self.burst_keep_ratio_input = QDoubleSpinBox()
        self.burst_keep_ratio_input.setRange(0.05, 1.0)
        self.burst_keep_ratio_input.setSingleStep(0.05)
        self.burst_keep_ratio_input.setDecimals(2)
        self.burst_keep_ratio_input.setValue(
            float(self.config.get("burst_keep_ratio", 0.2))
        )
        self.burst_keep_ratio_input.setToolTip(
            "同一连拍组内：保留张数 = 组内总张数×比例，再与「最少保留」取较大值、不超过组大小。"
            "快速模式也按全组总张数计算；先按抽样比例抽候选再精选。"
        )
        process_layout.addRow("连拍保留比例:", self.burst_keep_ratio_input)
        
        self.burst_keep_min_input = QSpinBox()
        self.burst_keep_min_input.setRange(1, 50)
        self.burst_keep_min_input.setValue(
            int(self.config.get("burst_keep_min", self.config.get("keep_top_n", 2)))
        )
        self.burst_keep_min_input.setToolTip(
            "每组至少尝试保留的张数；与比例取 max 后不超过该组总张数"
        )
        process_layout.addRow("连拍最少保留:", self.burst_keep_min_input)

        # 对焦/面积标准化权重（总分 10 分）
        self.focus_score_weight_input = QDoubleSpinBox()
        self.focus_score_weight_input.setRange(0.0, 10.0)
        self.focus_score_weight_input.setSingleStep(0.5)
        self.focus_score_weight_input.setDecimals(1)
        self.focus_score_weight_input.setValue(
            float(self.config.get("focus_score_weight", 9.0))
        )
        self.focus_score_weight_input.setToolTip(
            "对焦评分在组内标准化(0-10)后的权重，默认 9（总分 10 中占 9 分）"
        )
        self.area_score_weight_input = QDoubleSpinBox()
        self.area_score_weight_input.setRange(0.0, 10.0)
        self.area_score_weight_input.setSingleStep(0.5)
        self.area_score_weight_input.setDecimals(1)
        self.area_score_weight_input.setValue(
            float(self.config.get("area_score_weight", 1.0))
        )
        self.area_score_weight_input.setToolTip(
            "鸟体面积在组内标准化(0-10)后的权重，默认 1（总分 10 中占 1 分）"
        )

        from PyQt5.QtWidgets import QHBoxLayout as _QHL
        _ratio_row = _QHL()
        _ratio_row.addWidget(self.focus_score_weight_input)
        _ratio_row.addWidget(QLabel(":"))
        _ratio_row.addWidget(self.area_score_weight_input)
        process_layout.addRow("对焦:面积 权重:", _ratio_row)
        
        # 启用鸟体检测
        self.use_bird_detection_checkbox = QCheckBox("启用鸟体检测")
        self.use_bird_detection_checkbox.setChecked(self.config['use_bird_detection'])
        self.use_bird_detection_checkbox.setToolTip(
            "连拍评分用鸟体框。普通：仅全图 1280 推理。"
            "精细：全图之外，长边大于 5000 时再对画面中心检一次。"
        )
        self.use_bird_detection_checkbox.toggled.connect(
            self._on_bird_detection_toggled
        )
        self.bird_detect_mode_combo = QComboBox()
        self.bird_detect_mode_combo.addItem("普通", "normal")
        self.bird_detect_mode_combo.addItem("精细", "fine")
        _mode = normalize_bird_detect_mode(
            self.config.get("bird_detect_mode", "normal")
        )
        self.bird_detect_mode_combo.setCurrentIndex(1 if _mode == "fine" else 0)
        self.bird_detect_mode_combo.setToolTip(
            "普通：只做全图检测。精细：现有全图 + 中心复检（长边>5000）。"
        )
        bird_row = QHBoxLayout()
        bird_row.addWidget(self.use_bird_detection_checkbox)
        bird_row.addWidget(self.bird_detect_mode_combo)
        bird_row.addStretch(1)
        process_layout.addRow("", bird_row)

        # 启用鸟眼检测（依赖鸟体检测）
        self.use_eye_detection_checkbox = QCheckBox("启用鸟眼检测（需先启用鸟体检测）")
        self.use_eye_detection_checkbox.setChecked(
            self.config.get("use_eye_detection", False)
        )
        process_layout.addRow("", self.use_eye_detection_checkbox)
        
        # 快速模式
        self.use_fast_mode_checkbox = QCheckBox("使用快速模式")
        self.use_fast_mode_checkbox.setChecked(self.config['use_fast_mode'])
        self.use_fast_mode_checkbox.setToolTip(
            "只对抽样比例对应的照片跑鸟检/对焦以加速（等步长抽取，不少于保留数）。"
            "保留比例仍相对本组总张数（例如 0.1 即约 10%）。"
        )
        self.fast_mode_sample_ratio_input = QDoubleSpinBox()
        self.fast_mode_sample_ratio_input.setRange(0.0, 1.0)
        self.fast_mode_sample_ratio_input.setSingleStep(0.05)
        self.fast_mode_sample_ratio_input.setDecimals(2)
        self.fast_mode_sample_ratio_input.setValue(
            float(self.config.get("fast_mode_sample_ratio", 0.5))
        )
        self.fast_mode_sample_ratio_input.setToolTip(
            "快速模式抽样比例，0–1。例如 0.5 约抽一半跑鸟检/对焦，0.25 约四分之一，"
            "1 则全组都跑。不少于最终保留张数。"
        )
        fast_row = QHBoxLayout()
        fast_row.addWidget(self.use_fast_mode_checkbox)
        fast_row.addWidget(QLabel("抽样比例:"))
        fast_row.addWidget(self.fast_mode_sample_ratio_input)
        fast_row.addStretch(1)
        process_layout.addRow("", fast_row)
        self.use_fast_mode_checkbox.toggled.connect(
            self.fast_mode_sample_ratio_input.setEnabled
        )
        self.fast_mode_sample_ratio_input.setEnabled(
            self.use_fast_mode_checkbox.isChecked()
        )
        
        process_group.setLayout(process_layout)
        layout.addWidget(process_card)
        self._on_burst_detection_toggled(
            self.enable_burst_detection_checkbox.isChecked()
        )
        self._on_bird_detection_toggled(self.use_bird_detection_checkbox.isChecked())
        
        # ═════ 物种识别（可收起；主流程勾选在标题栏）═════
        self.enable_species_checkbox = QCheckBox("加入主流程")
        self.enable_species_checkbox.setToolTip(
            "勾选：主流程中对筛选后照片做物种识别并按鸟体裁剪归档。\n"
            "不勾选：主流程跳过识别。仍可用本卡片的「单独裁切并识别」处理指定文件夹。"
        )
        self.enable_species_checkbox.setChecked(
            self.config.get("enable_species_detection", True)
        )
        self._style_flow_header_checkbox(self.enable_species_checkbox)

        species_card, species_group = self._create_collapsible_card(
            "物种识别",
            "species",
            header_widgets=[self.enable_species_checkbox],
        )
        species_layout = QFormLayout()
        species_layout.setSpacing(8)
        species_layout.setContentsMargins(12, 10, 12, 12)

        species_in_row = QHBoxLayout()
        self.species_input_folder_input = QLineEdit()
        self.species_input_folder_input.setText(
            self.config.get("species_input_folder", "")
        )
        self.species_input_folder_input.setPlaceholderText(
            "留空则用上方「相片文件夹」；不加入主流程也可单独裁切识别"
        )
        species_in_btn = QPushButton("浏览...")
        species_in_btn.clicked.connect(
            lambda: self._select_folder("species_input_folder")
        )
        species_in_row.addWidget(self.species_input_folder_input, 1)
        species_in_row.addWidget(species_in_btn)
        species_layout.addRow("指定相片文件夹:", species_in_row)

        self.species_run_btn = QPushButton("单独裁切并识别")
        self.species_run_btn.setToolTip(
            "对上方指定目录（或相片文件夹）做鸟体裁切与物种识别，写入分类归档目录。\n"
            "不需要勾选「加入主流程」，也不跑连拍筛选。"
        )
        self.species_run_btn.clicked.connect(self._run_species_batch)
        species_layout.addRow("", self.species_run_btn)

        # 模型模式选择 - 使用radiobutton
        model_layout = QHBoxLayout()
        model_layout.setSpacing(12)
        
        self.local_model_radio = QRadioButton("本地模型 (离线)")
        self.local_model_radio.setChecked(self.config['use_local_model'])
        self.local_model_radio.toggled.connect(lambda checked: self._on_model_mode_changed(0 if checked else 1))
        model_layout.addWidget(self.local_model_radio)
        
        self.doubao_model_radio = QRadioButton(
            "豆包 Seed 2.0 视觉（在线，约 1 张/秒）"
        )
        self.doubao_model_radio.setChecked(not self.config['use_local_model'])
        self.doubao_model_radio.toggled.connect(lambda checked: self._on_model_mode_changed(1 if checked else 0))
        model_layout.addWidget(self.doubao_model_radio)
        
        species_layout.addRow("物种识别模式:", model_layout)

        self.local_species_model_combo = QComboBox()
        self.local_species_model_combo.addItem(
            "MobileNetV4-S（默认，birdy_mnv4s）",
            LOCAL_SPECIES_MODEL_MNV4S,
        )
        self.local_species_model_combo.addItem(
            "ResNet34（旧模型，bird_info.json）",
            LOCAL_SPECIES_MODEL_RESNET34,
        )
        self.local_species_model_combo.addItem(
            "EfficientNet-B0（SuperBirdID birdid2024）",
            LOCAL_SPECIES_MODEL_EFFICIENTNET,
        )
        self.local_species_model_combo.setToolTip(
            "仅在选择「本地模型」时生效。\n"
            "默认 MobileNetV4-S：models/birdy_mnv4s_infer.pt，"
            "物种名单是 data/birdy_mnv4s_info.json，分类编号与旧模型不同。\n"
            "ResNet34 与 EfficientNet-B0 仍使用 models/bird_info.json。"
        )
        self.local_species_model_combo.currentIndexChanged.connect(
            self._on_local_species_model_changed
        )
        species_layout.addRow("本地物种模型:", self.local_species_model_combo)

        self.dxo_pureraw_checkbox = QCheckBox(
            "识别前用 DxO PureRAW 降噪（Screened 中 RAW）"
        )
        self.dxo_pureraw_checkbox.setChecked(
            bool(self.config.get("enable_dxo_pureraw", False))
        )
        self.dxo_pureraw_checkbox.setToolTip(
            "连拍筛选后，调用本机 DxO PureRAW（Lightroom 插件接口）批量降噪：\n"
            "DeepPRIME 处理按 PureRAW 界面「上次使用的预设」执行，建议预设为\n"
            "DeepPRIME XD3 + 输出 JPEG（质量 100）。识别与裁切改用 DxO 输出，\n"
            "不再对 RAW 做 demosaic。未安装 PureRAW 时自动跳过并回退 RAW。"
        )
        species_layout.addRow("", self.dxo_pureraw_checkbox)

        self.species_geo_mode_combo = QComboBox()
        self.species_geo_mode_combo.addItem(
            "自动（有 GPS/省份用省名单，否则全国）", SPECIES_GEO_MODE_AUTO
        )
        self.species_geo_mode_combo.addItem(
            "全国名单", SPECIES_GEO_MODE_CHINA
        )
        self.species_geo_mode_combo.addItem(
            "仅省份名单（无省信息时回退全国）", SPECIES_GEO_MODE_PROVINCE
        )
        self.species_geo_mode_combo.addItem(
            "不限制地理", SPECIES_GEO_MODE_NONE
        )
        self.species_geo_mode_combo.setToolTip(
            "在模型 top10 候选上按地理名单筛选。\n"
            "浦口测试集：自动/全国/省份约 87.7% top1；不限制约 75.1%。\n"
            "省份来自照片 EXIF GPS 或左侧「地理位置」中的省/市。"
        )
        self.species_geo_mode_combo.currentIndexChanged.connect(
            self._on_species_geo_mode_changed
        )
        species_layout.addRow("地理约束:", self.species_geo_mode_combo)
        
        # 豆包API配置文件链接
        config_layout = QHBoxLayout()
        config_label = QLabel("豆包API配置:")
        config_link = QPushButton("打开配置文件")
        config_link.clicked.connect(self._open_config_file)
        config_layout.addWidget(config_label)
        config_layout.addWidget(config_link)
        species_layout.addRow("", config_layout)

        # 未知种类阈值（可选）：不勾选时不对 top10 做置信度初筛，仅按地理规则筛选
        min_species_row = QHBoxLayout()
        self.min_species_threshold_enable_checkbox = QCheckBox("启用")
        self.min_species_threshold_enable_checkbox.setChecked(
            self.config.get('species_conf_threshold_enabled', False)
        )
        self.min_species_conf_input = QDoubleSpinBox()
        self.min_species_conf_input.setRange(0.0, 1.0)
        self.min_species_conf_input.setSingleStep(0.05)
        self.min_species_conf_input.setDecimals(2)
        self.min_species_conf_input.setValue(
            float(self.config.get('min_species_accept_confidence', 0.5))
        )
        self.min_species_conf_input.setEnabled(
            self.min_species_threshold_enable_checkbox.isChecked()
        )
        self.min_species_conf_input.setToolTip(
            "勾选「启用」后：在地理规则完成之后，若**顶一**置信度仍低于设定值，则归为未知。\n"
            "浦口 ResNet34 基准：启用 ≥0.5 阈值会使 top1 准确率降至约 65%，建议保持关闭。\n"
            "本地仍会应用名单外 0.8 等地理规则；豆包名单外须 >0.75。"
        )
        self.min_species_threshold_enable_checkbox.setToolTip(
            "默认关闭（推荐）：浦口测试集 ResNet34 在关闭时约 87.7% top1；"
            "开启后置信度门槛会显著增加「未知种类」并降低准确率。"
        )
        self.min_species_threshold_enable_checkbox.toggled.connect(
            self.min_species_conf_input.setEnabled
        )
        min_species_row.addWidget(self.min_species_threshold_enable_checkbox)
        min_species_row.addWidget(self.min_species_conf_input)
        min_species_row.addStretch()
        species_layout.addRow("未知种类阈值(可选):", min_species_row)

        # ---- 图片清洗（切割后识别前 / 分类目录）----
        self.image_clean_before_species_checkbox = QCheckBox(
            "切割后、识别前清洗切割图（主流程与单独识别）"
        )
        self.image_clean_before_species_checkbox.setChecked(
            bool(self.config.get("enable_image_clean_before_species", False))
        )
        self.image_clean_before_species_checkbox.setToolTip(
            "勾选后，主流程与「单独裁切并识别」按逐张大图的流水线处理：\n"
            "切出每只鸟 → 只去除鸟体模糊的切割图 → 立即识别鸟种并归档。\n"
            "此模式不做跨大图去重（去重需等全部切割完成，会阻塞流水线）；"
            "不会删除 Screened_images 里的大图。"
        )
        species_layout.addRow("", self.image_clean_before_species_checkbox)

        self.image_clean_blurry_checkbox = QCheckBox("去除鸟体模糊的图")
        self.image_clean_blurry_checkbox.setChecked(
            bool(self.config.get("image_clean_remove_blurry", True))
        )
        species_layout.addRow("", self.image_clean_blurry_checkbox)

        clean_blur_row = QHBoxLayout()
        self.image_clean_clarity_slider = QSlider(Qt.Horizontal)
        self.image_clean_clarity_slider.setRange(0, 100)
        self.image_clean_clarity_slider.setValue(
            int(self.config.get("image_clean_min_clarity", 35))
        )
        self.image_clean_clarity_slider.setToolTip(
            "最低清晰度（0~100）。数值越大越严格，删除的模糊图越多。\n"
            "在鸟体分割区域内计分（长边缩放到 640）。\n"
            "抑噪后结合边缘峰度，减轻高 ISO 噪点与运动模糊把糊图打高。\n"
            "多鸟时取最靠近画面中央的个体。推荐 25~45。"
        )
        self.image_clean_clarity_label = QLabel(
            f"{self.image_clean_clarity_slider.value()}"
        )
        self.image_clean_clarity_label.setMinimumWidth(28)
        self.image_clean_clarity_slider.valueChanged.connect(
            lambda v: self.image_clean_clarity_label.setText(str(v))
        )
        clean_blur_row.addWidget(self.image_clean_clarity_slider, 1)
        clean_blur_row.addWidget(self.image_clean_clarity_label)
        species_layout.addRow("模糊阈值:", clean_blur_row)
        self.image_clean_blurry_checkbox.toggled.connect(
            self.image_clean_clarity_slider.setEnabled
        )
        self.image_clean_clarity_slider.setEnabled(
            self.image_clean_blurry_checkbox.isChecked()
        )

        self.image_clean_dedupe_checkbox = QCheckBox("去除高度重复的鸟图")
        self.image_clean_dedupe_checkbox.setChecked(
            bool(self.config.get("image_clean_dedupe", True))
        )
        self.image_clean_dedupe_checkbox.setToolTip(
            "同一文件夹内按感知哈希去重，保留更清晰的一张。\n"
            "仅用于独立目录清洗；「切割后、识别前清洗」为逐图流水线，不做去重。"
        )
        species_layout.addRow("", self.image_clean_dedupe_checkbox)

        clean_dup_row = QHBoxLayout()
        self.image_clean_dup_slider = QSlider(Qt.Horizontal)
        self.image_clean_dup_slider.setRange(50, 100)
        self.image_clean_dup_slider.setValue(
            int(self.config.get("image_clean_dup_similarity", 92))
        )
        self.image_clean_dup_slider.setToolTip(
            "重复相似度（50~100%）。越高越严格，删除的近似重复图越多。\n"
            "推荐 88~96。"
        )
        self.image_clean_dup_label = QLabel(
            f"{self.image_clean_dup_slider.value()}%"
        )
        self.image_clean_dup_label.setMinimumWidth(36)
        self.image_clean_dup_slider.valueChanged.connect(
            lambda v: self.image_clean_dup_label.setText(f"{v}%")
        )
        clean_dup_row.addWidget(self.image_clean_dup_slider, 1)
        clean_dup_row.addWidget(self.image_clean_dup_label)
        species_layout.addRow("去重阈值:", clean_dup_row)
        self.image_clean_dedupe_checkbox.toggled.connect(
            self.image_clean_dup_slider.setEnabled
        )
        self.image_clean_dup_slider.setEnabled(
            self.image_clean_dedupe_checkbox.isChecked()
        )

        clean_folder_row = QHBoxLayout()
        self.image_clean_folder_input = QLineEdit()
        self.image_clean_folder_input.setText(
            self.config.get("image_clean_folder", "")
        )
        self.image_clean_folder_input.setPlaceholderText(
            "留空则使用分类归档目录（crop / classification）"
        )
        clean_folder_btn = QPushButton("浏览...")
        clean_folder_btn.clicked.connect(
            lambda: self._select_folder("image_clean_folder")
        )
        clean_folder_row.addWidget(self.image_clean_folder_input, 1)
        clean_folder_row.addWidget(clean_folder_btn)
        species_layout.addRow("清洗目录:", clean_folder_row)

        self.image_clean_run_btn = QPushButton("清洗选定目录")
        self.image_clean_run_btn.setToolTip(
            "立即清洗上方目录（默认分类归档目录），按勾选项删除"
            "未检出鸟体 / 模糊 / 高度重复图片。不运行完整主流程。"
        )
        self.image_clean_run_btn.clicked.connect(self._run_image_clean_batch)
        species_layout.addRow("", self.image_clean_run_btn)

        species_group.setLayout(species_layout)
        layout.addWidget(species_card)

        # ═════ 水印生成（可收起；主流程勾选在标题栏）═════
        self.enable_watermark_checkbox = QCheckBox("加入主流程")
        self.enable_watermark_checkbox.setChecked(
            self.config.get("enable_watermark_generation", False)
        )
        self.enable_watermark_checkbox.setToolTip(
            "勾选后，「开始处理」流程末尾自动生成水印。\n"
            "与卡片内「预览」「单独批量水印生成」无关。"
        )
        self._style_flow_header_checkbox(self.enable_watermark_checkbox)

        wm_card, wm_group = self._create_collapsible_card(
            "水印",
            "watermark",
            header_widgets=[self.enable_watermark_checkbox],
        )
        wm_layout = QFormLayout()
        wm_layout.setSpacing(8)
        wm_layout.setContentsMargins(12, 10, 12, 12)

        wm_in_row = QHBoxLayout()
        self.wm_input_folder_input = QLineEdit()
        self.wm_input_folder_input.setText(self.config.get("watermark_input_folder", ""))
        self.wm_input_folder_input.setPlaceholderText("可选：指定输入目录（支持多级子目录）")
        wm_in_btn = QPushButton("浏览...")
        wm_in_btn.clicked.connect(lambda: self._select_folder("watermark_input_folder"))
        wm_in_row.addWidget(self.wm_input_folder_input, 1)
        wm_in_row.addWidget(wm_in_btn)
        wm_layout.addRow("指定相片文件夹:", wm_in_row)

        wm_out_row = QHBoxLayout()
        self.wm_output_folder_input = QLineEdit()
        self.wm_output_folder_input.setText(
            self.config.get("watermark_output_folder", "./watermarked")
        )
        wm_out_btn = QPushButton("浏览...")
        wm_out_btn.clicked.connect(lambda: self._select_folder("watermark_output_folder"))
        wm_out_row.addWidget(self.wm_output_folder_input, 1)
        wm_out_row.addWidget(wm_out_btn)
        wm_layout.addRow("水印输出文件夹:", wm_out_row)

        wm_logo_row = QHBoxLayout()
        self.wm_logo_input = QLineEdit()
        self.wm_logo_input.setText(self.config.get("wm_logo_path", ""))
        self.wm_logo_input.setPlaceholderText("可选：签名 logo 图片路径（png/jpg）")
        wm_logo_btn = QPushButton("选择文件...")
        wm_logo_btn.clicked.connect(self._select_wm_logo_file)
        wm_logo_row.addWidget(self.wm_logo_input, 1)
        wm_logo_row.addWidget(wm_logo_btn)
        wm_layout.addRow("签名 Logo:", wm_logo_row)

        self.wm_logo_width_ratio_input = QDoubleSpinBox()
        self.wm_logo_width_ratio_input.setRange(0.05, 0.80)
        self.wm_logo_width_ratio_input.setSingleStep(0.01)
        self.wm_logo_width_ratio_input.setDecimals(2)
        self.wm_logo_width_ratio_input.setValue(
            float(self.config.get("wm_logo_width_ratio", 0.30))
        )
        self.wm_logo_width_ratio_input.setSuffix(" × 长边")
        self.wm_logo_width_ratio_input.setToolTip(
            "Logo 宽度占图片长边的比例：横图按宽度，竖图按高度，避免竖图签名过小。默认 0.30（30%）。"
        )
        wm_layout.addRow("Logo 宽度占比:", self.wm_logo_width_ratio_input)

        self.wm_style_combo = QComboBox()
        self.wm_style_combo.addItem("外框 + 底栏文字 + 图内签名", "frame")
        self.wm_style_combo.addItem("无外框 · 图内签名 + 竖线标签", "inline")
        _ws = str(self.config.get("wm_watermark_style", "frame") or "frame")
        self.wm_style_combo.setCurrentIndex(1 if _ws == "inline" else 0)
        self.wm_style_combo.setToolTip(
            "外框模式：白边灰线 + 底部栏（物种/地点/日期 | 相机）+ 图底中间签名。\n"
            "无外框模式：不扩画布；图内中下方为「签名 | 竖线 | 两行标签」"
            "（上：物种；下：GPS 城市 + 人工地点），颜色与签名剪影一致。"
        )
        wm_layout.addRow("水印布局:", self.wm_style_combo)

        self.wm_location_checkbox = QCheckBox("显示地理位置")
        self.wm_location_checkbox.setChecked(self.config.get("wm_enable_location", True))
        wm_layout.addRow("", self.wm_location_checkbox)

        self.wm_use_gps_city_checkbox = QCheckBox("优先使用图片 GPS 自动定位城市")
        self.wm_use_gps_city_checkbox.setChecked(self.config.get("wm_use_gps_city", True))
        wm_layout.addRow("", self.wm_use_gps_city_checkbox)

        self.wm_location_text_input = QLineEdit()
        self.wm_location_text_input.setText(self.config.get("wm_location_text", ""))
        self.wm_location_text_input.setPlaceholderText("人工输入地点（填入后优先使用）")
        wm_layout.addRow("人工地点:", self.wm_location_text_input)

        self.wm_date_checkbox = QCheckBox("显示拍照日期")
        self.wm_date_checkbox.setChecked(self.config.get("wm_enable_date", True))
        self.wm_date_checkbox.setToolTip("单张水印可写 EXIF 拍摄日期。拼图时各张时间不一定相同，此项不生效。")
        wm_layout.addRow("", self.wm_date_checkbox)

        self.wm_species_checkbox = QCheckBox("显示物种名")
        self.wm_species_checkbox.setChecked(self.config.get("wm_enable_species", True))
        self.wm_species_checkbox.setToolTip(
            "指定相片文件夹时：使用图片所在目录名作为物种名；\n"
            "未指定时：使用归档 ROI 图片目录名。"
        )
        wm_layout.addRow("", self.wm_species_checkbox)

        self.wm_camera_checkbox = QCheckBox("显示相机参数")
        self.wm_camera_checkbox.setChecked(self.config.get("wm_enable_camera", True))
        self.wm_camera_checkbox.setToolTip("单张水印可写相机参数。拼图时各张参数不一定相同，此项不生效。")
        wm_layout.addRow("", self.wm_camera_checkbox)

        self.wm_random_per_species_checkbox = QCheckBox(
            "每物种目录抽若干张（不勾选则全部生成）"
        )
        self.wm_random_per_species_checkbox.setChecked(
            bool(self.config.get("wm_random_per_species", False))
        )
        self.wm_random_per_species_checkbox.setToolTip(
            "按图片所在父目录（通常为物种文件夹）分组，每组抽取指定张数生成水印。\n"
            "不拼图时：不选文件名带 all 的合集图；一半按像素面积从大到小取，剩下一半随机。\n"
            "拼图时：不按大图排序，同一张拼图里画面相差大的优先；可另选「其中一张用群体图」。\n"
            "未勾选时对目录内全部图片生成水印。主流程与「单独批量水印生成」均生效。"
        )
        wm_layout.addRow("", self.wm_random_per_species_checkbox)

        self.wm_random_per_species_count = QSpinBox()
        self.wm_random_per_species_count.setRange(1, 999)
        self.wm_random_per_species_count.setValue(
            max(1, int(self.config.get("wm_random_per_species_count", 3)))
        )
        self.wm_random_per_species_count.setSuffix(" 张/物种目录")
        self.wm_random_per_species_count.setToolTip(
            "每个物种目录最多抽取的张数（不跑鸟检）。\n"
            "不拼图：一半按像素面积、一半随机，不含合集图。\n"
            "拼图：按画面差异抽格；勾选群体图时每张多联图最多一张 all。目录内不足该数时全部保留。"
        )
        wm_layout.addRow("抽样张数:", self.wm_random_per_species_count)
        self.wm_random_per_species_count.setEnabled(
            self.wm_random_per_species_checkbox.isChecked()
        )

        self.wm_collage_combo = QComboBox()
        self.wm_collage_combo.addItem("不拼图", "off")
        self.wm_collage_combo.addItem("2拼 · 左右", "2h")
        self.wm_collage_combo.addItem("2拼 · 上下", "2v")
        self.wm_collage_combo.addItem("3拼 · 左右", "3h")
        self.wm_collage_combo.addItem("3拼 · 上下", "3v")
        self.wm_collage_combo.addItem("3拼 · 上二下一", "3t")
        self.wm_collage_combo.addItem("4拼", "4")
        self.wm_collage_combo.addItem("5拼 · 上二中一下二", "5")
        self.wm_collage_combo.addItem("6拼 · 上中下各二", "6")
        self.wm_collage_combo.addItem("9拼 · 上中下各三", "9")
        self.wm_collage_combo.addItem("24拼 · 每行四张", "24")
        _wm_col = str(self.config.get("wm_collage_mode", "off") or "off")
        _wm_coli = self.wm_collage_combo.findData(_wm_col)
        self.wm_collage_combo.setCurrentIndex(_wm_coli if _wm_coli >= 0 else 0)
        self.wm_collage_combo.setToolTip(
            "拼图一律竖版 4:3、长边 4K（2880×3840），小图裁切填格，每格有细白边。\n"
            "需要上下裁时，以画面从上往下 2/5 处为中心，避免鸟头被切掉；左右裁仍水平居中。\n"
            "外框上、左、右白边为单张水印的 1/4，底栏高度不变。\n"
            "水印自动用外框模式。5/6/9 拼同行宽度不等；24 拼每行四张且等宽。\n"
            "默认按物种分开拼（不同物种不进同一张）。勾选「多物种合拼」后改为每个物种一张、合进同一张。\n"
            "单物种拼图仍先分竖图池 / 横图池。拼图不写拍照日期和相机参数。\n"
            "同一张拼图内按画面差异优先（颜色与构图相差大的放在一起），不按大图排序。\n"
            "「其中一张用群体图」只用于单物种拼图。\n"
            "张数不够格子数时循环补齐；多于格子数时分多张输出。"
        )
        wm_layout.addRow("拼图:", self.wm_collage_combo)

        self.wm_collage_one_all_checkbox = QCheckBox("其中一张用群体图（all）")
        self.wm_collage_one_all_checkbox.setChecked(
            bool(self.config.get("wm_collage_allow_one_all", False))
        )
        self.wm_collage_one_all_checkbox.setToolTip(
            "仅在拼图时生效。每张多联图留一格给文件名带 all 的群体图，\n"
            "其余格子从单只图里按画面差异选取。群体图按横/竖分池，不与相反方向硬拼。\n"
            "没有群体图时，仍全部使用单只图。"
        )
        self.wm_collage_combo.currentIndexChanged.connect(
            self._sync_wm_collage_option_state
        )
        wm_layout.addRow("", self.wm_collage_one_all_checkbox)

        self.wm_collage_multi_checkbox = QCheckBox("多物种合拼（每物种一张）")
        self.wm_collage_multi_checkbox.setChecked(
            bool(self.config.get("wm_collage_multi_species", False))
        )
        self.wm_collage_multi_checkbox.setToolTip(
            "目录里有多个物种子文件夹时，把不同物种拼进同一张图，每个物种选一张代表图。\n"
            "物种名写在对应小图底部居中；外框只保留签名和地点。\n"
            "与「其中一张用群体图」「每物种抽样」分开：勾选合拼后这两项暂停，取消后恢复。"
        )
        self.wm_collage_multi_checkbox.toggled.connect(
            self._sync_wm_collage_option_state
        )
        self.wm_random_per_species_checkbox.toggled.connect(
            self._sync_wm_collage_option_state
        )
        self._sync_wm_collage_option_state()
        wm_layout.addRow("", self.wm_collage_multi_checkbox)

        # 自动曝光（水印前；基于鸟体测光，避免剪影）
        self.wm_ai_exposure_checkbox = QCheckBox("水印前自动曝光")
        self.wm_ai_exposure_checkbox.setChecked(
            self.config.get("wm_enable_ai_exposure", False)
        )
        self.wm_ai_exposure_checkbox.setToolTip(
            "基于鸟体检测测光，自动调整曝光避免剪影。\n流水线顺序：自动曝光 → AI 降噪 → AI 锐化。"
        )
        wm_layout.addRow("", self.wm_ai_exposure_checkbox)

        wm_ai_ex_row = QHBoxLayout()
        self.wm_ai_exposure_slider = QSlider(Qt.Horizontal)
        self.wm_ai_exposure_slider.setRange(0, 100)
        self.wm_ai_exposure_slider.setSingleStep(5)
        self.wm_ai_exposure_slider.setValue(
            int(float(self.config.get("wm_ai_exposure_strength", 1.0)) * 100)
        )
        self.wm_ai_exposure_value_label = QLabel(
            f"{self.wm_ai_exposure_slider.value() / 100:.2f}"
        )
        self.wm_ai_exposure_value_label.setMinimumWidth(34)
        self.wm_ai_exposure_slider.valueChanged.connect(
            lambda v: self.wm_ai_exposure_value_label.setText(f"{v / 100:.2f}")
        )
        self.wm_ai_exposure_slider.setToolTip("0=原图，1=完全调整；推荐 0.5~1.0。")
        wm_ai_ex_row.addWidget(self.wm_ai_exposure_slider, 1)
        wm_ai_ex_row.addWidget(self.wm_ai_exposure_value_label)
        wm_layout.addRow("曝光强度:", wm_ai_ex_row)

        # AI 降噪（水印前；Real-ESRGAN 或 NAFNet 可选）
        self.wm_ai_denoise_checkbox = QCheckBox("水印前 AI 降噪")
        self.wm_ai_denoise_checkbox.setChecked(
            self.config.get("wm_enable_ai_denoise", False)
        )
        wm_layout.addRow("", self.wm_ai_denoise_checkbox)

        self.wm_ai_denoise_model_combo = QComboBox()
        self.wm_ai_denoise_model_combo.addItem("Real-ESRGAN", "realesrgan")
        self.wm_ai_denoise_model_combo.addItem("NAFNet", "nafnet")
        _wm_dm = str(self.config.get("wm_ai_denoise_model", "realesrgan") or "realesrgan")
        _wm_di = self.wm_ai_denoise_model_combo.findData(_wm_dm)
        self.wm_ai_denoise_model_combo.setCurrentIndex(_wm_di if _wm_di >= 0 else 0)
        wm_layout.addRow("降噪模型:", self.wm_ai_denoise_model_combo)

        wm_ai_dn_row = QHBoxLayout()
        self.wm_ai_denoise_slider = QSlider(Qt.Horizontal)
        self.wm_ai_denoise_slider.setRange(0, 100)
        self.wm_ai_denoise_slider.setSingleStep(5)
        self.wm_ai_denoise_slider.setValue(
            int(float(self.config.get("wm_ai_denoise_strength", 0.5)) * 100)
        )
        self.wm_ai_denoise_value_label = QLabel(
            f"{self.wm_ai_denoise_slider.value() / 100:.2f}"
        )
        self.wm_ai_denoise_value_label.setMinimumWidth(34)
        self.wm_ai_denoise_slider.valueChanged.connect(
            lambda v: self.wm_ai_denoise_value_label.setText(f"{v / 100:.2f}")
        )
        wm_ai_dn_row.addWidget(self.wm_ai_denoise_slider, 1)
        wm_ai_dn_row.addWidget(self.wm_ai_denoise_value_label)
        wm_layout.addRow("降噪强度:", wm_ai_dn_row)

        # AI 锐化（OmniSR；仅锐化不放大）
        self.wm_ai_sharpen_checkbox = QCheckBox("水印前 AI 锐化")
        self.wm_ai_sharpen_checkbox.setChecked(
            self.config.get("wm_enable_ai_sharpen", False)
        )
        wm_layout.addRow("", self.wm_ai_sharpen_checkbox)

        wm_ai_sh_row = QHBoxLayout()
        self.wm_ai_sharpen_slider = QSlider(Qt.Horizontal)
        self.wm_ai_sharpen_slider.setRange(0, 100)
        self.wm_ai_sharpen_slider.setSingleStep(5)
        self.wm_ai_sharpen_slider.setValue(
            int(float(self.config.get("wm_ai_sharpen_strength", 0.5)) * 100)
        )
        self.wm_ai_sharpen_value_label = QLabel(
            f"{self.wm_ai_sharpen_slider.value() / 100:.2f}"
        )
        self.wm_ai_sharpen_value_label.setMinimumWidth(34)
        self.wm_ai_sharpen_slider.valueChanged.connect(
            lambda v: self.wm_ai_sharpen_value_label.setText(f"{v / 100:.2f}")
        )
        self.wm_ai_sharpen_slider.setToolTip("0=原图，1=完全锐化；推荐 0.3~0.5。")
        wm_ai_sh_row.addWidget(self.wm_ai_sharpen_slider, 1)
        wm_ai_sh_row.addWidget(self.wm_ai_sharpen_value_label)
        wm_layout.addRow("锐化强度:", wm_ai_sh_row)

        # 降噪未启用时禁用降噪模型与强度控件
        self.wm_ai_denoise_checkbox.toggled.connect(
            self._update_wm_ai_denoise_enabled
        )
        self._update_wm_ai_denoise_enabled()
        # 锐化未启用时禁用锐化强度滑块
        self.wm_ai_sharpen_checkbox.toggled.connect(
            self.wm_ai_sharpen_slider.setEnabled
        )
        self.wm_ai_sharpen_slider.setEnabled(
            self.wm_ai_sharpen_checkbox.isChecked()
        )
        # 自动曝光未启用时禁用曝光强度滑块
        self.wm_ai_exposure_checkbox.toggled.connect(
            self.wm_ai_exposure_slider.setEnabled
        )
        self.wm_ai_exposure_slider.setEnabled(
            self.wm_ai_exposure_checkbox.isChecked()
        )

        wm_preview_row = QHBoxLayout()
        wm_preview_btn = QPushButton("预览一张效果")
        wm_preview_btn.clicked.connect(self._preview_watermark_one)
        wm_preview_row.addWidget(wm_preview_btn)
        self.wm_run_btn = QPushButton("单独批量水印生成")
        self.wm_run_btn.setToolTip(
            "仅在本卡片内批量生成水印，不运行「开始处理」主流程；"
            "与上方「主流程自动水印」无关。\n"
            "保存接近无损：JPEG 为 quality=100、4:4:4 色度；PNG/TIFF 源输出 PNG。"
        )
        self.wm_run_btn.clicked.connect(self._run_watermark_batch)
        wm_preview_row.addWidget(self.wm_run_btn)
        wm_burst_btn = QPushButton("动图生成")
        wm_burst_btn.setToolTip(
            "将连拍合成为 WebP 动图或 MP4 视频（白平衡、按裁剪框自动曝光、定点/跟踪裁剪），"
            "后续帧用鸟体检测 + 卡尔曼跟踪标定点；帧率按每秒几张设置（默认 2）。"
            "图片列表与定位自动保存在相片目录的项目文件中；不支持动图 WebP 的 App 可选用 MP4。"
            "也可把 MP4 抽帧转成 WebP 动图，并设置倍速。"
        )
        wm_burst_btn.clicked.connect(self._open_burst_webp_dialog)
        wm_preview_row.addWidget(wm_burst_btn)
        wm_video_stab_btn = QPushButton("视频裁剪")
        wm_video_stab_btn.setToolTip(
            "视频裁剪与稳定：支持 OpenCV VideoStab 和 MTools AI 算法，"
            "可设置时间范围和空间裁剪区域，消除手持拍摄抖动。"
        )
        wm_video_stab_btn.clicked.connect(self._open_video_stabilize_dialog)
        wm_preview_row.addWidget(wm_video_stab_btn)
        self.wm_full_collage_btn = QPushButton("全拼图")
        self.wm_full_collage_btn.setToolTip(
            "不加入主流程。每个物种选像素面积最大的一张单只图，按观鸟记录的分类顺序（目、科、种）排列。\n"
            "拼成一张竖版 4:3、4K 大图。小图各行等高、同行宽度不等。\n"
            "上方 1/4 为标题栏：指定底图，左侧写地点、时间和观鸟时长，右侧为大号数字加小号「种鸟」。"
        )
        self.wm_full_collage_btn.clicked.connect(self._open_full_collage_dialog)
        wm_preview_row.addWidget(self.wm_full_collage_btn)
        wm_preview_row.addStretch(1)
        wm_layout.addRow("", wm_preview_row)

        wm_group.setLayout(wm_layout)
        layout.addWidget(wm_card)

        # ═════ 轨迹图生成（可收起，默认收起；主流程勾选在标题栏）═════
        self.enable_track_map_auto_checkbox = QCheckBox("加入主流程")
        self.enable_track_map_auto_checkbox.setChecked(
            self.config.get("enable_track_map_auto", False)
        )
        self.enable_track_map_auto_checkbox.setToolTip(
            "勾选后，「开始处理」在物种归档后生成轨迹 PNG 至 reports。\n"
            "与下方「预览」「单独生成」无关。"
        )
        self._style_flow_header_checkbox(self.enable_track_map_auto_checkbox)

        track_card, track_group = self._create_collapsible_card(
            "轨迹图",
            "track_map",
            expanded=False,
            header_widgets=[self.enable_track_map_auto_checkbox],
        )
        track_layout = QFormLayout()
        track_layout.setSpacing(8)
        track_layout.setContentsMargins(12, 10, 12, 12)

        track_hint = QLabel(
            "从分类归档生成行迹与物种分布 PNG（4K 竖屏 2160×3840，需高德 Key）。"
            "图内标题地点优先使用「水印生成 → 人工地点」。"
        )
        track_hint.setWordWrap(True)
        track_hint.setStyleSheet("color: #525252; font-size: 12px;")
        track_layout.addRow(track_hint)

        # 常见种清单放在卡片最上方，展开「轨迹图」即可看到（避免长表单底部被忽略）。
        common_row = QHBoxLayout()
        self.track_map_hide_common_checkbox = QCheckBox("不显示常见种鸟图")
        self.track_map_hide_common_checkbox.setToolTip(
            "勾选：清单内鸟种不显示地图/海拔鸟图，但仍计入种数；\n"
            "取消勾选：清单内鸟种照常显示鸟图（清单保留，方便下次再开）。"
        )
        self.track_map_hide_common_checkbox.setChecked(
            bool(self.config.get("track_map_hide_common_species", True))
        )
        common_row.addWidget(self.track_map_hide_common_checkbox)
        self.track_map_common_species_btn = QPushButton("编辑常见种清单…")
        self.track_map_common_species_btn.setToolTip(
            "编辑清单内容；每行一个中文名，保存后重新生成轨迹图生效。"
        )
        self.track_map_common_species_btn.clicked.connect(
            self._open_track_map_common_species
        )
        common_row.addWidget(self.track_map_common_species_btn)
        common_row.addStretch(1)
        track_layout.addRow("常见种:", common_row)

        self.track_map_use_gpx_checkbox = QCheckBox("使用 GPX 轨迹（未选则仅用照片 EXIF GPS）")
        self.track_map_use_gpx_checkbox.setChecked(
            self.config.get("track_map_use_gpx", True)
        )
        self.track_map_use_gpx_checkbox.stateChanged.connect(
            self._on_track_map_use_gpx_changed
        )
        track_layout.addRow("", self.track_map_use_gpx_checkbox)

        self.track_map_use_exif_checkbox = QCheckBox("使用照片 EXIF 中的 GPS")
        self.track_map_use_exif_checkbox.setChecked(
            self.config.get("track_map_use_exif", True)
        )
        self.track_map_use_exif_checkbox.setToolTip(
            "不使用 GPX 时：从鸟图 EXIF 读取 GPS 绘制标记。\n"
            "使用 GPX 时：照片时间不在 GPX 范围内或无拍摄时间的照片，\n"
            "若带有 EXIF GPS 且落在地图范围内，则一并补充标注。"
        )
        track_layout.addRow("", self.track_map_use_exif_checkbox)
        self._on_track_map_use_gpx_changed(
            Qt.Checked if self.track_map_use_gpx_checkbox.isChecked() else Qt.Unchecked
        )

        self.track_map_source_combo = QComboBox()
        self.track_map_source_combo.addItem("分类归档（物种目录）", "classification")
        self.track_map_source_combo.addItem("Screened_images 筛选图", "screened")
        _tsrc = self.config.get("track_map_photo_source", "classification")
        _tsi = self.track_map_source_combo.findData(_tsrc)
        self.track_map_source_combo.setCurrentIndex(_tsi if _tsi >= 0 else 0)
        track_layout.addRow("鸟图来源:", self.track_map_source_combo)

        track_map_folder_row = QHBoxLayout()
        self.track_map_folder_override_input = QLineEdit()
        self.track_map_folder_override_input.setPlaceholderText(
            "留空则使用上方来源的自动路径；可浏览指定其它目录"
        )
        self.track_map_folder_override_input.setText(
            self.config.get("track_map_photo_folder_override", "")
        )
        track_map_folder_btn = QPushButton("浏览…")
        track_map_folder_btn.clicked.connect(
            self._select_track_map_photo_folder_override
        )
        track_map_folder_row.addWidget(self.track_map_folder_override_input, 1)
        track_map_folder_row.addWidget(track_map_folder_btn)
        track_layout.addRow("鸟图目录:", track_map_folder_row)

        self.track_map_photo_path_label = QLabel("")
        self.track_map_photo_path_label.setWordWrap(True)
        self.track_map_photo_path_label.setMinimumWidth(0)
        self.track_map_photo_path_label.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.track_map_photo_path_label.setStyleSheet("color: #525252; font-size: 12px;")
        track_layout.addRow("当前使用:", self.track_map_photo_path_label)

        self.track_map_source_combo.currentIndexChanged.connect(
            lambda _i: self._refresh_track_map_path_ui()
        )
        self.track_map_folder_override_input.textChanged.connect(
            lambda _t: self._refresh_track_map_path_ui()
        )

        self.track_map_radius_input = QDoubleSpinBox()
        self.track_map_radius_input.setRange(0.01, 100.0)
        self.track_map_radius_input.setDecimals(2)
        self.track_map_radius_input.setSingleStep(0.1)
        self.track_map_radius_input.setSuffix(" km")
        self.track_map_radius_input.setValue(
            float(self.config.get("track_map_radius_km", 1.0))
        )
        self.track_map_radius_input.setToolTip(
            "同物种在此半径内只保留一张代表图（先出现的优先）"
        )
        track_layout.addRow("物种去重半径:", self.track_map_radius_input)

        self.track_map_basemap_combo = QComboBox()
        try:
            from gpx_track.amap_basemap import (
                BASEMAP_STYLE_CHOICES,
                normalize_basemap_style,
            )
            for _sid, _slabel in BASEMAP_STYLE_CHOICES:
                self.track_map_basemap_combo.addItem(f"高德·{_slabel}", _sid)
        except Exception:
            self.track_map_basemap_combo.addItem("高德·标准（默认）", "normal")
            self.track_map_basemap_combo.addItem("高德·无路网卫星", "satellite")
            self.track_map_basemap_combo.addItem("高德·有路网卫星", "satellite_roads")

            def normalize_basemap_style(s):  # type: ignore
                return s or "normal"

        _bm = normalize_basemap_style(
            self.config.get("track_map_basemap_style", "normal")
        )
        _bmi = self.track_map_basemap_combo.findData(_bm)
        self.track_map_basemap_combo.setCurrentIndex(_bmi if _bmi >= 0 else 0)
        self.track_map_basemap_combo.setToolTip(
            "轨迹图底图使用高德地图瓦片（与「地理位置」中 amap_api_config.json 的 api_key 相同）。\n"
            "可选官方主题风格（标准/幻影黑/月光银等）及无路网/有路网卫星影像。\n"
            "生成时需联网；未配置 Key 或加载失败时退回经纬度网格。"
        )
        track_layout.addRow("底图风格:", self.track_map_basemap_combo)

        self.track_map_elevation_checkbox = QCheckBox("同时生成海拔-距离剖面图")
        self.track_map_elevation_checkbox.setChecked(
            self.config.get("track_map_include_elevation", True)
        )
        track_layout.addRow("", self.track_map_elevation_checkbox)

        self.track_map_adaptive_rotate_checkbox = QCheckBox("底图自适应旋转")
        self.track_map_adaptive_rotate_checkbox.setChecked(
            bool(self.config.get("track_map_adaptive_rotate", False))
        )
        self.track_map_adaptive_rotate_checkbox.setToolTip(
            "勾选后，当轨迹东西跨度大于南北时，把底图逆时针转 90°（东朝上、北在左），"
            "让轨迹沿竖屏长边展开，减少上下大片空白。\n"
            "高德瓦片本身没有指北针；标题对侧会画方向十字（未旋转时北朝上）。"
        )
        track_layout.addRow("", self.track_map_adaptive_rotate_checkbox)

        self.track_map_show_places_checkbox = QCheckBox("显示关键地点")
        self.track_map_show_places_checkbox.setChecked(
            self.config.get("track_map_show_key_places", False)
        )
        self.track_map_show_places_checkbox.setToolTip(
            "勾选后按输入地名查询经纬度并标注在地图上。\n"
            "按当前地图所在城市/区域检索，避免重名查到外地。\n"
            "多个地点用逗号、顿号或分号分隔；也可直接填「纬度,经度」。\n"
            "地点为蓝色菱形+斜体字，区别于鸟名；地名可左右重叠、上下错开。"
        )
        track_layout.addRow("", self.track_map_show_places_checkbox)
        self.track_map_key_places_input = QLineEdit()
        self.track_map_key_places_input.setPlaceholderText(
            "多个地点用逗号、顿号或分号分隔，如：竹屿湖，观景台、东坪山"
        )
        self.track_map_key_places_input.setText(
            self.config.get("track_map_key_places", "")
        )
        self.track_map_key_places_input.setEnabled(
            self.track_map_show_places_checkbox.isChecked()
        )
        self.track_map_show_places_checkbox.toggled.connect(
            self.track_map_key_places_input.setEnabled
        )
        track_layout.addRow("关键地点:", self.track_map_key_places_input)

        track_btn_row = QHBoxLayout()
        self.track_preview_btn = QPushButton("预览轨迹图")
        self.track_preview_btn.clicked.connect(
            lambda: self._run_track_map_generation(preview=True)
        )
        self.track_save_btn = QPushButton("单独生成并保存 PNG")
        self.track_save_btn.clicked.connect(
            lambda: self._run_track_map_generation(preview=False)
        )
        track_btn_row.addWidget(self.track_preview_btn)
        track_btn_row.addWidget(self.track_save_btn)
        track_btn_row.addStretch(1)
        track_layout.addRow("", track_btn_row)

        track_group.setLayout(track_layout)
        layout.addWidget(track_card)
        self._refresh_track_map_path_ui()

        # ═════ 观鸟记录导出（可收起；主流程勾选在标题栏）═════
        self.enable_record_export_auto_checkbox = QCheckBox("加入主流程")
        self.enable_record_export_auto_checkbox.setChecked(
            self.config.get("enable_record_export_auto", False)
        )
        self.enable_record_export_auto_checkbox.setToolTip(
            "勾选后，主流程在物种归档后自动导出观鸟记录。"
        )
        self._style_flow_header_checkbox(self.enable_record_export_auto_checkbox)

        export_card, export_group = self._create_collapsible_card(
            "观鸟记录",
            "export",
            header_widgets=[self.enable_record_export_auto_checkbox],
        )
        export_layout = QFormLayout()
        export_layout.setSpacing(8)
        export_layout.setContentsMargins(12, 10, 12, 12)

        export_hint = QLabel(
            "从分类归档导出 eBird Checklist .csv 与中国观鸟记录中心鸟种导入 .xls。"
        )
        export_hint.setWordWrap(True)
        export_hint.setStyleSheet("color: #525252; font-size: 12px;")
        export_layout.addRow(export_hint)

        class_row = QHBoxLayout()
        self.record_export_class_input = QLineEdit()
        self.record_export_class_input.setPlaceholderText(
            "默认使用上方「分类归档」路径（完成物种识别后可用）"
        )
        class_btn = QPushButton("浏览...")
        class_btn.clicked.connect(
            lambda: self._select_folder_into("record_export_classification_folder")
        )
        class_row.addWidget(self.record_export_class_input, 1)
        class_row.addWidget(class_btn)
        export_layout.addRow("分类归档目录:", class_row)

        out_row = QHBoxLayout()
        self.record_export_out_input = QLineEdit()
        self.record_export_out_input.setPlaceholderText(
            "留空则导出到 <输出根>/reports/record_export"
        )
        out_btn = QPushButton("浏览...")
        out_btn.clicked.connect(
            lambda: self._select_folder_into("record_export_output_folder")
        )
        out_row.addWidget(self.record_export_out_input, 1)
        out_row.addWidget(out_btn)
        export_layout.addRow("导出目录:", out_row)

        self.record_export_ebird_checkbox = QCheckBox(
            "eBird Checklist Format（.csv）"
        )
        self.record_export_ebird_checkbox.setChecked(
            self.config.get("record_export_ebird", True)
        )
        self.record_export_ebird_checkbox.setToolTip(
            "按 ebird_checklist_format_template.xls 布局导出逗号分隔 .csv；"
            "每文件一个 checklist（列 C）。网站导入时选 Checklist Format。"
        )
        export_layout.addRow("", self.record_export_ebird_checkbox)

        self.record_export_birdreport_checkbox = QCheckBox(
            "中国观鸟记录中心（鸟种导入.xls，官方两列模版）"
        )
        self.record_export_birdreport_checkbox.setChecked(
            self.config.get("record_export_birdreport", True)
        )
        export_layout.addRow("", self.record_export_birdreport_checkbox)

        self.record_export_country_input = QLineEdit()
        self.record_export_country_input.setText(
            self.config.get("record_export_ebird_country", "CN")
        )
        self.record_export_country_input.setMaxLength(8)
        export_layout.addRow("eBird 国家代码:", self.record_export_country_input)

        self.record_export_state_input = QLineEdit()
        self.record_export_state_input.setText(
            self.config.get("record_export_ebird_state", "FJ")
        )
        self.record_export_state_input.setMaxLength(3)
        self.record_export_state_input.setPlaceholderText("1–3 字符，如 FJ")
        self.record_export_state_input.setToolTip(
            "eBird 省/州代码（不含国家前缀），如福建为 FJ；填 CN-FJ 导出时会自动转为 FJ。"
        )
        export_layout.addRow("eBird 省/州:", self.record_export_state_input)

        self._record_export_individual_time_minutes = float(
            self.config.get("record_export_time_minutes", 120.0) or 120.0
        )
        self._record_export_spatial_km = float(
            self.config.get("record_export_spatial_km", 0.1) or 0.1
        )
        self.record_export_count_individuals_checkbox = QCheckBox(
            "累计只数（计数）"
        )
        self.record_export_count_individuals_checkbox.setChecked(
            self.config.get("record_export_count_individuals", True)
        )
        self.record_export_count_individuals_checkbox.setToolTip(
            "勾选：按「设置」中的分窗时间与距离，将同一物种的连续拍摄视为同一批个体后累计只数；"
            "整次导出合并为一份 eBird/记录中心文件。\n"
            "取消：每个 checklist 内该物种只计 1（仅记录出现）。"
        )
        count_row = QHBoxLayout()
        count_row.addWidget(self.record_export_count_individuals_checkbox)
        count_row.addStretch(1)
        count_row.addWidget(
            self._make_action_link(
                "设置",
                self._open_record_export_count_settings_dialog,
            )
        )
        export_layout.addRow("计数:", count_row)

        portal_row = QHBoxLayout()
        portal_row.addWidget(
            self._make_external_link("ebird上传网页", EBIRD_IMPORT_URL)
        )
        portal_row.addSpacing(16)
        portal_row.addWidget(
            self._make_external_link("中国观鸟记录中心", CHINA_BIRD_RECORD_HOME_URL)
        )
        portal_row.addStretch(1)
        export_layout.addRow("", portal_row)

        export_btn_row = QHBoxLayout()
        self.record_export_btn = QPushButton("导出观鸟记录")
        self.record_export_btn.setToolTip("仅导出观鸟记录，不运行主流程。")
        self.record_export_btn.clicked.connect(self._run_record_export)
        export_btn_row.addWidget(self.record_export_btn)
        export_btn_row.addStretch(1)
        export_layout.addRow("", export_btn_row)

        export_group.setLayout(export_layout)
        layout.addWidget(export_card)
        self.crop_folder_input.textChanged.connect(
            lambda _t: self._refresh_record_export_classification_default()
        )
        self.output_root_input.textChanged.connect(
            lambda _t: self._refresh_record_export_classification_default()
        )
        
        # ═════ 操作按钮区 ═════
        btn_card, btn_group = self._create_card("操作")
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)
        btn_layout.setContentsMargins(12, 10, 12, 12)
        
        self.start_btn = QPushButton("开始处理")
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #1f6b45;
                color: #ffffff;
                font-weight: 600;
                padding: 4px 16px;
                border-radius: 8px;
                font-size: 10pt;
                border: none;
                min-height: 32px;
            }
            QPushButton:hover:enabled {
                background-color: #185538;
            }
            QPushButton:pressed:enabled {
                background-color: #144a30;
            }
            QPushButton:disabled {
                background-color: #ececee;
                color: #737373;
            }
        """)
        self.start_btn.clicked.connect(self.start_processing)
        btn_layout.addWidget(self.start_btn, 1)
        
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #ffffff;
                color: #b42318;
                font-weight: 500;
                padding: 4px 16px;
                border-radius: 8px;
                font-size: 10pt;
                border: 1px solid rgba(180, 35, 24, 0.35);
                min-height: 32px;
            }
            QPushButton:hover:enabled {
                background-color: #fef2f2;
            }
            QPushButton:pressed:enabled {
                background-color: #fee2e2;
            }
            QPushButton:disabled {
                background-color: #f4f4f5;
                color: #737373;
                border: 1px solid rgba(23, 23, 23, 0.08);
            }
        """)
        self.stop_btn.clicked.connect(self.stop_processing)
        btn_layout.addWidget(self.stop_btn, 1)
        
        btn_group.setLayout(btn_layout)
        layout.addWidget(btn_card)
        
        # 底部信息
        info_label = QLabel(
            "设好输出根目录后，每次只换图片文件夹。"
            "根目录留空时，仍用下面的手动路径"
        )
        info_label.setWordWrap(True)
        info_label.setMinimumWidth(0)
        info_label.setStyleSheet("color: #737373; font-size: 12px;")
        layout.addWidget(info_label)
        
        panel.setLayout(layout)
        self._harden_left_panel_layout(panel)
        scroll.setWidget(panel)
        return scroll

    def _harden_left_panel_layout(self, panel: QWidget) -> None:
        """下拉框不按最长项撑宽；路径说明可换行。不锁左栏视口宽度。"""
        for w in panel.findChildren(QComboBox):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(8)
        for w in panel.findChildren(QLabel):
            if w.wordWrap():
                w.setMinimumWidth(0)
    
    def _create_card(self, title: str) -> tuple:
        """创建卡片式分组框"""
        card = QWidget()
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        card.setObjectName("birdyCard")
        card.setStyleSheet("""
            QWidget#birdyCard {
                background-color: #ffffff;
                border: 1px solid rgba(23, 23, 23, 0.08);
                border-radius: 12px;
            }
        """)
        card_layout = QVBoxLayout()
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)
        
        # 卡片标题
        title_label = QLabel(title)
        title_label.setStyleSheet("""
            QLabel {
                background: transparent;
                color: #171717;
                font-weight: 600;
                font-size: 14px;
                padding: 12px 16px 8px 16px;
                border: none;
                border-bottom: 1px solid rgba(23, 23, 23, 0.06);
            }
        """)
        card_layout.addWidget(title_label)
        
        # 卡片内容容器
        content_widget = QWidget()
        content_widget.setStyleSheet("""
            QWidget {
                background-color: #FFFFFF;
            }
        """)
        card_layout.addWidget(content_widget)
        
        card.setLayout(card_layout)
        return card, content_widget

    @staticmethod
    def _section_arrow_text(expanded: bool) -> str:
        return "▾" if expanded else "▸"

    @staticmethod
    def _style_flow_header_checkbox(cb: QCheckBox) -> None:
        """标题栏主流程勾选：紧凑样式，悬停显示完整说明。"""
        cb.setStyleSheet(
            "QCheckBox { font-size: 12px; color: #525252; font-weight: 500; "
            "spacing: 8px; padding: 0 4px; background: transparent; }"
            "QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; }"
        )

    def _create_collapsible_card(
        self,
        title: str,
        section_id: str,
        expanded: Optional[bool] = None,
        header_widgets: Optional[List[QWidget]] = None,
    ) -> tuple:
        """
        可收起卡片：标题栏左侧 ▶/▼ + 标题，右侧可放主流程 QCheckBox（无需展开即可查看是否参与处理）。
        """
        if expanded is None:
            expanded = bool(
                self.config.get(f"ui_section_expanded_{section_id}", True)
            )

        outer = QWidget()
        outer.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        outer.setStyleSheet(
            "QWidget#collapsibleCard { background-color: #ffffff; "
            "border: 1px solid rgba(23, 23, 23, 0.08); border-radius: 12px; }"
        )
        outer.setObjectName("collapsibleCard")
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        header_bar = QWidget()
        header_bar.setStyleSheet(
            "background: transparent; border-bottom: 1px solid rgba(23, 23, 23, 0.06);"
        )
        header_hl = QHBoxLayout(header_bar)
        header_hl.setContentsMargins(8, 8, 12, 8)
        header_hl.setSpacing(8)

        toggle_btn = QPushButton(self._section_arrow_text(expanded))
        toggle_btn.setCheckable(True)
        toggle_btn.setChecked(expanded)
        toggle_btn.setFixedWidth(32)
        toggle_btn.setFlat(True)
        toggle_btn.setCursor(Qt.PointingHandCursor)
        toggle_btn.setStyleSheet(
            "QPushButton { border: none; font-size: 14px; font-weight: 500; "
            "background: transparent; color: #525252; min-height: 24px; padding: 0; }"
            "QPushButton:hover { background-color: #f4f4f5; border-radius: 4px; }"
        )

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            "font-weight: 600; font-size: 14px; color: #171717; background: transparent;"
        )
        title_lbl.setCursor(Qt.PointingHandCursor)

        header_hl.addWidget(toggle_btn, 0)
        header_hl.addWidget(title_lbl, 0)
        header_hl.addStretch(1)
        if header_widgets:
            sep = QLabel("|")
            sep.setStyleSheet("color: #d4d4d4; font-size: 12px; background: transparent;")
            header_hl.addWidget(sep, 0)
            for w in header_widgets:
                header_hl.addWidget(w, 0)

        body_shell = QWidget()
        body_shell.setStyleSheet("background-color: #FFFFFF;")
        body_shell.setVisible(expanded)
        body_layout = QVBoxLayout(body_shell)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        content_widget = QWidget()
        content_widget.setStyleSheet("background-color: #FFFFFF;")
        body_layout.addWidget(content_widget)

        def _on_toggle(checked: bool) -> None:
            body_shell.setVisible(checked)
            toggle_btn.setText(self._section_arrow_text(checked))
            self.config[f"ui_section_expanded_{section_id}"] = checked

        def _title_clicked(_event) -> None:
            toggle_btn.toggle()

        toggle_btn.toggled.connect(_on_toggle)
        title_lbl.mousePressEvent = _title_clicked  # type: ignore[method-assign]

        outer_layout.addWidget(header_bar)
        outer_layout.addWidget(body_shell)
        if not hasattr(self, "_collapsible_sections"):
            self._collapsible_sections = {}
        self._collapsible_sections[section_id] = (toggle_btn, title, body_shell)
        return outer, content_widget

    def _apply_collapsible_sections_from_config(self) -> None:
        sections = getattr(self, "_collapsible_sections", None)
        if not sections:
            return
        for sid, (toggle_btn, _title, body) in sections.items():
            expanded = bool(self.config.get(f"ui_section_expanded_{sid}", True))
            toggle_btn.blockSignals(True)
            toggle_btn.setChecked(expanded)
            toggle_btn.setText(self._section_arrow_text(expanded))
            body.setVisible(expanded)
            toggle_btn.blockSignals(False)

    def _gui_paths_snapshot(self) -> Dict[str, str]:
        return _config_paths_snapshot(
            output_root_folder=self.output_root_input.text().strip(),
            image_folder=self.image_folder_input.text().strip(),
            output_folder=self.output_folder_input.text().strip(),
            crop_output_folder=self.crop_folder_input.text().strip(),
        )

    def _refresh_track_map_path_ui(self) -> None:
        """刷新轨迹图鸟图来源下拉项文案（含实际路径）与「当前使用」提示。"""
        if not hasattr(self, "track_map_source_combo"):
            return
        cur = self.track_map_source_combo.currentData()
        self.track_map_source_combo.blockSignals(True)
        self.track_map_source_combo.clear()
        self.track_map_source_combo.addItem("分类归档（物种目录）", "classification")
        self.track_map_source_combo.addItem("Screened_images 筛选图", "screened")
        idx = self.track_map_source_combo.findData(cur or "classification")
        self.track_map_source_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.track_map_source_combo.blockSignals(False)

        effective = self._track_map_photo_folder()
        exists = os.path.isdir(effective)
        if hasattr(self, "track_map_photo_path_label"):
            if effective:
                status = "（目录存在）" if exists else "（目录不存在或为空路径）"
                self.track_map_photo_path_label.setText(
                    soft_break_long_text(f"{effective}\n{status}")
                )
            else:
                self.track_map_photo_path_label.setText(
                    "未解析到路径：请设置输出根目录与图片文件夹，或手动浏览指定鸟图目录。"
                )

    def _open_track_map_common_species(self) -> None:
        try:
            path = open_common_species_in_editor(
                self.config.get("track_map_common_species_file", "")
                or default_common_species_path()
            )
            self.config["track_map_common_species_file"] = str(path)
            self._sync_config_from_ui()
            self._save_config()
            self.add_log(f"已打开常见种清单：{path}\n修改保存后重新生成轨迹图即可生效。")
        except Exception as e:
            QMessageBox.warning(self, "无法打开清单", f"{e}")

    def _dialog_start_dir(self, key: str, *business_paths: Any, kind: str = "photo") -> str:
        """文件对话框起始目录：该入口上次位置 → 当前业务路径 → 常见目录。"""
        return resolve_start_dir(
            config_last_dir(self.config, key), *business_paths, kind=kind
        )

    def _remember_dialog_selection(self, key: str, selected_path: Any) -> str:
        directory = remember_selected_dir(self.config, key, selected_path)
        if directory:
            try:
                # 先同步当前界面，避免只写最近目录时把其他未保存选项回退成旧值。
                self._sync_config_from_ui()
                self._save_config()
            except Exception as e:
                print(f"保存文件对话框目录失败: {e}")
        return directory

    def _select_track_map_photo_folder_override(self) -> None:
        start = self._dialog_start_dir(
            "track_map_photo",
            self.track_map_folder_override_input.text().strip(),
            self._track_map_photo_folder(),
            self._gui_paths_snapshot().get("crop_output_folder", ""),
            self.image_folder_input.text().strip(),
            kind="photo",
        )
        folder = QFileDialog.getExistingDirectory(self, "选择鸟图目录", start)
        if not folder:
            return
        self.track_map_folder_override_input.setText(folder)
        self.config["track_map_photo_folder_override"] = folder
        self._remember_dialog_selection("track_map_photo", folder)
        self._refresh_track_map_path_ui()

    def _effective_classification_folder(self) -> str:
        """当前有效的分类归档路径（与主流程一致）。"""
        manual = self.record_export_class_input.text().strip()
        if manual:
            return manual
        return self._gui_paths_snapshot().get("crop_output_folder", "").strip()

    def _default_record_export_output_dir(self) -> str:
        paths = self._gui_paths_snapshot()
        _sync = {
            "record_export_output_folder": self.record_export_out_input.text().strip(),
            "output_root_folder": self.output_root_input.text().strip(),
            "reports_output_folder": paths.get("reports_output_folder", ""),
            "crop_output_folder": paths.get("crop_output_folder", ""),
        }
        return _record_export_dirs_from_config(_sync)[1]

    def _refresh_record_export_classification_default(self) -> None:
        """分类路径未手填时，随归档目录联动显示占位提示（不覆盖用户输入）。"""
        if self.record_export_class_input.text().strip():
            return
        crop = self._gui_paths_snapshot().get("crop_output_folder", "")
        if crop:
            self.record_export_class_input.setPlaceholderText(crop)

    def _select_folder_into(self, field_name: str) -> None:
        if field_name == "record_export_classification_folder":
            key = "record_export_classification"
            current = self.record_export_class_input.text().strip()
            business = (
                current,
                self._effective_classification_folder(),
                self._gui_paths_snapshot().get("crop_output_folder", ""),
                self.image_folder_input.text().strip(),
            )
            kind = "photo"
            title = "选择分类归档目录"
        else:
            key = "record_export_output"
            current = self.record_export_out_input.text().strip()
            business = (
                current,
                self._default_record_export_output_dir(),
                self._gui_paths_snapshot().get("reports_output_folder", ""),
                self.output_root_input.text().strip(),
            )
            kind = "output"
            title = "选择记录导出目录"
        start = self._dialog_start_dir(key, *business, kind=kind)
        folder = QFileDialog.getExistingDirectory(self, title, start)
        if not folder:
            return
        if field_name == "record_export_classification_folder":
            self.record_export_class_input.setText(folder)
            self.config["record_export_classification_folder"] = folder
        elif field_name == "record_export_output_folder":
            self.record_export_out_input.setText(folder)
            self.config["record_export_output_folder"] = folder
        self._remember_dialog_selection(key, folder)

    def _run_record_export(self) -> None:
        classification_root = self._effective_classification_folder()
        if not classification_root or not os.path.isdir(classification_root):
            QMessageBox.warning(
                self,
                "无法导出",
                "请指定有效的「分类归档」目录（先完成物种识别归档，或在本卡片中浏览选择）。",
            )
            return
        if not self.record_export_ebird_checkbox.isChecked() and not (
            self.record_export_birdreport_checkbox.isChecked()
        ):
            QMessageBox.warning(
                self, "无法导出", "请至少勾选一种导出格式（eBird 或观鸟记录中心）。"
            )
            return
        out_dir = self._default_record_export_output_dir()
        try:
            self._sync_config_from_ui()
            written = export_from_classification(
                classification_root,
                out_dir,
                write_ebird_csv=self.record_export_ebird_checkbox.isChecked(),
                write_china_bird_record_xls=self.record_export_birdreport_checkbox.isChecked(),
                ebird_country=self.record_export_country_input.text().strip() or "CN",
                ebird_state=self.record_export_state_input.text().strip() or "FJ",
                **_record_export_kwargs(self.config),
            )
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"{e}")
            self.add_log(f"观鸟记录导出失败: {e}")
            return
        lines = [f"导出目录: {os.path.abspath(out_dir)}"]
        for k, v in written.items():
            lines.append(f"  · {k}: {v}")
        lines.append(
            "文件名含日期、时间、坐标（英文）及导出时刻 expHHMMSS，避免覆盖未上传记录。"
            "eBird 用 .csv 上传；中国观鸟记录中心用 china_bird_record/*.xls。"
        )
        self.add_log("观鸟记录已导出:\n" + "\n".join(lines))
        self._show_record_export_done_dialog(out_dir, written)

    def _gpx_paths_from_ui(self) -> List[str]:
        paths: List[str] = []
        for i in range(self.gpx_list.count()):
            p = self.gpx_list.item(i).text().strip()
            if p and p not in paths:
                paths.append(p)
        return resolve_gpx_path_list(gpx_paths=paths)

    def _set_gpx_paths_to_ui(self, paths: List[str]) -> None:
        self.gpx_list.clear()
        for p in resolve_gpx_path_list(gpx_paths=paths):
            self.gpx_list.addItem(p)

    def _sync_gpx_paths_to_config(self) -> None:
        paths = self._gpx_paths_from_ui()
        self.config["gpx_file_paths"] = paths
        self.config["gpx_file_path"] = paths[0] if paths else ""

    def _add_gpx_files(self) -> None:
        start = self._dialog_start_dir(
            "gpx_open",
            self.gpx_list.item(0).text() if self.gpx_list.count() else "",
            self.config.get("gpx_file_path", ""),
            self.image_folder_input.text().strip(),
            kind="gpx",
        )
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择 GPX 轨迹文件（可多选）",
            start,
            "GPX files (*.gpx);;All files (*)",
        )
        if not paths:
            return
        self._remember_dialog_selection("gpx_open", paths[0])
        existing = {
            self.gpx_list.item(i).text()
            for i in range(self.gpx_list.count())
        }
        for p in paths:
            if p not in existing:
                self.gpx_list.addItem(p)
        self._sync_gpx_paths_to_config()
        try:
            self._save_config()
        except Exception as e:
            print(f"保存 GPX 路径失败: {e}")

    def _remove_selected_gpx(self) -> None:
        for item in self.gpx_list.selectedItems():
            row = self.gpx_list.row(item)
            self.gpx_list.takeItem(row)
        self._sync_gpx_paths_to_config()

    def _merge_gpx_files_dialog(self) -> None:
        paths = self._gpx_paths_from_ui()
        if len(paths) < 2:
            start = self._dialog_start_dir(
                "gpx_merge_open",
                self.config.get("gpx_file_path", ""),
                self.image_folder_input.text().strip(),
                kind="gpx",
            )
            paths, _ = QFileDialog.getOpenFileNames(
                self,
                "选择要合并的 GPX 文件",
                start,
                "GPX files (*.gpx);;All files (*)",
            )
            if paths:
                self._remember_dialog_selection("gpx_merge_open", paths[0])
        if len(paths) < 2:
            QMessageBox.information(
                self, "提示", "请至少选择两个 GPX 文件进行合并。"
            )
            return
        out_start = self._dialog_start_dir(
            "gpx_merge_save",
            paths[0] if paths else "",
            self.config.get("gpx_file_path", ""),
            kind="output",
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存合并后的 GPX",
            initial_file_name(out_start, "merged_track.gpx"),
            "GPX files (*.gpx)",
        )
        if not out_path:
            return
        self._remember_dialog_selection("gpx_merge_save", out_path)
        try:
            merged = merge_gpx_files(paths, out_path)
            self._set_gpx_paths_to_ui([merged])
            self._sync_gpx_paths_to_config()
            self._save_config()
            QMessageBox.information(self, "合并完成", f"已保存:\n{merged}")
        except Exception as e:
            QMessageBox.critical(self, "合并失败", str(e))

    def _gpx_target_photo_folder(self) -> str:
        if self.gpx_apply_screened_checkbox.isChecked():
            out = self.output_folder_input.text().strip() or self.config.get(
                "output_folder", ""
            )
            if out:
                return os.path.normpath(os.path.join(out, "Screened_images"))
        return os.path.normpath(self.image_folder_input.text().strip())

    def _apply_batch_gps_to_photos(self) -> None:
        # 后台写入进行中时忽略重复点击
        if getattr(self, "_batch_gps_thread", None) is not None:
            return
        self._sync_config_from_ui()
        folder = self._gpx_target_photo_folder()
        if not folder or not os.path.isdir(folder):
            out_raw = self.output_folder_input.text().strip() or self.config.get(
                "output_folder", ""
            )
            screened_checked = self.gpx_apply_screened_checkbox.isChecked()
            detail = f"实际检查路径: {folder}\n"
            if screened_checked:
                detail += f"输出目录(UI): {out_raw!r}\n"
                detail += f"输出目录(config): {self.config.get('output_folder', '')!r}"
            QMessageBox.warning(
                self,
                "提示",
                f"目标照片目录不存在。\n{detail}",
            )
            return

        use_fixed = self.gps_mode_fixed_radio.isChecked()
        params: Dict[str, Any] = {
            "mode": "fixed" if use_fixed else "gpx",
            "folder": folder,
        }
        if use_fixed:
            try:
                lat = float(self.lat_input.text().strip())
                lon = float(self.lon_input.text().strip())
            except ValueError:
                QMessageBox.warning(self, "提示", "请填写有效的纬度与经度。")
                return
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                QMessageBox.warning(
                    self, "提示", "纬度须在 [-90, 90]，经度须在 [-180, 180]。"
                )
                return
            try:
                alt = float(self.config.get("gps_altitude", 0) or 0)
            except (TypeError, ValueError):
                alt = 0.0
            params.update(lat=lat, lon=lon, alt=alt)
        else:
            gpx_paths = self._gpx_paths_from_ui()
            if not gpx_paths:
                QMessageBox.warning(
                    self, "提示", "已选 GPX 模式，请先添加至少一个有效的 GPX 文件。"
                )
                return
            params.update(
                gpx_paths=gpx_paths,
                exif_tz=self._gpx_match_exif_tz(),
                gpx_tz=self._gpx_match_gpx_tz(),
            )

        mode_text = "指定地点统一坐标" if use_fixed else "GPX 按拍摄时间匹配"
        self.add_log(f"批量写入照片 GPS 开始（{mode_text}）：{folder}")

        dlg = QProgressDialog("正在扫描照片并准备写入…", None, 0, 0, self)
        dlg.setWindowTitle("批量写入照片 GPS")
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setCancelButton(None)
        dlg.setMinimumWidth(480)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        self._batch_gps_dlg = dlg
        self.gpx_apply_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        th = BatchGpsThread(params, self)
        self._batch_gps_thread = th

        def _on_progress(done: int, total: int, name: str) -> None:
            if total > 0 and dlg.maximum() != total:
                dlg.setRange(0, total)
            dlg.setValue(done)
            if total > 0 and (done <= 3 or done == total or done % 10 == 0):
                line = f"正在写入 GPS：{done}/{total}"
                if name and (done <= 3 or done == total):
                    line += f"\n{name}"
                dlg.setLabelText(line)

        def _on_log(msg: str) -> None:
            self.add_log(msg)

        th.progress.connect(_on_progress)
        th.log_line.connect(_on_log)
        th.finished_ok.connect(lambda stats: self._finish_batch_gps(ok=stats))
        th.failed.connect(lambda msg: self._finish_batch_gps(err=msg))
        th.finished.connect(th.deleteLater)
        th.start()

    def _finish_batch_gps(
        self, *, ok: Optional[Dict[str, Any]] = None, err: Optional[str] = None
    ) -> None:
        dlg = getattr(self, "_batch_gps_dlg", None)
        if dlg is not None:
            dlg.close()
        self._batch_gps_dlg = None
        self._batch_gps_thread = None
        self.gpx_apply_btn.setEnabled(True)
        QApplication.restoreOverrideCursor()

        if err is not None:
            self.add_log("批量写入照片 GPS 失败: " + err)
            QMessageBox.critical(self, "写入失败", err)
            return

        stats = ok or {}
        folder = stats.get("folder", "")
        if stats.get("mode") == "gpx":
            kept = int(stats.get("kept_exif_gps", 0))
            no_exif = int(stats.get("failed_no_exiftool", 0))
            msg = (
                f"目录: {folder}\n"
                f"照片总数: {stats.get('total', 0)}\n"
                f"时间匹配: {stats.get('matched', 0)}\n"
                f"成功写入 GPS: {stats.get('written', 0)}"
                + (f"\n保留照片原 GPS: {kept}" if kept else "")
            )
            if no_exif:
                msg += (
                    f"\n\n写入失败: {no_exif} 张 DNG/RAW\n"
                    "原因: 未安装 exiftool，无法向 RAW 写入 GPS。\n"
                    "请安装 exiftool 后重新执行批量写入。"
                )
            elif int(stats.get("write_failed", 0)) > 0:
                msg += f"\n\n写入失败: {stats.get('write_failed')} 张（详见日志）"
            self.add_log("GPX→EXIF GPS:\n" + msg)
        else:
            msg = (
                f"目录: {folder}\n"
                f"统一坐标: {float(stats.get('lat', 0.0)):.6f}, "
                f"{float(stats.get('lon', 0.0)):.6f}\n"
                f"成功写入 GPS: {stats.get('written', 0)}"
            )
            self.add_log("指定地点→EXIF GPS:\n" + msg)
        QMessageBox.information(self, "写入完成", msg)

    def _track_map_photo_folder(self) -> str:
        override = ""
        if hasattr(self, "track_map_folder_override_input"):
            override = self.track_map_folder_override_input.text().strip()
        if not override:
            override = (self.config.get("track_map_photo_folder_override") or "").strip()
        if override:
            return override
        paths = self._gui_paths_snapshot()
        src = self.track_map_source_combo.currentData()
        if src == "screened":
            return paths.get("screened_images", "")
        return paths.get("crop_output_folder", "")

    def _track_map_busy(self) -> bool:
        th = self._track_map_thread
        if th is None:
            return False
        try:
            return th.isRunning()
        except RuntimeError:
            self._track_map_thread = None
            return False

    def _set_track_map_busy(self, busy: bool, *, preview: bool) -> None:
        self.track_preview_btn.setEnabled(not busy)
        self.track_save_btn.setEnabled(not busy)
        if busy:
            self.track_preview_btn.setText(
                "预览生成中…" if preview else "预览轨迹图"
            )
            self.track_save_btn.setText(
                "保存生成中…" if not preview else "单独生成并保存 PNG"
            )
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("轨迹图生成中…")
        else:
            self.track_preview_btn.setText("预览轨迹图")
            self.track_save_btn.setText("单独生成并保存 PNG")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setFormat("%p%")

    def _finish_track_map_progress_dialog(self) -> None:
        dlg = self._track_map_progress
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()
        self._track_map_progress = None
        QApplication.restoreOverrideCursor()

    def _show_track_map_saved_dialog(self, png_path: str) -> None:
        """轨迹图保存完成：简要提示 + 打开图片链接（详情见右侧日志）。"""
        png_path = os.path.abspath(png_path)
        if not os.path.isfile(png_path):
            QMessageBox.warning(self, "提示", "未找到生成的图片文件。")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("轨迹图已生成")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(f"已保存：{os.path.basename(png_path)}"))
        path_label = QLabel(png_path)
        path_label.setWordWrap(True)
        path_label.setStyleSheet("color: #666;")
        lay.addWidget(path_label)
        link = QLabel('<a href="#open">打开图片</a>')
        link.setTextFormat(Qt.RichText)
        link.setOpenExternalLinks(False)
        link.linkActivated.connect(lambda _href: _open_local_file(png_path))
        link.setCursor(Qt.PointingHandCursor)
        lay.addWidget(link)
        btns = QDialogButtonBox(QDialogButtonBox.Ok)
        btns.accepted.connect(dlg.accept)
        lay.addWidget(btns)
        dlg.exec_()

    def _record_export_openable_files(
        self, written: Dict[str, str]
    ) -> List[Tuple[str, str]]:
        """从 export_from_classification 返回值解析可打开的 (链接文案, 绝对路径)。"""
        specs = (
            (
                "ebird_checklist_format_csv",
                "ebird_checklist_format_csv_all",
                "打开 eBird CSV",
            ),
            (
                "china_bird_record_xls",
                "china_bird_record_xls_all",
                "打开观鸟记录中心 Excel",
            ),
        )
        seen: set[str] = set()
        out: List[Tuple[str, str]] = []
        for primary, all_key, base_label in specs:
            if all_key in written:
                paths = [
                    p.strip()
                    for p in written[all_key].split(";")
                    if p.strip()
                ]
            elif primary in written:
                paths = [written[primary].strip()]
            else:
                continue
            for p in paths:
                ap = os.path.abspath(p)
                if ap in seen or not os.path.isfile(ap):
                    continue
                seen.add(ap)
                label = base_label
                if len(paths) > 1:
                    label = f"{base_label} · {os.path.basename(ap)}"
                out.append((label, ap))
        return out

    def _show_record_export_done_dialog(
        self, out_dir: str, written: Dict[str, str]
    ) -> None:
        """观鸟记录导出完成：路径摘要 + 打开各导出文件 / 导出目录。"""
        out_dir = os.path.abspath(out_dir)
        files = self._record_export_openable_files(written)
        dlg = QDialog(self)
        dlg.setWindowTitle("导出完成")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("观鸟记录已导出，请核对数量后再上传各平台。"))
        dir_label = QLabel(f"导出目录：{out_dir}")
        dir_label.setWordWrap(True)
        dir_label.setStyleSheet("color: #666;")
        lay.addWidget(dir_label)
        if files:
            for label, path in files:
                path_lbl = QLabel(os.path.basename(path))
                path_lbl.setStyleSheet("color: #666; font-size: 9pt;")
                path_lbl.setToolTip(path)
                lay.addWidget(path_lbl)
                lay.addWidget(
                    self._make_action_link(
                        label, lambda p=path: _open_local_file(p)
                    )
                )
        else:
            lay.addWidget(QLabel("未找到可打开的导出文件，请查看右侧日志。"))
        lay.addWidget(
            self._make_action_link(
                "打开导出目录",
                lambda: _open_local_file(out_dir),
            )
        )
        btns = QDialogButtonBox(QDialogButtonBox.Ok)
        btns.accepted.connect(dlg.accept)
        lay.addWidget(btns)
        dlg.exec_()

    def _on_track_map_finished(self, written: Dict[str, str], preview: bool) -> None:
        main_png = written.get("track_png", "")
        lines = [f"已保存至 reports 目录:", main_png]
        bm = written.get("map_basemap", "")
        if bm == "no_key":
            lines.append(
                "未配置高德 API Key，请在「地理位置」→「打开配置文件」填写 amap_api_config.json"
            )
        elif bm == "fallback":
            lines.append("高德底图未加载（请检查网络与 API Key 权限）")
        elif bm == "ok":
            style = self.track_map_basemap_combo.currentText()
            lines.append(f"已叠加底图: {style}")
        if written.get("elevation_png"):
            lines.append(written["elevation_png"])
        align_desc = written.get("time_align_desc")
        coord_src = written.get("map_coord_source", "")
        if coord_src == "exif":
            lines.append("坐标来源：照片 EXIF GPS")
        elif align_desc:
            lines.append(f"时间匹配：{align_desc}")
        exif_pos = written.get("map_pos_exif_gps")
        if exif_pos:
            lines.append(f"地图坐标：{exif_pos} 张使用 EXIF GPS（与 GPX 插值一致时）")
        fb_drawn = written.get("map_exif_fallback_drawn")
        if fb_drawn:
            lines.append(
                f"补充标注 {fb_drawn} 张：时间不在 GPX 范围或无拍摄时间，使用 EXIF GPS"
            )
        fb_out = written.get("exif_fallback_out_of_range")
        if fb_out and int(fb_out) > 0:
            lines.append(f"未绘制 {fb_out} 张：EXIF GPS 不在地图范围内")
        drawn_pl = written.get("key_places_drawn")
        if drawn_pl:
            lines.append(f"关键地点：已标注 {drawn_pl} 处")
        failed_pl = written.get("key_places_failed")
        if failed_pl:
            lines.append(f"未能查询坐标：{failed_pl}")
        oor_pl = written.get("key_places_out_of_range")
        if oor_pl:
            lines.append(f"地点超出地图范围：{oor_pl}")
        sk = written.get("skipped_time_mismatch")
        skipped_lines = iter_skipped_photo_log_lines(written)
        if skipped_lines:
            lines.extend(skipped_lines)
        elif sk and int(sk) > 0:
            if coord_src == "exif":
                lines.append(f"未绘制 {sk} 张：照片中无 EXIF GPS")
            else:
                lines.append(
                    f"未绘制 {sk} 张：与 GPX 时间差超过 1 小时或无拍摄时间"
                )
        self.add_log("\n".join(lines))
        if preview and main_png and os.path.isfile(main_png):
            map_title = written.get("map_title", "")
            if map_title:
                self.add_log(f"地图标题：{map_title}")
            show_track_map_preview(
                self,
                main_png,
                window_title="观鸟地图预览",
            )
        elif main_png:
            self._show_track_map_saved_dialog(main_png)
        alert = format_key_place_alerts(written)
        if alert:
            QMessageBox.warning(self, "关键地点提示", alert)

    def _run_track_map_generation(self, preview: bool = False) -> None:
        if self._track_map_busy():
            QMessageBox.information(
                self,
                "请稍候",
                "轨迹图正在生成中，请等待当前任务完成。",
            )
            return

        self._sync_config_from_ui()
        photo_folder = self._track_map_photo_folder()
        if not photo_folder or not os.path.isdir(photo_folder):
            QMessageBox.warning(
                self,
                "提示",
                "鸟图目录无效。\n\n"
                f"当前路径：\n{photo_folder or '(空)'}\n\n"
                "若已用「输出根目录」完成物种归档，请确认已选择图片文件夹；"
                "或在「鸟图目录」中浏览指定 classification 目录。",
            )
            return
        gpx_paths = self._gpx_paths_from_ui()
        use_gpx = self.track_map_use_gpx_checkbox.isChecked()
        if use_gpx and not gpx_paths:
            QMessageBox.warning(
                self, "提示", "已勾选使用 GPX，请添加至少一个有效的 GPX 文件。"
            )
            return
        use_exif = (
            True if not use_gpx else self.track_map_use_exif_checkbox.isChecked()
        )

        reports_dir = _reports_dir_from_config(self.config)
        kwargs: Dict[str, Any] = dict(
            reports_dir=reports_dir,
            gpx_paths=gpx_paths if use_gpx else None,
            photo_folder=photo_folder,
            use_gpx_track=use_gpx,
            use_exif_gps=use_exif,
            radius_km=float(self.track_map_radius_input.value()),
            include_elevation=self.track_map_elevation_checkbox.isChecked(),
            basemap_style=str(
                self.track_map_basemap_combo.currentData() or "normal"
            ),
            preview_only=preview,
            preview_max_photos=40,
            location_name=_track_map_location_from_config(self.config),
            province=self.config.get("province", ""),
            city=self.config.get("city", ""),
            exif_tz=self._gpx_match_exif_tz(),
            gpx_tz=self._gpx_match_gpx_tz(),
            logo_path=str(self.config.get("wm_logo_path", "") or ""),
            logo_width_ratio=float(self.config.get("wm_logo_width_ratio", 0.30)),
            show_key_places=self.track_map_show_places_checkbox.isChecked(),
            key_places_text=self.track_map_key_places_input.text().strip(),
            adaptive_rotate=self.track_map_adaptive_rotate_checkbox.isChecked(),
            common_species_file=str(
                self.config.get("track_map_common_species_file", "") or ""
            ),
            hide_common_species=self.track_map_hide_common_checkbox.isChecked(),
        )

        label = "预览" if preview else "保存"
        busy_msg = (
            f"轨迹图{label}：正在启动…（底图下载与绘制可能需 30–90 秒，请勿关闭窗口）"
        )
        self.add_log(busy_msg)
        self.update_status(busy_msg)
        print(busy_msg)

        self._set_track_map_busy(True, preview=preview)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        dlg = QProgressDialog(
            busy_msg + "\n\n正在准备…",
            None,
            0,
            0,
            self,
        )
        dlg.setWindowTitle("预览轨迹图" if preview else "生成轨迹图 PNG")
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setCancelButton(None)
        dlg.setMinimumWidth(420)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        for _ in range(3):
            QApplication.processEvents()
        self._track_map_progress = dlg

        th = TrackMapThread(kwargs, self)
        self._track_map_thread = th

        def _on_log(msg: str) -> None:
            self.add_log(msg)
            self.update_status(msg)
            print(msg)
            prog = self._track_map_progress
            if prog is not None:
                prog.setLabelText(msg)
                QApplication.processEvents()

        self._track_map_last_preview = preview
        self._track_map_pending_ok: Optional[Dict[str, str]] = None
        self._track_map_pending_err: Optional[str] = None

        def _on_ok(written: Dict[str, str]) -> None:
            self._track_map_pending_ok = written

        def _on_fail(msg: str) -> None:
            self._track_map_pending_err = msg

        def _always_unbusy() -> None:
            self._finish_track_map_progress_dialog()
            self._set_track_map_busy(False, preview=self._track_map_last_preview)
            ok = self._track_map_pending_ok
            err = self._track_map_pending_err
            self._track_map_pending_ok = None
            self._track_map_pending_err = None
            self._track_map_thread = None
            try:
                if ok is not None:
                    self.progress_bar.setValue(100)
                    self.update_status("轨迹图生成完成")
                    self._on_track_map_finished(ok, self._track_map_last_preview)
                elif err is not None:
                    self.progress_bar.setValue(0)
                    self.update_status("轨迹图生成失败")
                    self.add_log(f"轨迹图生成失败: {err}")
                    QMessageBox.critical(
                        self,
                        "生成失败",
                        err[:8000] if len(err) > 8000 else err,
                    )
            except Exception as exc:
                tb = traceback.format_exc()
                self.add_log(f"轨迹图完成回调异常: {exc}\n{tb}")
                QMessageBox.critical(
                    self,
                    "错误",
                    f"轨迹图结果处理失败:\n{exc}",
                )

        th.log_line.connect(_on_log)
        th.finished_ok.connect(_on_ok)
        th.failed.connect(_on_fail)
        th.finished.connect(_always_unbusy)
        th.finished.connect(th.deleteLater)
        th.start()

    def _on_model_mode_changed(self, index: int):
        """模型模式切换"""
        self.config['use_local_model'] = (index == 0)
        self._update_local_species_model_combo_enabled()

    def _on_local_species_model_changed(self, _index: int = 0) -> None:
        kind = self.local_species_model_combo.currentData()
        if kind:
            self.config['local_species_model'] = normalize_local_species_model(kind)

    def _on_species_geo_mode_changed(self, _index: int = 0) -> None:
        mode = self.species_geo_mode_combo.currentData()
        if mode:
            self.config['species_geo_mode'] = normalize_species_geo_mode(mode)

    def _update_local_species_model_combo_enabled(self) -> None:
        enabled = self.local_model_radio.isChecked()
        self.local_species_model_combo.setEnabled(enabled)
    
    def _create_timezone_combo(self, saved_tz: str) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.NoInsert)
        combo.setMinimumContentsLength(32)
        for label, tzid in timezone_combo_entries():
            combo.addItem(label, tzid)
        names = [combo.itemText(i) for i in range(combo.count())]
        completer = QCompleter(names, combo)
        completer.setFilterMode(Qt.MatchContains)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        combo.setCompleter(completer)
        set_combo_timezone(combo, saved_tz)
        return combo

    def _config_gpx_match_exif_tz(self) -> str:
        return normalize_tz_name(
            self.config.get("gpx_match_exif_tz")
            or self.config.get("track_map_exif_tz")
            or DEFAULT_EXIF_TZ
        )

    def _config_gpx_match_gpx_tz(self) -> str:
        return normalize_tz_name(
            self.config.get("gpx_match_gpx_tz")
            or self.config.get("track_map_gpx_tz")
            or DEFAULT_GPX_TZ
        )

    def _gpx_match_exif_tz(self) -> str:
        return read_combo_timezone(self.gpx_match_exif_tz_combo)

    def _gpx_match_gpx_tz(self) -> str:
        return read_combo_timezone(self.gpx_match_gpx_tz_combo)

    def _on_track_map_use_gpx_changed(self, state: int) -> None:
        use_gpx = state == Qt.Checked
        if not use_gpx:
            self.track_map_use_exif_checkbox.setChecked(True)
        self.track_map_use_exif_checkbox.setEnabled(use_gpx)
        if use_gpx:
            self.track_map_use_exif_checkbox.setText("补充使用照片 EXIF 中的 GPS")
        else:
            self.track_map_use_exif_checkbox.setText("使用照片 EXIF 中的 GPS")

    def _on_gps_write_mode_changed(self, *_args) -> None:
        """主流程 GPS 二选一：切换时启用/禁用对应表单项。"""
        use_fixed = self.gps_mode_fixed_radio.isChecked()
        self.config["gps_write_mode"] = "fixed" if use_fixed else "gpx"
        for w in (
            self.location_input,
            self.lat_input,
            self.lon_input,
            self.province_city_display,
            self.location_query_btn,
        ):
            w.setEnabled(use_fixed)
        if hasattr(self, "gpx_apply_btn"):
            if use_fixed:
                self.gpx_apply_btn.setToolTip(
                    "对所选文件夹写入上方统一经纬度（不依赖「开始处理」）。"
                )
            else:
                self.gpx_apply_btn.setToolTip(
                    "对所选文件夹按 GPX 与 EXIF 时间（上方时区）插值写入 GPS。"
                )

    def _on_gps_write_changed(self, state: int):
        """GPS 写入开关状态变化"""
        self.config["enable_gps_write"] = state == Qt.Checked
    
    def _make_external_link(self, text: str, url: str) -> QLabel:
        """下划线链接样式，点击在系统浏览器打开。"""
        link = QLabel(f'<a href="{url}">{text}</a>')
        link.setOpenExternalLinks(True)
        link.setTextFormat(Qt.RichText)
        link.setCursor(Qt.PointingHandCursor)
        link.setToolTip(url)
        link.setStyleSheet(
            "QLabel { color: #1565C0; font-size: 9pt; }"
            "QLabel a { text-decoration: underline; }"
        )
        return link

    def _make_action_link(self, text: str, on_click) -> QLabel:
        """下划线链接样式，点击触发回调（非外链）。"""
        link = QLabel(f'<a href="#action">{text}</a>')
        link.setTextFormat(Qt.RichText)
        link.setOpenExternalLinks(False)
        link.linkActivated.connect(lambda _href: on_click())
        link.setCursor(Qt.PointingHandCursor)
        link.setStyleSheet(
            "QLabel { color: #1565C0; font-size: 9pt; }"
            "QLabel a { text-decoration: underline; }"
        )
        return link

    def _open_record_export_count_settings_dialog(self) -> None:
        """累计只数：按 EXIF 拍摄时间分窗与 GPS 距离分窗。"""
        dlg = QDialog(self)
        dlg.setWindowTitle("累计只数 — 分窗设置")
        lay = QVBoxLayout(dlg)
        hint = QLabel(
            "分窗仅依据照片 EXIF 中的拍摄时间（DateTimeOriginal），"
            "不用文件修改时间或其它时间戳。\n"
            "同一物种在「时间窗内」或「距离内」的多次拍摄视为同一批个体，"
            "每批取归档张数最多的一次再累加。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #525252; font-size: 12px;")
        lay.addWidget(hint)

        form = QFormLayout()
        time_spin = QDoubleSpinBox()
        time_spin.setRange(5.0, 10080.0)
        time_spin.setDecimals(0)
        time_spin.setSuffix(" 分钟")
        time_spin.setSingleStep(5.0)
        time_spin.setValue(self._record_export_individual_time_minutes)
        time_spin.setToolTip(
            "同一物种两次拍摄相隔不超过此时间（按 EXIF 拍摄时刻）则合并为 1 个个体批次。"
        )
        form.addRow("分窗时间:", time_spin)

        dist_spin = QDoubleSpinBox()
        dist_spin.setRange(0.01, 10.0)
        dist_spin.setDecimals(2)
        dist_spin.setSuffix(" km")
        dist_spin.setSingleStep(0.05)
        dist_spin.setValue(self._record_export_spatial_km)
        dist_spin.setToolTip(
            "有 GPS 时，两次拍摄相距不超过此距离则合并为 1 个个体批次；"
            "若在时间窗内即使略超距离也会合并（定点观鸟）。"
        )
        form.addRow("分窗距离:", dist_spin)
        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec_() != QDialog.Accepted:
            return
        self._record_export_individual_time_minutes = float(time_spin.value())
        self._record_export_spatial_km = float(dist_spin.value())
        self.config["record_export_time_minutes"] = (
            self._record_export_individual_time_minutes
        )
        self.config["record_export_spatial_km"] = self._record_export_spatial_km

    def _open_record_portal_url(self, url: str) -> None:
        """在系统浏览器打开观鸟记录上传/说明页面。"""
        u = (url or "").strip()
        if not u:
            return
        if not QDesktopServices.openUrl(QUrl(u)):
            QMessageBox.warning(self, "提示", f"无法打开链接：\n{u}")

    def _open_config_file(self):
        """打开豆包API配置文件"""
        src_dir = Path(__file__).resolve().parent
        cfg_path = src_dir / "doubao_api_config.json"
        existed = cfg_path.is_file()
        path = ensure_doubao_api_config_file(src_dir)
        if not existed:
            QMessageBox.information(
                self,
                "提示",
                "已创建默认配置文件 doubao_api_config.json，请填写 api_key，"
                "并按方舟控制台核对 api_base、model / models。",
            )
        _open_local_file(str(path))

    def _open_amap_config_file(self):
        """打开高德地图 API 配置文件（地名地理编码用）"""
        src_dir = Path(__file__).resolve().parent
        cfg_path = src_dir / "amap_api_config.json"
        existed = cfg_path.is_file()
        path = ensure_amap_api_config_file(src_dir)
        if not existed:
            QMessageBox.information(
                self,
                "提示",
                "已创建默认配置文件 amap_api_config.json，请填写 api_key。",
            )
        _open_local_file(str(path))
    
    def _create_status_panel(self) -> QWidget:
        """创建状态面板（可滚动，与左侧同高时避免内容被纵向挤压）"""
        scroll = _make_vertical_scroll()

        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 8, 0)
        
        # 进度卡片
        progress_card_container, progress_card = self._create_card("进度")
        progress_layout = QVBoxLayout()
        progress_layout.setSpacing(10)
        progress_layout.setContentsMargins(12, 10, 12, 12)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #ececee;
                border: none;
                border-radius: 4px;
                height: 8px;
            }
            QProgressBar::chunk {
                background-color: #1f6b45;
                border-radius: 4px;
            }
        """)
        progress_layout.addWidget(self.progress_bar)

        time_row = QHBoxLayout()
        time_row.setSpacing(16)
        self._elapsed_label = QLabel("已用时间：—")
        self._eta_label = QLabel("预计剩余：—")
        for lb in (self._elapsed_label, self._eta_label):
            lb.setStyleSheet(
                "font-size: 12px; color: #525252; "
                "font-family: 'Cascadia Mono', Consolas, monospace;"
            )
        time_row.addWidget(self._elapsed_label)
        time_row.addWidget(self._eta_label)
        time_row.addStretch(1)
        progress_layout.addLayout(time_row)
        
        # 状态信息
        status_label = QLabel("日志")
        status_label.setStyleSheet("font-size: 13px; font-weight: 500; color: #525252;")
        progress_layout.addWidget(status_label)
        
        self.status_log = QTextEdit()
        self.status_log.setReadOnly(True)
        self.status_log.setMinimumHeight(160)
        self.status_log.setStyleSheet("""
            QTextEdit {
                background-color: #FFFFFF;
                border: 1px solid #E0E0E0;
                border-radius: 6px;
                padding: 8px;
                font-family: 'Consolas', 'Courier New', 'Microsoft YaHei UI', monospace;
                font-size: 9pt;
            }
            QTextEdit::-webkit-scrollbar {
                width: 8px;
                height: 8px;
            }
            QTextEdit::-webkit-scrollbar-track {
                background: #F0F0F0;
                border-radius: 4px;
            }
            QTextEdit::-webkit-scrollbar-thumb {
                background: #BDC3C7;
                border-radius: 4px;
            }
            QTextEdit::-webkit-scrollbar-thumb:hover {
                background: #95A5A6;
            }
        """)
        progress_layout.addWidget(self.status_log)
        
        # 处理统计
        stats_label = QLabel("统计")
        stats_label.setStyleSheet("font-size: 13px; font-weight: 500; color: #525252;")
        progress_layout.addWidget(stats_label)
        
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(2)
        self.stats_table.setHorizontalHeaderLabels(["项目", "数值"])
        self.stats_table.setMinimumHeight(120)
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        progress_layout.addWidget(self.stats_table)
        
        # 清空日志按钮
        clear_btn = QPushButton("清空日志")
        clear_btn.clicked.connect(self.clear_log)
        progress_layout.addWidget(clear_btn)
        
        progress_card.setLayout(progress_layout)
        layout.addWidget(progress_card_container)
        
        # 品牌信息（底部小 Logo + 版权；资源路径见 _logo_search_directories）
        brand_widget = QWidget()
        brand_layout = QVBoxLayout()
        brand_layout.setSpacing(4)
        brand_layout.setContentsMargins(0, 10, 0, 0)

        from PyQt5.QtGui import QPixmap as _QPixmap

        footer_logo_path = self._copyright_holder_logo_path()
        if footer_logo_path is not None:
            fpm = _QPixmap(str(footer_logo_path))
            if not fpm.isNull():
                fh = 44
                dpr = self._primary_screen_dpr()
                fscaled = fpm.scaledToHeight(
                    max(1, int(fh * dpr)), Qt.SmoothTransformation
                )
                fscaled.setDevicePixelRatio(dpr)
                footer_logo = QLabel()
                footer_logo.setAlignment(Qt.AlignCenter)
                footer_logo.setPixmap(fscaled)
                footer_logo.setFixedHeight(fh)
                brand_layout.addWidget(footer_logo)

        # 版权信息
        copyright_label = QLabel("© 2026 brigchen@gmail.com")
        copyright_label.setAlignment(Qt.AlignCenter)
        copyright_label.setStyleSheet("color: #525252; font-size: 12px;")
        brand_layout.addWidget(copyright_label)
        
        # 开源声明
        license_label = QLabel("基于开源协议，仅限爱好者、公益、科研等非盈利用途，请勿用于商业用途")
        license_label.setAlignment(Qt.AlignCenter)
        license_label.setStyleSheet("color: #737373; font-size: 12px;")
        brand_layout.addWidget(license_label)
        
        brand_widget.setLayout(brand_layout)
        layout.addWidget(brand_widget)
        
        panel.setLayout(layout)
        scroll.setWidget(panel)
        return scroll
    
    def _refresh_derived_paths_display(self) -> None:
        """根据输出根目录 + 相片文件夹更新「自动生成」说明与手动路径区域显隐。"""
        if not hasattr(self, "output_root_input"):
            return
        root = self.output_root_input.text().strip()
        img = self.image_folder_input.text().strip()
        if root:
            self._legacy_paths_container.setVisible(False)
            self.derived_paths_label.setVisible(True)
            if not img:
                self.derived_paths_label.setText(
                    soft_break_long_text(
                        "已设置输出根目录。请选择「图片文件夹」后，将按该文件夹名自动生成：\n"
                        "· <根>/screened_<文件夹名>/  （内含 Screened_images/、burst_analysis.json）\n"
                        "· <根>/classification_<文件夹名>/  （物种归档）\n"
                        "· <根>/reports/  （连拍与物种 HTML 报告）"
                    )
                )
            else:
                slug = _session_slug_from_image_folder(img)
                o = os.path.join(root, f"screened_{slug}")
                c = os.path.join(root, f"classification_{slug}")
                r = os.path.join(root, "reports")
                lines = [
                    f"会话标签「{slug}」：",
                    f"· {o}",
                    f"· {c}",
                    f"· {r}",
                ]
                if hasattr(self, "dual_format_combo"):
                    if self.dual_format_combo.currentData() == "jpg_copy_raw":
                        lines.insert(
                            3,
                            f"· {os.path.join(o, 'Screened_raw_images')}",
                        )
                self.derived_paths_label.setText(
                    soft_break_long_text("\n".join(lines))
                )
        else:
            self._legacy_paths_container.setVisible(True)
            self.derived_paths_label.setVisible(False)
    
    def _select_folder(self, field_name: str):
        """选择文件夹；记住每个业务入口上次成功打开的位置。"""
        field_config = {
            "image_folder": (
                "image_folder", "image_folder",
                (self.config.get("image_folder", ""),
                 self.config.get("output_root_folder", "")),
                "photo", "选择图片文件夹",
            ),
            "output_root_folder": (
                "output_root", "output_root_folder",
                (self.config.get("output_root_folder", ""),
                 self.config.get("output_folder", ""),
                 self.config.get("crop_output_folder", "")),
                "output", "选择输出根目录",
            ),
            "output_folder": (
                "output_screened", "output_folder",
                (self.output_folder_input.text().strip(),
                 self.config.get("output_root_folder", ""),
                 self.config.get("image_folder", "")),
                "output", "选择筛选图输出文件夹",
            ),
            "crop_output_folder": (
                "output_classification", "crop_output_folder",
                (self.crop_folder_input.text().strip(),
                 self.config.get("output_root_folder", ""),
                 self.config.get("species_input_folder", ""),
                 self.config.get("image_folder", "")),
                "output", "选择物种归档文件夹",
            ),
            "watermark_input_folder": (
                "watermark_input", "watermark_input_folder",
                (self.wm_input_folder_input.text().strip(),
                 self.crop_folder_input.text().strip(),
                 self.config.get("species_input_folder", ""),
                 self.image_folder_input.text().strip()),
                "photo", "选择水印图片文件夹",
            ),
            "watermark_output_folder": (
                "watermark_output", "watermark_output_folder",
                (self.wm_output_folder_input.text().strip(),
                 self.config.get("output_root_folder", ""),
                 self.output_folder_input.text().strip()),
                "output", "选择水印输出文件夹",
            ),
            "image_clean_folder": (
                "image_clean", "image_clean_folder",
                (self.image_clean_folder_input.text().strip(),
                 self.crop_folder_input.text().strip(),
                 self.config.get("species_input_folder", ""),
                 self.image_folder_input.text().strip()),
                "photo", "选择待清洗的切割图文件夹",
            ),
            "species_input_folder": (
                "species_input", "species_input_folder",
                (self.species_input_folder_input.text().strip(),
                 self.image_folder_input.text().strip(),
                 self.crop_folder_input.text().strip()),
                "photo", "选择待识别图片文件夹",
            ),
        }
        meta = field_config.get(field_name)
        if meta:
            key, _config_field, business, kind, title = meta
        else:
            key, business, kind, title = field_name, (), "photo", f"选择{field_name}文件夹"
        start = self._dialog_start_dir(key, *business, kind=kind)
        folder = QFileDialog.getExistingDirectory(self, title, start)
        if folder:
            self._remember_dialog_selection(key, folder)
            if field_name == 'image_folder':
                self.config['image_folder'] = folder
                self.image_folder_input.setText(folder)
                self._refresh_derived_paths_display()
                self._refresh_track_map_path_ui()
            elif field_name == 'output_root_folder':
                self.config['output_root_folder'] = folder
                self.output_root_input.setText(folder)
                self._refresh_derived_paths_display()
                self._refresh_track_map_path_ui()
            elif field_name == 'output_folder':
                self.config['output_folder'] = folder
                self.output_folder_input.setText(folder)
            elif field_name == 'crop_output_folder':
                self.config['crop_output_folder'] = folder
                self.crop_folder_input.setText(folder)
                self._refresh_track_map_path_ui()
            elif field_name == 'watermark_input_folder':
                self.config['watermark_input_folder'] = folder
                self.wm_input_folder_input.setText(folder)
            elif field_name == 'watermark_output_folder':
                self.config['watermark_output_folder'] = folder
                self.wm_output_folder_input.setText(folder)
            elif field_name == 'image_clean_folder':
                self.config['image_clean_folder'] = folder
                self.image_clean_folder_input.setText(folder)
            elif field_name == 'species_input_folder':
                self.config['species_input_folder'] = folder
                self.species_input_folder_input.setText(folder)
            try:
                self._sync_config_from_ui()
                self._save_config()
            except Exception as e:
                print(f"选择文件夹后保存配置失败: {e}")

    def _select_wm_logo_file(self):
        """选择水印签名logo文件"""
        start = self._dialog_start_dir(
            "watermark_logo",
            self.wm_logo_input.text().strip(),
            self.config.get("wm_full_collage_bg", ""),
            kind="photo",
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择签名 Logo",
            start,
            file_filter_all_images(),
        )
        if file_path:
            self._remember_dialog_selection("watermark_logo", file_path)
            self.wm_logo_input.setText(file_path)
            try:
                self._sync_config_from_ui()
                self._save_config()
            except Exception as e:
                print(f"保存 Logo 路径失败: {e}")

    def _sync_wm_collage_option_state(self, *_args) -> None:
        """拼图、单物种、多物种合拼的选项互斥，避免同时生效。"""
        collage_on = (
            normalize_collage_mode(self.wm_collage_combo.currentData()) != "off"
        )
        multi = collage_on and self.wm_collage_multi_checkbox.isChecked()
        self.wm_collage_multi_checkbox.setEnabled(collage_on)
        self.wm_collage_one_all_checkbox.setEnabled(collage_on and not multi)
        self.wm_date_checkbox.setEnabled(not collage_on)
        self.wm_camera_checkbox.setEnabled(not collage_on)
        self.wm_style_combo.setEnabled(not collage_on)
        self.wm_species_checkbox.setEnabled(not multi)
        if multi:
            self.wm_species_checkbox.setToolTip(
                "多物种合拼时，物种名写在每张小图底部居中，外框不再写物种名。"
            )
        else:
            self.wm_species_checkbox.setToolTip(
                "指定相片文件夹时：使用图片所在目录名作为物种名；\n"
                "未指定时：使用归档 ROI 图片目录名。\n"
                "单物种拼图时，物种名写在外框底栏。"
            )
        sample_on = self.wm_random_per_species_checkbox.isChecked()
        self.wm_random_per_species_checkbox.setEnabled(not multi)
        self.wm_random_per_species_count.setEnabled(sample_on and not multi)

    def _update_wm_ai_denoise_enabled(self) -> None:
        """AI 降噪复选框状态联动：禁用降噪模型与强度控件。"""
        enabled = self.wm_ai_denoise_checkbox.isChecked()
        self.wm_ai_denoise_model_combo.setEnabled(enabled)
        self.wm_ai_denoise_slider.setEnabled(enabled)
        self.wm_ai_denoise_value_label.setEnabled(enabled)

    def _build_watermark_options(self) -> WatermarkOptions:
        _style = (
            "inline"
            if self.wm_style_combo.currentIndex() == 1
            else "frame"
        )
        _ai_dn_model = str(
            self.wm_ai_denoise_model_combo.currentData() or "realesrgan"
        )
        return WatermarkOptions(
            enable_location=self.wm_location_checkbox.isChecked(),
            location_text=self.wm_location_text_input.text().strip(),
            use_gps_city=self.wm_use_gps_city_checkbox.isChecked(),
            enable_date=self.wm_date_checkbox.isChecked(),
            enable_species=self.wm_species_checkbox.isChecked(),
            enable_camera_params=self.wm_camera_checkbox.isChecked(),
            logo_path=self.wm_logo_input.text().strip(),
            logo_width_ratio=float(self.wm_logo_width_ratio_input.value()),
            watermark_style=_style,
            enable_auto_enhance=False,
            enable_ai_exposure=self.wm_ai_exposure_checkbox.isChecked(),
            ai_exposure_strength=self.wm_ai_exposure_slider.value() / 100.0,
            enable_ai_denoise=self.wm_ai_denoise_checkbox.isChecked(),
            enable_ai_sharpen=self.wm_ai_sharpen_checkbox.isChecked(),
            ai_denoise_model=_ai_dn_model,
            ai_denoise_strength=self.wm_ai_denoise_slider.value() / 100.0,
            ai_sharpen_strength=self.wm_ai_sharpen_slider.value() / 100.0,
            ai_tile_size=int(self.config.get("wm_ai_tile_size", 512)),
            collage_mode=normalize_collage_mode(
                self.wm_collage_combo.currentData()
            ),
            collage_allow_one_all=(
                self.wm_collage_one_all_checkbox.isChecked()
                and not self.wm_collage_multi_checkbox.isChecked()
            ),
            collage_multi_species=self.wm_collage_multi_checkbox.isChecked(),
        )

    def _resolve_watermark_source_folder(self) -> str:
        source_folder = self.wm_input_folder_input.text().strip()
        if not source_folder:
            source_folder = choose_default_watermark_source(
                image_folder=self.image_folder_input.text().strip(),
                crop_output_folder=self.crop_folder_input.text().strip(),
                output_folder=self.output_folder_input.text().strip(),
            )
        return source_folder

    def _open_burst_webp_dialog(self) -> None:
        """连拍 → WebP / MP4（弹窗内选图、调参与预览）。"""
        # 「添加图片」起始目录用原始相片文件夹，不用水印默认目录（可能指向 ROI/Screened）。
        img_dir = self.image_folder_input.text().strip()
        print(
            f"[Birdy 动图GUI] 主界面：打开动图对话框，相片文件夹={img_dir or '(空)'}",
            flush=True,
        )
        try:
            open_burst_webp_dialog(self, default_dir=img_dir or "")
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self,
                "动图",
                f"打开连拍动图窗口失败：\n{e}",
            )

    def _open_video_stabilize_dialog(self) -> None:
        """视频裁剪与稳定（弹窗内选文件、调参、预览与处理）。"""
        # 起始目录使用原始相片文件夹或输出根目录
        img_dir = self.image_folder_input.text().strip()
        output_root = self.output_root_input.text().strip() if hasattr(self, 'output_root_input') else ""
        default_dir = img_dir or output_root or ""

        # 输出目录使用水印输出文件夹（watermarked）
        wm_output_dir = self.wm_output_folder_input.text().strip() if hasattr(self, 'wm_output_folder_input') else ""
        if not wm_output_dir:
            wm_output_dir = self.config.get("watermark_output_folder", "./watermarked").strip()

        print(
            f"[Birdy 视频稳定GUI] 主界面：打开视频稳定对话框，默认目录={default_dir or '(空)'}, 输出目录={wm_output_dir}",
            flush=True,
        )
        try:
            open_video_stabilize_dialog(self, default_dir=default_dir, default_output_dir=wm_output_dir)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self,
                "视频稳定",
                f"打开视频稳定窗口失败：\n{e}",
            )

    def get_burst_webp_bird_detector(self):
        """
        懒加载仅鸟类检测（无物种/鸟眼），供动图弹窗推断首张裁剪中心。
        失败时缓存 False，避免重复加载。
        使用线程锁：动图首张鸟检在后台线程调用本方法时，避免与预览线程双开竞态。
        """
        lock = getattr(self, "_burst_webp_detector_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._burst_webp_detector_lock = lock
        with lock:
            d = getattr(self, "_burst_webp_bird_detector", None)
            if d is False:
                print(
                    "[Birdy 动图GUI] 鸟检测器不可用（此前加载失败，动图首张将用几何中心）。",
                    flush=True,
                )
                return None
            if d is not None:
                d.bird_detect_mode = normalize_bird_detect_mode(
                    self.config.get("bird_detect_mode", "normal")
                )
                return d
            print(
                "[Birdy 动图GUI] 鸟检测器首次加载（仅鸟体 YOLO，无物种/鸟眼，可能卡顿数秒）…",
                flush=True,
            )
            try:
                self._burst_webp_bird_detector = BirdAndEyeDetector(
                    enable_species=False,
                    enable_eye=False,
                    bird_detect_mode=normalize_bird_detect_mode(
                        self.config.get("bird_detect_mode", "normal")
                    ),
                )
            except Exception as e:
                print(f"[Birdy 动图GUI] 鸟检测器加载失败：{e}", flush=True)
                self._burst_webp_bird_detector = False
                return None
            print("[Birdy 动图GUI] 鸟检测器加载成功。", flush=True)
            return self._burst_webp_bird_detector

    def _build_image_clean_options(self) -> ImageCleanOptions:
        # 清洗对象为切割图/分类归档图：整图计分，不加载 YOLO；
        # 「未检出鸟体」由识别阶段负责（归档目录里不存在未检出的鸟图）。
        return ImageCleanOptions(
            remove_no_bird=False,
            remove_blurry=self.image_clean_blurry_checkbox.isChecked(),
            dedupe=self.image_clean_dedupe_checkbox.isChecked(),
            min_clarity=float(self.image_clean_clarity_slider.value()),
            dup_similarity=float(self.image_clean_dup_slider.value()),
            use_full_frame_for_clarity=True,
        )

    def _resolve_image_clean_folder(self) -> str:
        folder = self.image_clean_folder_input.text().strip()
        if folder:
            return folder
        folder = self.crop_folder_input.text().strip()
        if folder:
            return folder
        return (self.config.get("crop_output_folder") or "").strip()

    def _resolve_species_source_folder(self) -> str:
        return resolve_species_batch_source(
            self.species_input_folder_input.text(),
            self.image_folder_input.text(),
        )

    def _run_species_batch(self) -> None:
        """单独对指定文件夹做鸟体裁切与物种识别（不走主流程）。"""
        if self.worker_thread is not None and self.worker_thread.isRunning():
            QMessageBox.information(
                self, "提示", "主流程正在运行，请等待结束后再单独裁切识别。"
            )
            return
        if (
            self._species_batch_thread is not None
            and self._species_batch_thread.isRunning()
        ):
            QMessageBox.information(self, "提示", "单独裁切识别正在运行中，请稍候。")
            return
        source_folder = self._resolve_species_source_folder()
        if not source_folder or not os.path.isdir(source_folder):
            QMessageBox.warning(
                self,
                "提示",
                "未找到可识别的相片目录。\n"
                "请在物种识别栏选择「指定相片文件夹」，或先设置上方「相片文件夹」。",
            )
            return
        self._sync_config_from_ui()
        output_folder = (self.config.get("crop_output_folder") or "").strip()
        if not output_folder:
            QMessageBox.warning(
                self,
                "提示",
                "请填写「输出根目录」（推荐），或在留空根目录时填写「分类归档文件夹」。",
            )
            self._save_config()
            return
        try:
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "裁切识别失败", f"无法创建分类归档目录：{e}")
            return

        self._save_config()
        self.species_run_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        if hasattr(self, "_elapsed_label"):
            self._elapsed_label.setText("已用时间：0秒")
        if hasattr(self, "_eta_label"):
            self._eta_label.setText("预计剩余：…")
        self.add_log(
            f"已启动单独裁切识别：{source_folder} → {output_folder}"
        )

        th = SpeciesBatchThread(source_folder, output_folder, self.config, self)
        self._species_batch_thread = th
        th.dxo_decision_required.connect(self._on_dxo_decision_required)

        def _on_prog(pct: int, elapsed: int, remaining: int, done: int) -> None:
            self.progress_bar.setValue(pct)
            if hasattr(self, "_elapsed_label"):
                self._elapsed_label.setText(
                    f"已用时间：{self._format_duration_hms(elapsed)}"
                )
            if hasattr(self, "_eta_label"):
                if pct >= 100:
                    self._eta_label.setText("预计剩余：完成")
                else:
                    self._eta_label.setText(
                        f"预计剩余：{self._format_duration_hms(remaining)}"
                    )

        def _on_log(msg: str) -> None:
            self.add_log(msg)
            print(msg)

        def _restore_btns() -> None:
            self.species_run_btn.setEnabled(True)
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

        def _on_ok(r: Dict) -> None:
            _restore_btns()
            self.progress_bar.setValue(100)
            if hasattr(self, "_eta_label"):
                self._eta_label.setText("预计剩余：完成")
            cr = r.get("crop_result") or {}
            if r.get("_aborted"):
                QMessageBox.information(
                    self,
                    "已中止",
                    f"单独裁切识别已中止。\n"
                    f"已处理输入 {cr.get('total', 0)} 张，"
                    f"输出 {cr.get('total_crops', 0)} 个归档文件。\n"
                    f"目录：{output_folder}",
                )
                return
            extra = ""
            ic = r.get("image_clean_result")
            if isinstance(ic, dict):
                extra = (
                    f"\n切割图清洗：保留 {ic.get('kept', 0)}/{ic.get('total', 0)}"
                )
            QMessageBox.information(
                self,
                "裁切识别完成",
                f"输入 {cr.get('total', 0)} 张，"
                f"输出 {cr.get('total_crops', 0)} 个归档文件"
                f"{extra}\n"
                f"目录：{output_folder}",
            )
            try:
                self._sync_config_from_ui()
                self._save_config()
            except Exception as e:
                print(f"单独裁切识别完成后保存配置失败: {e}")

        def _on_fail(msg: str) -> None:
            _restore_btns()
            if hasattr(self, "_eta_label"):
                self._eta_label.setText("预计剩余：失败")
            QMessageBox.critical(self, "裁切识别失败", msg)

        th.progress.connect(_on_prog)
        th.log_line.connect(_on_log)
        th.status_updated.connect(_on_log)
        th.finished_ok.connect(_on_ok)
        th.failed.connect(_on_fail)
        th.start()

    def _run_image_clean_batch(self) -> None:
        """单独清洗选定目录（默认分类归档目录）。"""
        if self._image_clean_thread is not None and self._image_clean_thread.isRunning():
            QMessageBox.information(self, "提示", "图片清洗正在运行中，请稍候。")
            return
        folder = self._resolve_image_clean_folder()
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(
                self,
                "提示",
                "未找到可清洗的目录。\n"
                "请填写「清洗目录」，或先设置分类归档目录（classification）。",
            )
            return
        opts = self._build_image_clean_options()
        if not (opts.remove_blurry or opts.dedupe):
            QMessageBox.warning(self, "提示", "请至少勾选一项清洗规则。")
            return
        reply = QMessageBox.question(
            self,
            "确认清洗",
            f"将对以下目录执行清洗，不合格图片会被直接删除：\n\n{folder}\n\n"
            f"· 模糊（清晰度 < {int(opts.min_clarity)}）："
            f"{'是' if opts.remove_blurry else '否'}\n"
            f"· 去重（相似度 ≥ {int(opts.dup_similarity)}%）："
            f"{'是' if opts.dedupe else '否'}\n\n"
            "确定继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._sync_config_from_ui()
        self._save_config()
        self.image_clean_run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)  # 清洗接入停止键
        self.add_log(f"已启动图片清洗：{folder}")
        th = ImageCleanThread(folder, opts, self)
        self._image_clean_thread = th

        def _on_prog(done: int, total: int) -> None:
            tot = max(1, total)
            self.progress_bar.setValue(min(100, int(100 * done / tot)))

        def _on_log(msg: str) -> None:
            self.add_log(msg)

        def _on_ok(r: Dict) -> None:
            self.image_clean_run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.progress_bar.setValue(100)
            QMessageBox.information(
                self,
                "清洗完成",
                f"总计 {r.get('total', 0)}，保留 {r.get('kept', 0)}\n"
                f"删除：模糊 {r.get('removed_blurry', 0)}，"
                f"重复 {r.get('removed_duplicate', 0)}\n"
                f"失败 {r.get('failed', 0)}\n\n目录：{folder}",
            )

        def _on_fail(msg: str) -> None:
            self.image_clean_run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            QMessageBox.critical(self, "清洗失败", msg)

        th.progress.connect(_on_prog)
        th.log_line.connect(_on_log)
        th.finished_ok.connect(_on_ok)
        th.failed.connect(_on_fail)
        th.start()

    def _open_full_collage_dialog(self) -> None:
        """全拼图：每个物种一张，标题栏手动填写，不加入主流程。"""
        if (
            self._full_collage_thread is not None
            and self._full_collage_thread.isRunning()
        ):
            QMessageBox.information(self, "提示", "全拼图正在生成，请稍候。")
            return
        source_folder = self._resolve_watermark_source_folder()
        if not source_folder or not os.path.isdir(source_folder):
            QMessageBox.warning(self, "提示", "未找到可处理的图片目录，请先设置相片文件夹。")
            return
        output_folder = self.wm_output_folder_input.text().strip()
        if not output_folder:
            output_folder = os.path.join(
                self.output_folder_input.text().strip() or "./outputs",
                "watermarked",
            )

        dlg = QDialog(self)
        dlg.setWindowTitle("全拼图")
        lay = QVBoxLayout(dlg)
        form = QFormLayout()
        src_label = QLabel(source_folder)
        src_label.setWordWrap(True)
        src_label.setStyleSheet("color: #333;")
        form.addRow("物种目录:", src_label)

        bg_edit = QLineEdit(str(self.config.get("wm_full_collage_bg", "") or ""))
        bg_btn = QPushButton("浏览...")

        def _pick_bg() -> None:
            start = self._dialog_start_dir(
                "collage_background", bg_edit.text().strip(), source_folder, kind="photo"
            )
            path, _ = QFileDialog.getOpenFileName(
                dlg,
                "选择标题栏底图",
                start,
                "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)",
            )
            if path:
                self._remember_dialog_selection("collage_background", path)
                bg_edit.setText(path)

        bg_btn.clicked.connect(_pick_bg)
        bg_row = QHBoxLayout()
        bg_row.addWidget(bg_edit, 1)
        bg_row.addWidget(bg_btn)
        form.addRow("标题底图:", bg_row)

        place_edit = QLineEdit(str(self.config.get("wm_full_collage_place", "") or ""))
        form.addRow("地点:", place_edit)
        when_edit = QLineEdit(str(self.config.get("wm_full_collage_when", "") or ""))
        form.addRow("观鸟时间:", when_edit)
        duration_edit = QLineEdit(str(self.config.get("wm_full_collage_duration", "") or ""))
        form.addRow("观鸟时长:", duration_edit)
        count_edit = QLineEdit(str(self.config.get("wm_full_collage_count", "") or ""))
        form.addRow("鸟种数:", count_edit)
        out_label = QLabel(output_folder)
        out_label.setWordWrap(True)
        form.addRow("输出目录:", out_label)
        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("生成")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec_() != QDialog.Accepted:
            return
        bg_path = bg_edit.text().strip()
        if not bg_path or not os.path.isfile(bg_path):
            QMessageBox.warning(self, "提示", "请指定一张存在的标题栏底图。")
            return
        place = place_edit.text().strip()
        when = when_edit.text().strip()
        duration = duration_edit.text().strip()
        count = count_edit.text().strip()
        self.config["wm_full_collage_bg"] = bg_path
        self.config["wm_full_collage_place"] = place
        self.config["wm_full_collage_when"] = when
        self.config["wm_full_collage_duration"] = duration
        self.config["wm_full_collage_count"] = count
        try:
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "全拼图失败", f"无法创建输出目录：{e}")
            return
        self.wm_output_folder_input.setText(output_folder)
        self._save_config()

        self.wm_full_collage_btn.setEnabled(False)
        self.add_log("全拼图：正在按物种选图并合成…")
        th = FullCollageThread(
            source_folder,
            output_folder,
            bg_path,
            place,
            when,
            count,
            duration,
            self,
        )
        self._full_collage_thread = th

        def _on_ok(path: str) -> None:
            self.wm_full_collage_btn.setEnabled(True)
            self.add_log(f"全拼图已保存：{path}")
            QMessageBox.information(self, "全拼图完成", path)

        def _on_fail(msg: str) -> None:
            self.wm_full_collage_btn.setEnabled(True)
            self.add_log(f"全拼图失败：{msg}")
            QMessageBox.critical(self, "全拼图失败", msg)

        th.finished_ok.connect(_on_ok)
        th.failed.connect(_on_fail)
        th.start()

    def _run_watermark_batch(self):
        """仅执行批量水印生成（不触发完整主流程）。"""
        if self._wm_batch_thread is not None and self._wm_batch_thread.isRunning():
            QMessageBox.information(self, "提示", "批量水印正在运行中，请稍候。")
            return
        source_folder = self._resolve_watermark_source_folder()
        if not source_folder or not os.path.isdir(source_folder):
            QMessageBox.warning(
                self, "提示", "未找到可处理的图片目录，请先设置相片文件夹。"
            )
            return
        output_folder = self.wm_output_folder_input.text().strip()
        if not output_folder:
            output_folder = os.path.join(
                self.output_folder_input.text().strip() or "./outputs",
                "watermarked",
            )
            self.wm_output_folder_input.setText(output_folder)
        try:
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "水印生成失败", f"无法创建输出目录：{e}")
            return

        options = self._build_watermark_options()
        self._sync_config_from_ui()
        self._save_config()

        self.wm_run_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        if hasattr(self, "_elapsed_label"):
            self._elapsed_label.setText("已用时间：0秒")
        if hasattr(self, "_eta_label"):
            self._eta_label.setText("预计剩余：…")
        self.add_log("已启动后台批量水印线程…")
        print("已启动后台批量水印线程…")

        th = WatermarkBatchThread(
            source_folder,
            output_folder,
            options,
            self,
            random_per_species=(
                int(self.wm_random_per_species_count.value())
                if self.wm_random_per_species_checkbox.isChecked()
                else None
            ),
        )
        self._wm_batch_thread = th

        def _on_prog(pct: int, elapsed: int, remaining: int, done: int) -> None:
            self.progress_bar.setValue(pct)
            if hasattr(self, "_elapsed_label"):
                self._elapsed_label.setText(f"已用时间：{self._format_duration_hms(elapsed)}")
            if hasattr(self, "_eta_label"):
                if pct >= 100:
                    self._eta_label.setText("预计剩余：完成")
                else:
                    self._eta_label.setText(f"预计剩余：{self._format_duration_hms(remaining)}")

        def _on_log(msg: str) -> None:
            self.add_log(msg)
            print(msg)

        def _on_ok(r: Dict) -> None:
            self.wm_run_btn.setEnabled(True)
            self.progress_bar.setValue(100)
            if hasattr(self, "_eta_label"):
                self._eta_label.setText("预计剩余：完成")
            QMessageBox.information(
                self,
                "水印生成完成",
                f"总计 {r.get('total', 0)}，成功 {r.get('ok', 0)}，失败 {r.get('fail', 0)}\n"
                f"输出目录：{output_folder}",
            )
            try:
                self._sync_config_from_ui()
                self._save_config()
            except Exception as e:
                print(f"水印完成后保存配置失败: {e}")

        def _on_fail(msg: str) -> None:
            self.wm_run_btn.setEnabled(True)
            if hasattr(self, "_eta_label"):
                self._eta_label.setText("预计剩余：失败")
            QMessageBox.critical(self, "水印生成失败", msg)

        th.progress.connect(_on_prog)
        th.log_line.connect(_on_log)
        th.finished_ok.connect(_on_ok)
        th.failed.connect(_on_fail)
        th.start()

    def _preview_watermark_one(self):
        """预览水印效果。"""
        source_folder = self._resolve_watermark_source_folder()
        if not source_folder or not os.path.isdir(source_folder):
            QMessageBox.warning(
                self, "提示", "未找到可预览的图片目录，请先设置相片文件夹或先跑归档流程。"
            )
            return

        imgs = collect_images_recursive(source_folder)
        paths_all: List[str] = list(imgs)
        if not paths_all:
            start = self._dialog_start_dir(
                "watermark_preview", source_folder, kind="photo"
            )
            fp, _ = QFileDialog.getOpenFileName(
                self,
                "选择一张用于预览的图片",
                start,
                file_filter_all_images(),
            )
            if not fp:
                return
            self._remember_dialog_selection("watermark_preview", fp)
            paths_all = [fp]

        nav_state: Dict[str, Any] = {"paths": paths_all, "idx": 0}

        def _current_path() -> str:
            ps = nav_state["paths"]
            i = int(nav_state["idx"])
            return str(ps[i])

        from PyQt5.QtGui import QImage, QPixmap

        dlg = QDialog(self)
        dlg.setWindowTitle("水印预览")
        dlg.resize(1400, 920)
        v = QVBoxLayout(dlg)
        v.setContentsMargins(8, 8, 8, 8)

        nav_row = QHBoxLayout()
        prev_im_btn = QPushButton("上一张")
        next_im_btn = QPushButton("下一张")
        prev_im_btn.setToolTip("上一张 (←)")
        next_im_btn.setToolTip("下一张 (→)")
        nav_pos_label = QLabel()
        nav_pos_label.setMinimumWidth(120)
        nav_pos_label.setAlignment(Qt.AlignCenter)
        nav_row.addWidget(prev_im_btn)
        nav_row.addStretch(1)
        nav_row.addWidget(nav_pos_label)
        nav_row.addStretch(1)
        nav_row.addWidget(next_im_btn)
        v.addLayout(nav_row)

        tools = QHBoxLayout()
        zoom_out_btn = QPushButton("缩小")
        zoom_in_btn = QPushButton("放大")
        fit_btn = QPushButton("适应窗口")
        one_btn = QPushButton("100%")
        tools.addWidget(zoom_out_btn)
        tools.addWidget(zoom_in_btn)
        tools.addWidget(fit_btn)
        tools.addWidget(one_btn)
        tools.addStretch(1)
        v.addLayout(tools)

        sc = QScrollArea(dlg)
        sc.setWidgetResizable(True)
        sc.setMinimumHeight(700)
        holder = QWidget()
        hv = QVBoxLayout(holder)
        img_lb = QLabel()
        img_lb.setAlignment(Qt.AlignCenter)
        zoom_state = {"scale": 1.0}
        pix_state: Dict[str, Any] = {"pix": None}

        def _apply_scaled():
            pix = pix_state.get("pix")
            if pix is None or pix.isNull():
                return
            scale = max(0.1, float(zoom_state["scale"]))
            nw = max(1, int(pix.width() * scale))
            nh = max(1, int(pix.height() * scale))
            img_lb.setPixmap(
                pix.scaled(nw, nh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

        def _fit_to_view():
            pix = pix_state.get("pix")
            if pix is None or pix.isNull():
                return
            vw = max(1, sc.viewport().width() - 16)
            vh = max(1, sc.viewport().height() - 16)
            sx = vw / max(1, pix.width())
            sy = vh / max(1, pix.height())
            zoom_state["scale"] = min(sx, sy, 1.0)
            _apply_scaled()

        # ---- 后台渲染（QThread + Worker，避免 AI 推理阻塞 UI） ----
        render_state: Dict[str, Any] = {"busy": False, "pending": None, "thread": None, "worker": None}

        def _update_nav_ui() -> None:
            n = len(nav_state["paths"])
            i = int(nav_state["idx"])
            busy = bool(render_state["busy"])
            prev_im_btn.setEnabled(not busy and n > 1 and i > 0)
            next_im_btn.setEnabled(not busy and n > 1 and i < n - 1)
            cur = _current_path()
            if busy:
                nav_pos_label.setText(f"渲染中… {i + 1} / {n}  {os.path.basename(cur)}")
            else:
                nav_pos_label.setText(f"{i + 1} / {n}  {os.path.basename(cur)}")

        def _cleanup_render_thread() -> None:
            th = render_state.get("thread")
            wk = render_state.get("worker")
            if wk is not None:
                try:
                    wk.deleteLater()
                except Exception:
                    pass
            if th is not None:
                try:
                    th.quit()
                    th.wait(3000)
                except Exception:
                    pass
                try:
                    th.deleteLater()
                except Exception:
                    pass
            render_state["thread"] = None
            render_state["worker"] = None

        def _on_render_done(pil_img) -> None:
            _cleanup_render_thread()
            render_state["busy"] = False
            if pil_img is None:
                img_lb.setText("渲染失败或无水印内容")
                _update_nav_ui()
                _consume_pending()
                return
            arr = np.array(pil_img.convert("RGB"))
            h, w, _ = arr.shape
            qimg = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            pix_state["pix"] = QPixmap.fromImage(qimg)
            _fit_to_view()
            _update_nav_ui()
            _consume_pending()

        def _on_render_failed(msg: str) -> None:
            _cleanup_render_thread()
            render_state["busy"] = False
            img_lb.setText(f"渲染失败: {msg}")
            _update_nav_ui()
            _consume_pending()

        def _consume_pending() -> None:
            """当前渲染完成后，若用户在期间点了下一张，则继续处理。"""
            pending = render_state.get("pending")
            render_state["pending"] = None
            if pending is not None:
                zoom_state["scale"] = 1.0
                _start_render(idx=int(pending))

        def _start_render(idx: Optional[int] = None) -> None:
            if idx is not None:
                nav_state["idx"] = idx
            if render_state["busy"]:
                # 当前正在渲染，记录 pending（取最新请求）
                render_state["pending"] = int(nav_state["idx"])
                return
            render_state["busy"] = True
            _update_nav_ui()
            opts = self._build_watermark_options()
            wk = _WatermarkRenderWorker(_current_path(), source_folder, opts)
            th = QThread()
            wk.moveToThread(th)
            th.started.connect(wk.run)
            wk.finished.connect(_on_render_done)
            wk.failed.connect(_on_render_failed)
            wk.finished.connect(th.quit)
            wk.failed.connect(th.quit)
            th.finished.connect(wk.deleteLater)
            th.finished.connect(th.deleteLater)
            render_state["thread"] = th
            render_state["worker"] = wk
            th.start()

        def _do_refresh() -> None:
            _start_render()

        def _step_image(delta: int) -> None:
            n = len(nav_state["paths"])
            if n <= 1:
                return
            ni = max(0, min(n - 1, int(nav_state["idx"]) + int(delta)))
            if ni == int(nav_state["idx"]):
                return
            zoom_state["scale"] = 1.0
            nav_state["idx"] = ni
            _update_nav_ui()
            _start_render()

        prev_im_btn.clicked.connect(lambda: _step_image(-1))
        next_im_btn.clicked.connect(lambda: _step_image(1))
        _sc_prev = QShortcut(QKeySequence(Qt.Key_Left), dlg)
        _sc_prev.activated.connect(lambda: _step_image(-1))
        _sc_next = QShortcut(QKeySequence(Qt.Key_Right), dlg)
        _sc_next.activated.connect(lambda: _step_image(1))

        zoom_in_btn.clicked.connect(
            lambda: (
                zoom_state.__setitem__("scale", zoom_state["scale"] * 1.15),
                _apply_scaled(),
            )
        )
        zoom_out_btn.clicked.connect(
            lambda: (
                zoom_state.__setitem__("scale", zoom_state["scale"] / 1.15),
                _apply_scaled(),
            )
        )
        fit_btn.clicked.connect(_fit_to_view)
        one_btn.clicked.connect(
            lambda: (zoom_state.__setitem__("scale", 1.0), _apply_scaled())
        )
        hv.addWidget(img_lb)
        sc.setWidget(holder)
        v.addWidget(sc, 1)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        v.addWidget(btns)

        # 对话框关闭时清理后台线程，避免泄露
        dlg.finished.connect(lambda *_: _cleanup_render_thread())

        _update_nav_ui()
        _start_render()

        dlg.exec_()
    
    def _location_text(self) -> str:
        return self.location_input.currentText().strip()

    def _reload_location_history_combo(self, current: str = "") -> None:
        """用已保存的地址刷新下拉列表，并保持输入框里的文字。"""
        combo = self.location_input
        text = current if current is not None else combo.currentText()
        self._location_history_busy = True
        try:
            combo.blockSignals(True)
            line = combo.lineEdit()
            if line is not None:
                line.blockSignals(True)
            combo.clear()
            for rec in load_location_history():
                combo.addItem(rec["name"])
            combo.setEditText(text)
        finally:
            line = combo.lineEdit()
            if line is not None:
                line.blockSignals(False)
            combo.blockSignals(False)
            self._location_history_busy = False

    def _seed_current_location_history(self) -> None:
        """把当前配置里的地址补进历史，方便第一次打开就能下拉选到。"""
        name = (self.config.get("location_name") or "").strip()
        if not name or lookup_location(name):
            return
        try:
            lat = float(self.config.get("gps_latitude"))
            lon = float(self.config.get("gps_longitude"))
        except (TypeError, ValueError):
            return
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return
        remember_location(
            name,
            lat,
            lon,
            str(self.config.get("province") or ""),
            str(self.config.get("city") or ""),
        )

    def _coords_match_saved(self, rec: Dict) -> bool:
        try:
            lat = float(self.lat_input.text().strip())
            lon = float(self.lon_input.text().strip())
        except ValueError:
            return False
        return abs(lat - float(rec["lat"])) < 1e-5 and abs(lon - float(rec["lon"])) < 1e-5

    def _apply_saved_location(self, rec: Dict, *, announce: bool = True) -> None:
        """用历史记录填入经纬度与省市，不联网。"""
        if self._location_history_busy:
            return
        name = str(rec.get("name") or "").strip()
        lat = float(rec["lat"])
        lon = float(rec["lon"])
        province = str(rec.get("province") or "").strip()
        city = str(rec.get("city") or "").strip()
        self._location_history_busy = True
        try:
            self.lat_input.setText(f"{lat:.6f}")
            self.lon_input.setText(f"{lon:.6f}")
            self.province_city_display.setText(f"{province} {city}".strip())
            self.config["gps_latitude"] = lat
            self.config["gps_longitude"] = lon
            self.config["location_name"] = name
            self.config["province"] = province or None
            self.config["city"] = city or None
            self.location_input.setEditText(name)
        finally:
            self._location_history_busy = False
        remember_location(name, lat, lon, province, city)
        self._reload_location_history_combo(name)
        self._save_config()
        if announce:
            place = f"{province} {city}".strip()
            extra = f"，{place}" if place else ""
            self.add_log(
                f"✓ 已选用历史位置: {name} -> 纬度: {lat:.6f}, 经度: {lon:.6f}{extra}"
            )

    def _needs_saved_location(self, rec: Dict) -> bool:
        name = str(rec.get("name") or "").strip()
        return (not self._coords_match_saved(rec)) or self.config.get("location_name") != name

    def _on_location_history_picked(self, index) -> None:
        if self._location_history_busy:
            return
        if isinstance(index, int):
            if index < 0:
                return
            name = self.location_input.itemText(index).strip()
        else:
            name = str(index or "").strip()
        rec = lookup_location(name)
        if rec and self._needs_saved_location(rec):
            self._apply_saved_location(rec)

    def _on_location_edit_finished(self) -> None:
        """离开输入框：历史地址直接填入；新地址才查询。"""
        if self._location_history_busy:
            return
        name = self._location_text()
        if not name:
            return
        rec = lookup_location(name)
        if rec:
            if self._needs_saved_location(rec):
                self._apply_saved_location(rec)
            return
        self._query_location_gps()

    def _get_gps_coords(self):
        """从经纬度输入框安全读取坐标，超出范围则弹出提示并返回 None"""
        try:
            lat = float(self.lat_input.text().strip())
            lon = float(self.lon_input.text().strip())
        except ValueError:
            QMessageBox.warning(self, "输入错误", "经纬度必须是有效数字")
            return None, None
        if not (-90 <= lat <= 90):
            QMessageBox.warning(self, "输入错误", "纬度必须在 -90 ~ 90 之间")
            return None, None
        if not (-180 <= lon <= 180):
            QMessageBox.warning(self, "输入错误", "经度必须在 -180 ~ 180 之间")
            return None, None
        return lat, lon

    def _query_location_gps(self):
        """查询地址的 GPS。已保存的地址直接填入，新地址联网查询后自动保存。"""
        if self._location_history_busy:
            return
        location_name = self._location_text()
        if not location_name:
            return

        saved = lookup_location(location_name)
        if saved:
            self._apply_saved_location(saved)
            return

        try:
            result = geocode_location(location_name)
            if result:
                lat, lon = result
                self.lat_input.setText(f"{lat:.6f}")
                self.lon_input.setText(f"{lon:.6f}")

                self.config['gps_latitude'] = lat
                self.config['gps_longitude'] = lon
                self.config['location_name'] = location_name

                self._update_province_city(lat, lon)
                remember_location(
                    location_name,
                    lat,
                    lon,
                    str(self.config.get("province") or ""),
                    str(self.config.get("city") or ""),
                )
                self._reload_location_history_combo(location_name)
                self._save_config()

                self.add_log(f"✓ 查询成功: {location_name} -> 纬度: {lat:.6f}, 经度: {lon:.6f}")
            else:
                QMessageBox.warning(self, "查询失败", f"无法找到 '{location_name}' 的GPS坐标")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"查询失败: {str(e)}")
    
    def _update_province_city(self, lat, lon):
        """根据经纬度更新省市信息"""
        try:
            from detect_bird_and_eye import locate_province, locate_city
            
            province = locate_province(lon, lat)
            if province:
                city = locate_city(lon, lat, province)
                self.config['province'] = province
                self.config['city'] = city
                
                # 更新省市显示
                province_city_text = f"{province} {city}" if city else province
                self.province_city_display.setText(province_city_text)
                self.add_log(f"✓ 定位到: {province_city_text}")
            else:
                self.province_city_display.setText("未知")
                self.config['province'] = None
                self.config['city'] = None
        except Exception as e:
            self.province_city_display.setText("定位失败")
            self.add_log(f"⚠ 省市定位失败: {e}")

    @staticmethod
    def _format_duration_hms(total_sec: float) -> str:
        """将秒数格式化为中文可读时长（用于界面显示）。"""
        s = int(max(0, round(total_sec)))
        if s < 60:
            return f"{s}秒"
        m, s = s // 60, s % 60
        if m < 60:
            return f"{m}分{s}秒" if s else f"{m}分钟"
        h, m = m // 60, m % 60
        out = f"{h}小时"
        if m:
            out += f"{m}分"
        if s:
            out += f"{s}秒"
        return out

    def _reset_eta_model(self) -> None:
        self._eta_phases = []
        self._flow_eta = FlowEtaEstimator()
        self._eta_phase_rates: Dict[str, Optional[float]] = {}
        self._eta_phase_t0: Dict[str, Optional[float]] = {}
        self._eta_phase_done: Dict[str, int] = {}
        self._eta_phase_total: Dict[str, int] = {}
        self._eta_species_t0 = None
        self._eta_species_done = 0
        self._eta_species_total = 0
        self._ema_sec_per_species = None

    def _persist_eta_learned(self) -> None:
        est = getattr(self, "_flow_eta", None)
        if est is None or not getattr(est, "learned", None):
            return
        try:
            self.config["_eta_learned"] = est.learned_for_config(self.config)
        except Exception:
            pass

    def _compute_eta_remaining_sec(self) -> Optional[float]:
        est = getattr(self, "_flow_eta", None)
        if est is None or not est.phases:
            return None
        return float(est.remaining_sec())

    def _on_dxo_decision_required(self, info: Dict[str, Any]) -> None:
        """DxO 调用失败时弹窗，等待用户选择后续处理方式。"""
        worker = self.sender()
        if worker is None or not hasattr(worker, "set_dxo_decision"):
            worker = getattr(self, "_species_batch_thread", None)
        if worker is None or not hasattr(worker, "set_dxo_decision"):
            worker = getattr(self, "worker_thread", None)
        if worker is None or not hasattr(worker, "set_dxo_decision"):
            return
        if not bool(getattr(worker, "is_running", False)):
            worker.set_dxo_decision("cancel")
            return

        reason = str(info.get("reason") or "未知原因")
        pending = int(info.get("pending", 0))
        total = int(info.get("total", 0))
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("DxO PureRAW 调用失败")
        box.setText(
            "DxO PureRAW 没有完成这批 RAW 的降噪，"
            "程序已暂停，等待你决定后续处理方式。\n\n"
            f"原因：{reason}\n"
            f"缺少 DxO 输出的 RAW：{pending}/{total} 张"
        )
        box.setInformativeText(
            "建议：先在 DxO PureRAW 窗口中把这批 RAW 处理并导出，"
            "再回来选择第 1 项继续，识别效果最好。\n"
            "Topaz 批量处理可作为替代；内置 JPEG 画质明显较差，"
            "仅在不得已时使用。"
        )
        retry_btn = box.addButton(
            "1. 已在 DxO 中处理完成，继续", QMessageBox.AcceptRole
        )
        topaz_btn = box.addButton(
            "2. 改用 Topaz 批量处理", QMessageBox.ActionRole
        )
        jpeg_btn = box.addButton(
            "3. 使用内置 JPEG（画质较差）", QMessageBox.DestructiveRole
        )
        cancel_btn = box.addButton(
            "4. 取消本次处理", QMessageBox.RejectRole
        )
        box.setDefaultButton(retry_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_btn:
            decision = "cancel"
        elif clicked is topaz_btn:
            decision = "topaz"
        elif clicked is jpeg_btn:
            decision = "jpeg"
        elif clicked is retry_btn:
            decision = "retry"
        else:
            decision = "cancel"
        worker.set_dxo_decision(decision)

    def _on_eta_checkpoint(self, d: Dict[str, Any]) -> None:
        kind = d.get("kind")
        est = getattr(self, "_flow_eta", None)
        if est is None:
            est = FlowEtaEstimator()
            self._flow_eta = est
        if kind == "start":
            self._reset_eta_model()
            self._flow_eta = FlowEtaEstimator.from_start(
                list(d.get("phases") or []),
                n_images=int(d.get("n_images") or 0),
                n_species_expected=int(d.get("n_species_expected") or 0),
                burst_sec_per=d.get("burst_sec_per"),
                species_sec_per=d.get("species_sec_per"),
                keep_ratio=float(d.get("burst_keep_ratio") or 0.2),
                keep_min=int(d.get("burst_keep_min") or 2),
            )
            self._eta_phases = self._flow_eta.phases
            return
        est = self._flow_eta
        if kind == "phase_begin":
            name = str(d.get("phase") or "")
            if name:
                est.phase_begin(name)
            return
        if kind == "phase_done":
            name = str(d.get("phase") or "")
            if name:
                est.phase_done(name)
                self._persist_eta_learned()
            return
        if kind == "phase_tick":
            name = str(d.get("phase") or "")
            if name:
                est.phase_tick(
                    name,
                    int(d.get("done", 0)),
                    max(1, int(d.get("total", 1))),
                )
            return
        if kind == "burst_result":
            est.burst_result(
                int(d.get("total") or 0),
                int(d.get("kept") or 0),
            )
            return
        if kind == "species_begin":
            n = int(d.get("n", 0))
            est.species_begin(n)
            self._eta_species_total = n
            self._eta_species_done = 0
            return
        if kind == "species_tick":
            done = int(d.get("done", 0))
            total = max(1, int(d.get("total", 1)))
            est.phase_tick("species", done, total)
            self._eta_species_done = done
            self._eta_species_total = total

    def _refresh_process_time_labels(self):
        """已用时间 + 预计剩余（分阶段先验，连拍/识别按各自张数与速度校正）。"""
        if self._process_start_monotonic is None:
            return
        elapsed = time.monotonic() - self._process_start_monotonic
        self._elapsed_label.setText(f"已用时间：{self._format_duration_hms(elapsed)}")
        rem = self._compute_eta_remaining_sec()
        if rem is not None:
            if rem > 86400 * 7:
                self._eta_label.setText("预计剩余：>7天")
            else:
                self._eta_label.setText(f"预计剩余：{self._format_duration_hms(rem)}")
            return
        p = self.progress_bar.value()
        if p <= 0:
            self._eta_label.setText("预计剩余：—")
        elif p >= 100:
            self._eta_label.setText("预计剩余：0秒")
        else:
            remaining = elapsed * (100.0 - float(p)) / float(p)
            if remaining > 86400 * 7:
                self._eta_label.setText("预计剩余：>7天")
            else:
                self._eta_label.setText(f"预计剩余：{self._format_duration_hms(remaining)}")

    def _idle_process_time_labels(self):
        self._elapsed_label.setText("已用时间：—")
        self._eta_label.setText("预计剩余：—")

    @staticmethod
    def _count_images_in_screened(output_folder: str) -> int:
        screened = os.path.join(output_folder.strip(), "Screened_images")
        return len(_collect_image_paths_under(screened))

    def _on_burst_detection_toggled(self, checked: bool):
        """关闭连拍检测时禁用连拍相关参数。"""
        en = checked
        self.time_threshold_input.setEnabled(en)
        self.burst_keep_ratio_input.setEnabled(en)
        self.burst_keep_min_input.setEnabled(en)
        self.use_bird_detection_checkbox.setEnabled(en)
        self.bird_detect_mode_combo.setEnabled(
            en and self.use_bird_detection_checkbox.isChecked()
        )
        self.use_eye_detection_checkbox.setEnabled(
            en and self.use_bird_detection_checkbox.isChecked()
        )
        self.use_fast_mode_checkbox.setEnabled(en)
        self.fast_mode_sample_ratio_input.setEnabled(
            en and self.use_fast_mode_checkbox.isChecked()
        )

    def _on_bird_detection_toggled(self, checked: bool):
        """鸟眼检测依赖鸟体检测。"""
        can_eye = (
            checked and self.enable_burst_detection_checkbox.isChecked()
        )
        self.use_eye_detection_checkbox.setEnabled(can_eye)
        self.bird_detect_mode_combo.setEnabled(
            checked and self.enable_burst_detection_checkbox.isChecked()
        )
        if not can_eye:
            self.use_eye_detection_checkbox.setChecked(False)

    def start_processing(self):
        """开始处理（异常兜底：槽函数里未捕获的异常会让 PyQt5 直接 abort，
        表现为窗口闪退；多机同步的配置常带有本机不存在的路径，这里统一提示）"""
        try:
            self._start_processing_impl()
        except Exception:
            detail = traceback.format_exc()
            last_line = detail.strip().splitlines()[-1] if detail.strip() else "未知错误"
            try:
                self.add_log(f"✗ 启动失败：{last_line}")
            except Exception:
                pass
            QMessageBox.critical(
                self,
                "启动失败",
                "启动处理时发生错误（常见原因：配置里的路径来自其他电脑）：\n\n"
                f"{last_line}\n\n详细信息：\n{detail}",
            )

    def _start_processing_impl(self):
        """开始处理的实际实现"""
        if (
            self._species_batch_thread is not None
            and self._species_batch_thread.isRunning()
        ):
            QMessageBox.information(
                self, "提示", "单独裁切识别正在运行，请等待结束后再启动主流程。"
            )
            return
        self._sync_config_from_ui()
        output_folder = self.config["output_folder"].strip()
        if not output_folder or not self.config.get("crop_output_folder", "").strip():
            QMessageBox.warning(
                self,
                "提示",
                "请填写「输出根目录」（推荐），或在留空根目录时填写「输出文件夹」与「分类归档文件夹」。",
            )
            self._save_config()
            return
        burst_on = self.config["enable_burst_detection"]
        need_species = self.config["enable_species_detection"]
        need_track = self.config.get("enable_track_map_auto", False)
        need_export = self.config.get("enable_record_export_auto", False)
        class_dir = (self.config.get("crop_output_folder") or "").strip()

        if (need_track or need_export) and class_dir and not os.path.isdir(class_dir):
            QMessageBox.warning(
                self,
                "提示",
                "轨迹图 / 观鸟记录导出需要有效的「分类归档」目录。\n\n"
                f"当前路径不存在：\n{class_dir}\n\n"
                "请先完成物种识别归档，或在本工具卡片中指定已有归档目录。",
            )
            self._save_config()
            return

        if not burst_on and need_species:
            if self._count_images_in_screened(output_folder) < 1:
                QMessageBox.warning(
                    self,
                    "提示",
                    "连拍处理未加入主流程时，物种识别将只处理输出文件夹下的 "
                    "Screened_images 中的已筛选照片。\n\n"
                    "当前该目录下没有图片，请先运行一次连拍流程生成筛选结果，"
                    "或在连拍处理中勾选「加入主流程」。",
                )
                self._save_config()
                return

        need_image_folder = burst_on or self.config["enable_gps_write"]
        if self.config["enable_watermark_generation"] and not self.config.get(
            "watermark_input_folder", ""
        ):
            need_image_folder = True
        if need_image_folder and not self.config.get("image_folder"):
            QMessageBox.warning(self, "提示", "请选择图片文件夹")
            self._save_config()
            return

        n_eta = _count_images_for_eta(
            self.config.get("image_folder", ""),
            self.config.get("dual_format_mode", "off"),
        )
        if not burst_on and need_species:
            n_eta = max(
                n_eta,
                self._count_images_in_screened(output_folder),
            )
        self.config["_eta_image_estimate"] = n_eta

        if self.config.get("enable_gps_write"):
            if self.config.get("gps_write_mode", "fixed") == "gpx":
                if not _config_gpx_paths(self.config):
                    QMessageBox.warning(
                        self,
                        "提示",
                        "主流程 GPS 已选「GPX 按拍摄时间」，请先添加有效 GPX 文件。",
                    )
                    self._save_config()
                    return
            else:
                lat, lon = self._get_gps_coords()
                if lat is None:
                    self._save_config()
                    return
                self.config["gps_latitude"] = lat
                self.config["gps_longitude"] = lon
        else:
            try:
                self.config["gps_latitude"] = float(self.lat_input.text().strip())
                self.config["gps_longitude"] = float(self.lon_input.text().strip())
            except ValueError:
                pass
        
        # 创建输出文件夹
        # 多机同步时配置常带有本机不存在的路径：核心目录失败则提示后返回，
        # 可选目录（水印）失败只记日志并跳过，避免异常冒泡导致窗口闪退。
        core_dirs = (
            ("输出文件夹（Screened）", self.config.get("output_folder")),
            ("分类归档文件夹", self.config.get("crop_output_folder")),
            ("报告文件夹", _reports_dir_from_config(self.config)),
        )
        bad_dirs = []
        for label, path in core_dirs:
            path = str(path or "").strip()
            if not path:
                continue
            try:
                Path(path).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                bad_dirs.append(f"• {label}：{path}\n    {exc}")
        if bad_dirs:
            self._save_config()
            QMessageBox.warning(
                self,
                "路径不可用",
                "以下输出目录无法创建，通常是配置来自其他电脑：\n\n"
                + "\n".join(bad_dirs)
                + "\n\n请在界面上改成这台电脑上可用的路径后重试。",
            )
            return

        wm_dir = str(self.config.get("watermark_output_folder") or "").strip()
        if wm_dir and self.config.get("enable_watermark_generation"):
            try:
                Path(wm_dir).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self.add_log(f"⚠ 水印输出目录不可用，本次跳过水印：{wm_dir}（{exc}）")
                self.config["enable_watermark_generation"] = False
        
        # 保存配置
        self._save_config()
        
        # 启动工作线程
        self.worker_thread = WorkerThread(self.config)
        self.worker_thread.progress_updated.connect(self.update_progress)
        self.worker_thread.status_updated.connect(self.update_status)
        self.worker_thread.error_occurred.connect(self.handle_error)
        self.worker_thread.finished.connect(self.processing_finished)
        self.worker_thread.eta_checkpoint.connect(self._on_eta_checkpoint)
        self.worker_thread.dxo_decision_required.connect(
            self._on_dxo_decision_required
        )
        
        # 更新UI状态
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_log.clear()
        self.stats_table.setRowCount(0)
        self._idle_process_time_labels()
        self._reset_eta_model()
        self._process_start_monotonic = time.monotonic()
        self._process_time_timer.start()
        
        self.add_log("开始处理，请稍候...")
        self.worker_thread.start()
        self._refresh_process_time_labels()
    
    def stop_processing(self):
        """停止处理（异步：设置标志位后立即返回，UI 不阻塞；
        worker 线程在下一个检查点退出后通过 finished 信号触发 processing_finished 统一清理）"""
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.add_log("✗ 正在中止处理，等待当前步骤完成...")
            self.stop_btn.setEnabled(False)  # 防止重复点击
            # 开始按钮保持禁用，直到 processing_finished 被调用
            # UI 状态（计时器、elapsed、eta、按钮）由 processing_finished 统一清理
            return
        if self._image_clean_thread is not None and self._image_clean_thread.isRunning():
            self._image_clean_thread.stop()
            self.add_log("✗ 正在中止图片清洗，等待当前图片处理完...")
            self.stop_btn.setEnabled(False)  # 防止重复点击；结束后由完成回调恢复
            return
        if (
            self._species_batch_thread is not None
            and self._species_batch_thread.isRunning()
        ):
            self._species_batch_thread.stop()
            self.add_log("✗ 正在中止单独裁切识别，等待当前图片完成...")
            self.stop_btn.setEnabled(False)
    
    def update_progress(self, value: int):
        """更新进度条"""
        self.progress_bar.setValue(value)
        self._refresh_process_time_labels()
    
    def update_status(self, message: str):
        """更新状态信息"""
        self.add_log(message)
    
    def handle_error(self, error_msg: str):
        """处理错误"""
        self.add_log(f"❌ 错误: {error_msg}")
        self._process_time_timer.stop()
        if self._process_start_monotonic is not None:
            elapsed = time.monotonic() - self._process_start_monotonic
            self._elapsed_label.setText(f"已用时间：{self._format_duration_hms(elapsed)}")
        self._process_start_monotonic = None
        self._eta_label.setText("预计剩余：—")
        self._reset_eta_model()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        try:
            self._sync_config_from_ui()
            self._save_config()
        except Exception as e:
            print(f"出错后保存配置失败: {e}")
        QMessageBox.critical(self, "处理出错", error_msg)
    
    def processing_finished(self, results: Dict):
        """处理完成（或已中止）"""
        aborted = bool(results.get("_aborted", False))
        self.add_log("\n" + "=" * 60)
        self.add_log("✓ 处理已中止" if aborted else "✓ 处理完成！")
        self.add_log("=" * 60)

        if not aborted:
            self.stats_table.setRowCount(0)
            for i, (key, value) in enumerate(
                _build_processing_stats(results, self.config)
            ):
                self.stats_table.insertRow(i)
                self.stats_table.setItem(i, 0, QTableWidgetItem(str(key)))
                self.stats_table.setItem(i, 1, QTableWidgetItem(str(value)))

            path_lines = _build_output_path_logs(results, self.config)
            if path_lines:
                self.add_log("")
                for line in path_lines:
                    self.add_log(line)

        # 恢复UI状态
        self._process_time_timer.stop()
        if self._process_start_monotonic is not None:
            elapsed = time.monotonic() - self._process_start_monotonic
            suffix = "（已中止）" if aborted else ""
            self._elapsed_label.setText(
                f"已用时间：{self._format_duration_hms(elapsed)}{suffix}"
            )
        self._process_start_monotonic = None
        self._eta_label.setText("预计剩余：—" if aborted else "预计剩余：0秒")
        self._persist_eta_learned()
        self._reset_eta_model()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        try:
            self._sync_config_from_ui()
            self._save_config()
            if not aborted:
                self._refresh_track_map_path_ui()
        except Exception as e:
            print(f"完成后保存配置失败: {e}")
        if aborted:
            return
        done_parts: List[str] = []
        flags = results.get("_flow_flags") or _flow_enabled_flags(self.config)
        if "total_images" in results:
            done_parts.append("连拍筛选")
        if "crop_result" in results:
            done_parts.append("物种归档")
        if "track_map" in results:
            done_parts.append("轨迹图")
        if "record_export" in results:
            done_parts.append("观鸟记录导出")
        if "watermark_result" in results:
            done_parts.append("水印")
        summary = "、".join(done_parts) if done_parts else "主流程"
        QMessageBox.information(
            self,
            "处理完成",
            f"{summary} 已完成。\n请查看右侧日志与输出路径。",
        )
        tm_written = results.get("track_map")
        if isinstance(tm_written, dict):
            alert = format_key_place_alerts(tm_written)
            if alert:
                QMessageBox.warning(self, "关键地点提示", alert)
    
    def add_log(self, message: str):
        """添加日志信息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        self.status_log.append(log_message)
        
        # 自动滚动到底部
        cursor = self.status_log.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.status_log.setTextCursor(cursor)
    
    def clear_log(self):
        """清空日志"""
        self.status_log.clear()

    def _sync_config_from_ui(self) -> None:
        """把当前界面上的选项全部写回 self.config（与「开始处理」写入项保持一致）。"""
        self.config["image_folder"] = self.image_folder_input.text().strip()
        _df = self.dual_format_combo.currentData()
        if _df:
            self.config["dual_format_mode"] = str(_df)
        root = self.output_root_input.text().strip()
        self.config["output_root_folder"] = root
        img = self.config["image_folder"]
        if root:
            slug = _session_slug_from_image_folder(img)
            self.config["output_folder"] = os.path.join(root, f"screened_{slug}")
            self.config["crop_output_folder"] = os.path.join(
                root, f"classification_{slug}"
            )
            self.config["reports_output_folder"] = os.path.join(root, "reports")
        else:
            self.config["output_folder"] = self.output_folder_input.text().strip()
            self.config["crop_output_folder"] = self.crop_folder_input.text().strip()
            self.config.pop("reports_output_folder", None)
        self.config["enable_gps_write"] = self.gps_write_checkbox.isChecked()
        self.config["location_name"] = self._location_text()
        try:
            lat = float(self.lat_input.text().strip())
            if -90.0 <= lat <= 90.0:
                self.config["gps_latitude"] = lat
        except ValueError:
            pass
        try:
            lon = float(self.lon_input.text().strip())
            if -180.0 <= lon <= 180.0:
                self.config["gps_longitude"] = lon
        except ValueError:
            pass
        self.config["time_threshold"] = float(self.time_threshold_input.value())
        self.config["burst_keep_ratio"] = float(self.burst_keep_ratio_input.value())
        self.config["burst_keep_min"] = int(self.burst_keep_min_input.value())
        self.config["keep_top_n"] = int(self.config["burst_keep_min"])
        self.config["focus_score_weight"] = float(self.focus_score_weight_input.value())
        self.config["area_score_weight"] = float(self.area_score_weight_input.value())
        self.config["enable_burst_detection"] = (
            self.enable_burst_detection_checkbox.isChecked()
        )
        self.config["use_bird_detection"] = self.use_bird_detection_checkbox.isChecked()
        self.config["bird_detect_mode"] = normalize_bird_detect_mode(
            self.bird_detect_mode_combo.currentData()
        )
        self.config["use_eye_detection"] = (
            self.use_eye_detection_checkbox.isChecked()
            and self.config["use_bird_detection"]
        )
        self.config["use_fast_mode"] = self.use_fast_mode_checkbox.isChecked()
        self.config["fast_mode_sample_ratio"] = float(
            self.fast_mode_sample_ratio_input.value()
        )
        self.config["enable_species_detection"] = (
            self.enable_species_checkbox.isChecked()
        )
        self.config["enable_image_clean_before_species"] = (
            self.image_clean_before_species_checkbox.isChecked()
        )
        self.config["image_clean_remove_blurry"] = (
            self.image_clean_blurry_checkbox.isChecked()
        )
        self.config["image_clean_dedupe"] = (
            self.image_clean_dedupe_checkbox.isChecked()
        )
        self.config["image_clean_min_clarity"] = int(
            self.image_clean_clarity_slider.value()
        )
        self.config["image_clean_dup_similarity"] = int(
            self.image_clean_dup_slider.value()
        )
        self.config["image_clean_folder"] = (
            self.image_clean_folder_input.text().strip()
        )
        self.config["species_input_folder"] = (
            self.species_input_folder_input.text().strip()
        )
        _apply_gui_flow_policy(self.config)
        self.config["enable_watermark_generation"] = (
            self.enable_watermark_checkbox.isChecked()
        )
        self.config["watermark_input_folder"] = (
            self.wm_input_folder_input.text().strip()
        )
        self.config["watermark_output_folder"] = (
            self.wm_output_folder_input.text().strip()
        )
        self.config["wm_logo_path"] = self.wm_logo_input.text().strip()
        self.config["wm_enable_location"] = self.wm_location_checkbox.isChecked()
        self.config["wm_location_text"] = self.wm_location_text_input.text().strip()
        self.config["wm_use_gps_city"] = self.wm_use_gps_city_checkbox.isChecked()
        self.config["wm_enable_date"] = self.wm_date_checkbox.isChecked()
        self.config["wm_enable_species"] = self.wm_species_checkbox.isChecked()
        self.config["wm_enable_camera"] = self.wm_camera_checkbox.isChecked()
        self.config["wm_random_per_species"] = (
            self.wm_random_per_species_checkbox.isChecked()
        )
        self.config["wm_random_per_species_count"] = int(
            self.wm_random_per_species_count.value()
        )
        self.config["wm_collage_mode"] = normalize_collage_mode(
            self.wm_collage_combo.currentData()
        )
        self.config["wm_collage_allow_one_all"] = (
            self.wm_collage_one_all_checkbox.isChecked()
        )
        self.config["wm_collage_multi_species"] = (
            self.wm_collage_multi_checkbox.isChecked()
        )
        self.config["wm_logo_width_ratio"] = float(
            self.wm_logo_width_ratio_input.value()
        )
        self.config["wm_watermark_style"] = (
            "inline"
            if self.wm_style_combo.currentIndex() == 1
            else "frame"
        )
        self.config["wm_enable_ai_exposure"] = (
            self.wm_ai_exposure_checkbox.isChecked()
        )
        self.config["wm_ai_exposure_strength"] = (
            self.wm_ai_exposure_slider.value() / 100.0
        )
        self.config["wm_enable_ai_denoise"] = (
            self.wm_ai_denoise_checkbox.isChecked()
        )
        self.config["wm_enable_ai_sharpen"] = (
            self.wm_ai_sharpen_checkbox.isChecked()
        )
        _wm_ai_dn_model = str(
            self.wm_ai_denoise_model_combo.currentData() or "realesrgan"
        )
        self.config["wm_ai_denoise_model"] = _wm_ai_dn_model
        self.config["wm_ai_denoise_strength"] = (
            self.wm_ai_denoise_slider.value() / 100.0
        )
        self.config["wm_ai_sharpen_strength"] = (
            self.wm_ai_sharpen_slider.value() / 100.0
        )
        self.config["use_local_model"] = self.local_model_radio.isChecked()
        _lsm = self.local_species_model_combo.currentData()
        if _lsm:
            self.config["local_species_model"] = _lsm
        self.config["species_conf_threshold_enabled"] = (
            self.min_species_threshold_enable_checkbox.isChecked()
        )
        self.config["min_species_accept_confidence"] = float(
            self.min_species_conf_input.value()
        )
        if hasattr(self, "dxo_pureraw_checkbox"):
            self.config["enable_dxo_pureraw"] = (
                self.dxo_pureraw_checkbox.isChecked()
            )
        _geo = self.species_geo_mode_combo.currentData()
        if _geo:
            self.config["species_geo_mode"] = normalize_species_geo_mode(_geo)
        self.config["enable_record_export_auto"] = (
            self.enable_record_export_auto_checkbox.isChecked()
        )
        self.config["record_export_classification_folder"] = (
            self.record_export_class_input.text().strip()
        )
        self.config["record_export_output_folder"] = (
            self.record_export_out_input.text().strip()
        )
        self.config["record_export_ebird"] = (
            self.record_export_ebird_checkbox.isChecked()
        )
        self.config["record_export_birdreport"] = (
            self.record_export_birdreport_checkbox.isChecked()
        )
        self.config["record_export_count_individuals"] = (
            self.record_export_count_individuals_checkbox.isChecked()
        )
        self.config["record_export_time_minutes"] = float(
            getattr(self, "_record_export_individual_time_minutes", 120.0)
        )
        self.config["record_export_spatial_km"] = float(
            getattr(self, "_record_export_spatial_km", 0.1)
        )
        self.config["record_export_ebird_country"] = (
            self.record_export_country_input.text().strip() or "CN"
        )
        self.config["record_export_ebird_state"] = (
            self.record_export_state_input.text().strip() or "FJ"
        )
        self._sync_gpx_paths_to_config()
        self.config["gpx_apply_to_screened"] = (
            self.gpx_apply_screened_checkbox.isChecked()
        )
        self.config["enable_track_map_auto"] = (
            self.enable_track_map_auto_checkbox.isChecked()
        )
        self.config["track_map_use_gpx"] = self.track_map_use_gpx_checkbox.isChecked()
        self.config["track_map_use_exif"] = (
            self.track_map_use_exif_checkbox.isChecked()
        )
        _ts = self.track_map_source_combo.currentData()
        if _ts:
            self.config["track_map_photo_source"] = _ts
        if hasattr(self, "track_map_folder_override_input"):
            self.config["track_map_photo_folder_override"] = (
                self.track_map_folder_override_input.text().strip()
            )
        self.config["track_map_radius_km"] = float(
            self.track_map_radius_input.value()
        )
        self.config["track_map_include_elevation"] = (
            self.track_map_elevation_checkbox.isChecked()
        )
        self.config["track_map_adaptive_rotate"] = (
            self.track_map_adaptive_rotate_checkbox.isChecked()
        )
        _bm = self.track_map_basemap_combo.currentData()
        if _bm:
            self.config["track_map_basemap_style"] = _bm
        self.config["track_map_show_key_places"] = (
            self.track_map_show_places_checkbox.isChecked()
        )
        self.config["track_map_key_places"] = (
            self.track_map_key_places_input.text().strip()
        )
        self.config["track_map_hide_common_species"] = (
            self.track_map_hide_common_checkbox.isChecked()
        )
        self.config["gpx_match_exif_tz"] = self._gpx_match_exif_tz()
        self.config["gpx_match_gpx_tz"] = self._gpx_match_gpx_tz()
        self.config["gps_write_mode"] = (
            "gpx" if self.gps_mode_gpx_radio.isChecked() else "fixed"
        )

    def _save_config(self):
        """保存配置到文件"""
        config_file = Path(__file__).parent / 'gui_config.json'
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存配置失败: {e}")
    
    def _load_config(self):
        """从文件加载配置"""
        config_file = Path(__file__).parent / 'gui_config.json'
        if config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    saved_config = json.load(f)
                    self.config.update(saved_config)
                    if 'burst_keep_min' not in saved_config and 'keep_top_n' in saved_config:
                        self.config['burst_keep_min'] = saved_config['keep_top_n']
                    if 'burst_keep_ratio' not in saved_config:
                        self.config['burst_keep_ratio'] = 0.2
                    if 'fast_mode_sample_ratio' not in saved_config:
                        self.config['fast_mode_sample_ratio'] = 0.5
                    self.config['bird_detect_mode'] = normalize_bird_detect_mode(
                        saved_config.get('bird_detect_mode', 'normal')
                    )
                    if 'use_local_model' not in saved_config:
                        self.config['use_local_model'] = True
                    if 'local_species_model' not in saved_config:
                        self.config['local_species_model'] = LOCAL_SPECIES_MODEL_MNV4S
                    else:
                        self.config['local_species_model'] = normalize_local_species_model(
                            self.config['local_species_model']
                        )
                    if 'enable_species_detection' not in saved_config:
                        self.config['enable_species_detection'] = self.config.get(
                            'enable_crop', True
                        )
                    if 'species_conf_threshold_enabled' not in saved_config:
                        self.config['species_conf_threshold_enabled'] = False
                    if 'species_geo_mode' not in saved_config:
                        if saved_config.get('use_geo_constraint') is False:
                            self.config['species_geo_mode'] = SPECIES_GEO_MODE_NONE
                        else:
                            self.config['species_geo_mode'] = SPECIES_GEO_MODE_AUTO
                    else:
                        self.config['species_geo_mode'] = normalize_species_geo_mode(
                            self.config['species_geo_mode']
                        )
                    if "output_root_folder" not in saved_config:
                        self.config["output_root_folder"] = ""
                    _apply_gui_flow_policy(self.config)
                    self._update_ui_from_config()
            except Exception as e:
                print(f"加载配置失败: {e}")
    
    def _update_ui_from_config(self):
        """从配置更新UI"""
        _apply_gui_flow_policy(self.config)
        self.image_folder_input.setText(self.config.get('image_folder', ''))
        if hasattr(self, "dual_format_combo"):
            _df = self.config.get("dual_format_mode", "off")
            _dfi = self.dual_format_combo.findData(_df)
            self.dual_format_combo.setCurrentIndex(_dfi if _dfi >= 0 else 0)
        self.output_root_input.setText(self.config.get("output_root_folder", ""))
        self.output_folder_input.setText(self.config.get('output_folder', ''))
        self.crop_folder_input.setText(self.config.get('crop_output_folder', ''))
        self._refresh_derived_paths_display()
        self.gps_write_checkbox.setChecked(self.config.get('enable_gps_write', True))
        self.lat_input.setText(str(self.config.get('gps_latitude', 31.2304)))
        self.lon_input.setText(str(self.config.get('gps_longitude', 121.4737)))
        self.time_threshold_input.setValue(self.config.get('time_threshold', 1.0))
        self.burst_keep_ratio_input.setValue(
            float(self.config.get('burst_keep_ratio', 0.2))
        )
        self.burst_keep_min_input.setValue(
            int(self.config.get('burst_keep_min', self.config.get('keep_top_n', 2)))
        )
        self.focus_score_weight_input.setValue(
            float(self.config.get('focus_score_weight', 9.0))
        )
        self.area_score_weight_input.setValue(
            float(self.config.get('area_score_weight', 1.0))
        )
        self.enable_burst_detection_checkbox.setChecked(
            self.config.get("enable_burst_detection", True)
        )
        self._on_burst_detection_toggled(
            self.enable_burst_detection_checkbox.isChecked()
        )
        self.use_bird_detection_checkbox.setChecked(self.config.get('use_bird_detection', True))
        _bdm = normalize_bird_detect_mode(self.config.get('bird_detect_mode', 'normal'))
        self.bird_detect_mode_combo.setCurrentIndex(1 if _bdm == "fine" else 0)
        self.use_eye_detection_checkbox.setChecked(self.config.get('use_eye_detection', False))
        self.use_fast_mode_checkbox.setChecked(self.config.get('use_fast_mode', True))
        self.fast_mode_sample_ratio_input.setValue(
            float(self.config.get("fast_mode_sample_ratio", 0.5))
        )
        self.fast_mode_sample_ratio_input.setEnabled(
            self.enable_burst_detection_checkbox.isChecked()
            and self.use_fast_mode_checkbox.isChecked()
        )
        self._on_bird_detection_toggled(self.use_bird_detection_checkbox.isChecked())
        self.enable_species_checkbox.setChecked(
            self.config.get('enable_species_detection', True)
        )
        self.image_clean_before_species_checkbox.setChecked(
            bool(self.config.get("enable_image_clean_before_species", False))
        )
        self.image_clean_blurry_checkbox.setChecked(
            bool(self.config.get("image_clean_remove_blurry", True))
        )
        self.image_clean_dedupe_checkbox.setChecked(
            bool(self.config.get("image_clean_dedupe", True))
        )
        self.image_clean_clarity_slider.setValue(
            int(self.config.get("image_clean_min_clarity", 35))
        )
        self.image_clean_clarity_label.setText(
            str(self.image_clean_clarity_slider.value())
        )
        self.image_clean_clarity_slider.setEnabled(
            self.image_clean_blurry_checkbox.isChecked()
        )
        self.image_clean_dup_slider.setValue(
            int(self.config.get("image_clean_dup_similarity", 92))
        )
        self.image_clean_dup_label.setText(
            f"{self.image_clean_dup_slider.value()}%"
        )
        self.image_clean_dup_slider.setEnabled(
            self.image_clean_dedupe_checkbox.isChecked()
        )
        self.image_clean_folder_input.setText(
            self.config.get("image_clean_folder", "")
        )
        self.species_input_folder_input.setText(
            self.config.get("species_input_folder", "")
        )
        self.enable_watermark_checkbox.setChecked(
            self.config.get('enable_watermark_generation', False)
        )
        self.wm_input_folder_input.setText(self.config.get('watermark_input_folder', ''))
        self.wm_output_folder_input.setText(
            self.config.get('watermark_output_folder', './watermarked')
        )
        self.wm_logo_input.setText(self.config.get('wm_logo_path', ''))
        self.wm_location_checkbox.setChecked(self.config.get('wm_enable_location', True))
        self.wm_location_text_input.setText(self.config.get('wm_location_text', ''))
        self.wm_use_gps_city_checkbox.setChecked(
            self.config.get('wm_use_gps_city', True)
        )
        self.wm_date_checkbox.setChecked(self.config.get('wm_enable_date', True))
        self.wm_species_checkbox.setChecked(self.config.get('wm_enable_species', True))
        self.wm_camera_checkbox.setChecked(self.config.get('wm_enable_camera', True))
        self.wm_random_per_species_checkbox.setChecked(
            bool(self.config.get("wm_random_per_species", False))
        )
        self.wm_random_per_species_count.setValue(
            max(1, int(self.config.get("wm_random_per_species_count", 3)))
        )
        self.wm_random_per_species_count.setEnabled(
            self.wm_random_per_species_checkbox.isChecked()
        )
        _wm_col = normalize_collage_mode(self.config.get("wm_collage_mode", "off"))
        _wm_coli = self.wm_collage_combo.findData(_wm_col)
        self.wm_collage_combo.setCurrentIndex(_wm_coli if _wm_coli >= 0 else 0)
        if hasattr(self, "wm_collage_one_all_checkbox"):
            self.wm_collage_one_all_checkbox.setChecked(
                bool(self.config.get("wm_collage_allow_one_all", False))
            )
        if hasattr(self, "wm_collage_multi_checkbox"):
            self.wm_collage_multi_checkbox.setChecked(
                bool(self.config.get("wm_collage_multi_species", False))
            )
            self._sync_wm_collage_option_state()
        self.wm_logo_width_ratio_input.setValue(
            float(self.config.get('wm_logo_width_ratio', 0.30))
        )
        _wst = str(self.config.get("wm_watermark_style", "frame") or "frame")
        _wi = self.wm_style_combo.findData(_wst)
        self.wm_style_combo.setCurrentIndex(_wi if _wi >= 0 else 0)
        # AI 曝光/降噪/锐化（水印前）
        self.wm_ai_exposure_checkbox.setChecked(
            bool(self.config.get("wm_enable_ai_exposure", False))
        )
        self.wm_ai_denoise_checkbox.setChecked(
            bool(self.config.get("wm_enable_ai_denoise", False))
        )
        self.wm_ai_sharpen_checkbox.setChecked(
            bool(self.config.get("wm_enable_ai_sharpen", False))
        )
        _wm_dm = str(
            self.config.get("wm_ai_denoise_model", "realesrgan") or "realesrgan"
        )
        _wm_di = self.wm_ai_denoise_model_combo.findData(_wm_dm)
        self.wm_ai_denoise_model_combo.setCurrentIndex(
            _wm_di if _wm_di >= 0 else 0
        )
        self.wm_ai_denoise_slider.setValue(
            int(float(self.config.get("wm_ai_denoise_strength", 0.5)) * 100)
        )
        self.wm_ai_sharpen_slider.setValue(
            int(float(self.config.get("wm_ai_sharpen_strength", 0.5)) * 100)
        )
        self.wm_ai_exposure_slider.setValue(
            int(float(self.config.get("wm_ai_exposure_strength", 1.0)) * 100)
        )
        self._update_wm_ai_denoise_enabled()
        self.wm_ai_sharpen_slider.setEnabled(
            self.wm_ai_sharpen_checkbox.isChecked()
        )
        self.wm_ai_exposure_slider.setEnabled(
            self.wm_ai_exposure_checkbox.isChecked()
        )

        # 物种识别配置
        use_local = self.config.get('use_local_model', True)
        self.local_model_radio.setChecked(use_local)
        self.doubao_model_radio.setChecked(not use_local)
        _lsm = normalize_local_species_model(
            self.config.get('local_species_model', LOCAL_SPECIES_MODEL_MNV4S)
        )
        self.config['local_species_model'] = _lsm
        _li = self.local_species_model_combo.findData(_lsm)
        self.local_species_model_combo.setCurrentIndex(_li if _li >= 0 else 0)
        self._update_local_species_model_combo_enabled()
        self.min_species_threshold_enable_checkbox.setChecked(
            self.config.get('species_conf_threshold_enabled', False)
        )
        self.min_species_conf_input.setEnabled(
            self.min_species_threshold_enable_checkbox.isChecked()
        )
        self.min_species_conf_input.setValue(
            float(self.config.get('min_species_accept_confidence', 0.5))
        )
        if hasattr(self, "dxo_pureraw_checkbox"):
            self.dxo_pureraw_checkbox.setChecked(
                bool(self.config.get("enable_dxo_pureraw", False))
            )
        _geo = normalize_species_geo_mode(
            self.config.get('species_geo_mode', SPECIES_GEO_MODE_AUTO)
        )
        self.config['species_geo_mode'] = _geo
        _gi = self.species_geo_mode_combo.findData(_geo)
        self.species_geo_mode_combo.setCurrentIndex(_gi if _gi >= 0 else 0)

        self.enable_record_export_auto_checkbox.setChecked(
            self.config.get("enable_record_export_auto", False)
        )
        self.record_export_class_input.setText(
            self.config.get("record_export_classification_folder", "")
        )
        self.record_export_out_input.setText(
            self.config.get("record_export_output_folder", "")
        )
        self.record_export_ebird_checkbox.setChecked(
            self.config.get("record_export_ebird", True)
        )
        self.record_export_birdreport_checkbox.setChecked(
            self.config.get("record_export_birdreport", True)
        )
        self.record_export_country_input.setText(
            self.config.get("record_export_ebird_country", "CN")
        )
        self.record_export_state_input.setText(
            self.config.get("record_export_ebird_state", "FJ")
        )
        self.record_export_count_individuals_checkbox.setChecked(
            self.config.get("record_export_count_individuals", True)
        )
        self._record_export_individual_time_minutes = float(
            self.config.get("record_export_time_minutes", 120.0) or 120.0
        )
        self._record_export_spatial_km = float(
            self.config.get("record_export_spatial_km", 0.1) or 0.1
        )
        self._refresh_record_export_classification_default()
        self._apply_collapsible_sections_from_config()

        self._set_gpx_paths_to_ui(_config_gpx_paths(self.config))
        self.gpx_apply_screened_checkbox.setChecked(
            self.config.get("gpx_apply_to_screened", True)
        )
        self.enable_track_map_auto_checkbox.setChecked(
            self.config.get("enable_track_map_auto", False)
        )
        self.track_map_use_gpx_checkbox.setChecked(
            self.config.get("track_map_use_gpx", True)
        )
        self.track_map_use_exif_checkbox.setChecked(
            self.config.get("track_map_use_exif", True)
        )
        self._on_track_map_use_gpx_changed(
            Qt.Checked if self.track_map_use_gpx_checkbox.isChecked() else Qt.Unchecked
        )
        _tsrc = self.config.get("track_map_photo_source", "classification")
        _tsi = self.track_map_source_combo.findData(_tsrc)
        self.track_map_source_combo.setCurrentIndex(_tsi if _tsi >= 0 else 0)
        if hasattr(self, "track_map_folder_override_input"):
            self.track_map_folder_override_input.setText(
                self.config.get("track_map_photo_folder_override", "")
            )
        self._refresh_track_map_path_ui()
        self.track_map_radius_input.setValue(
            float(self.config.get("track_map_radius_km", 1.0))
        )
        self.track_map_elevation_checkbox.setChecked(
            self.config.get("track_map_include_elevation", True)
        )
        self.track_map_adaptive_rotate_checkbox.setChecked(
            bool(self.config.get("track_map_adaptive_rotate", False))
        )
        if hasattr(self, "track_map_hide_common_checkbox"):
            self.track_map_hide_common_checkbox.setChecked(
                bool(self.config.get("track_map_hide_common_species", True))
            )
        try:
            from gpx_track.amap_basemap import normalize_basemap_style as _norm_bm
            _bm = _norm_bm(self.config.get("track_map_basemap_style", "normal"))
        except Exception:
            _bm = self.config.get("track_map_basemap_style", "normal")
            if _bm == "digital":
                _bm = "normal"
        _bmi = self.track_map_basemap_combo.findData(_bm)
        self.track_map_basemap_combo.setCurrentIndex(_bmi if _bmi >= 0 else 0)
        if hasattr(self, "track_map_show_places_checkbox"):
            self.track_map_show_places_checkbox.setChecked(
                bool(self.config.get("track_map_show_key_places", False))
            )
            self.track_map_key_places_input.setText(
                self.config.get("track_map_key_places", "")
            )
            self.track_map_key_places_input.setEnabled(
                self.track_map_show_places_checkbox.isChecked()
            )
        set_combo_timezone(
            self.gpx_match_exif_tz_combo, self._config_gpx_match_exif_tz()
        )
        set_combo_timezone(
            self.gpx_match_gpx_tz_combo, self._config_gpx_match_gpx_tz()
        )
        _gps_mode = self.config.get("gps_write_mode", "fixed")
        if _gps_mode == "gpx":
            self.gps_mode_gpx_radio.setChecked(True)
        else:
            self.gps_mode_fixed_radio.setChecked(True)
        self._on_gps_write_mode_changed()

        # 更新地理位置相关UI（地址下拉含历史位置）
        self._seed_current_location_history()
        self._reload_location_history_combo(self.config.get('location_name', ''))
        province = self.config.get('province', '')
        city = self.config.get('city', '')
        if province or city:
            self.province_city_display.setText(f"{province} {city}".strip())
    
    def closeEvent(self, event):
        """关闭窗口事件"""
        if self.worker_thread and self.worker_thread.isRunning():
            reply = QMessageBox.question(
                self, "确认关闭", 
                "处理正在进行中，确定要关闭吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            else:
                self.worker_thread.stop()
                self.worker_thread.wait()
                self._process_time_timer.stop()
                self._process_start_monotonic = None
        if self._wm_batch_thread is not None and self._wm_batch_thread.isRunning():
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "批量水印仍在后台运行，关闭窗口将中止该任务。确定要关闭吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._wm_batch_thread.wait()
        if (
            self._full_collage_thread is not None
            and self._full_collage_thread.isRunning()
        ):
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "全拼图仍在生成，关闭窗口将中止该任务。确定要关闭吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._full_collage_thread.wait()
        if (
            self._species_batch_thread is not None
            and self._species_batch_thread.isRunning()
        ):
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "单独裁切识别仍在后台运行，关闭窗口将中止该任务。确定要关闭吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._species_batch_thread.stop()
            self._species_batch_thread.wait()
        if self._image_clean_thread is not None and self._image_clean_thread.isRunning():
            reply = QMessageBox.question(
                self,
                "确认退出",
                "图片清洗仍在进行，确定要退出吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._image_clean_thread.stop()
            self._image_clean_thread.wait()
        try:
            self._sync_config_from_ui()
            self._save_config()
        except Exception as e:
            print(f"关闭时保存配置失败: {e}")
        event.accept()


if __name__ == "__main__":
    # Windows：与宿主 python.exe（如 Anaconda 带 Jupyter 图标）区分任务栏身份，否则壳层可能显示错误图标
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "WorkBuddy.Birdy.NiaotuSmartStorage.GUI.1.0"
            )
        except Exception:
            pass

    # 必须在创建 QApplication 之前启用，否则 Windows 高缩放比例下整窗会偏小
    from PyQt5.QtCore import Qt as _QtCoreQt

    QApplication.setAttribute(_QtCoreQt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(_QtCoreQt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    window = BirdDetectionGUI()
    # 部分环境下需同时设置到 QApplication，任务栏才采用窗口图标
    app.setWindowIcon(window.windowIcon())
    sys.exit(app.exec_())
