#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Birdy 三套路鸟识别模型评测（可断点续跑）。

特点：
- 支持 mnv4s / resnet34 / efficientnet_b0；
- 默认过滤文件名含 _all 的多鸟图；
- 严格物种名判定，不使用“预测名包含 GT 名”这种会把
  白鹭 vs 黄嘴白鹭误判为正确的子串匹配；
- 每张图推理完成立即追加到 inference.jsonl，中断后可用 --resume-dir 续跑；
- 每个模型只推理一次 top10，geo / 阈值组合全部离线重算；
- geo 计算前绑定当前模型名单，避免多模型共用全局索引；
- 输出 raw accuracy、macro F1（GT 中实际出现的物种类别）、
  置信度分布、阈值-覆盖率-准确率、同属/同科错误统计和混淆对。

用法：
  python test/benchmark_species_models.py --gt-dir "C:\\Users\\ADMIN\\Pictures\\Birds" --limit 1000
  python test/benchmark_species_models.py ... --resume-dir reports/species_benchmark_xxx
  python test/benchmark_species_models.py --analyze-only --out-dir reports/species_benchmark_xxx
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

try:
    from sklearn.metrics import f1_score, precision_score, recall_score
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False

_REPO = Path(__file__).resolve().parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from detect_bird_and_eye import (  # noqa: E402
    LOCAL_SPECIES_MODEL_EFFICIENTNET,
    LOCAL_SPECIES_MODEL_MNV4S,
    LOCAL_SPECIES_MODEL_RESNET34,
    BirdSpeciesClassifier,
    _LOCAL_GEO_OUTSIDE_CONF,
    bind_active_species_rows,
    run_yolo_birds_full_and_center,
    geo_refine_species,
    gps_to_location_meta,
    lookup_classification,
    resolve_local_species_model_path,
)

MODELS = [LOCAL_SPECIES_MODEL_MNV4S, LOCAL_SPECIES_MODEL_RESNET34, LOCAL_SPECIES_MODEL_EFFICIENTNET]
MODEL_LABELS = {
    LOCAL_SPECIES_MODEL_MNV4S: "MobileNetV4-S",
    LOCAL_SPECIES_MODEL_RESNET34: "ResNet34",
    LOCAL_SPECIES_MODEL_EFFICIENTNET: "EfficientNet-B0",
}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def norm_name(name: str) -> str:
    s = str(name or "").strip()
    s = re.sub(r"[（(].*?[）)]", "", s)
    return s.replace(" ", "").replace("　", "").replace("·", "")


def gt_accepted_names(species_cn: str) -> Set[str]:
    """只保留 GT 种名和分类库标准种名；不要把属名当作种名别名。"""
    names = {norm_name(species_cn)}
    info = lookup_classification(species_cn, "")
    canonical = norm_name(info.get("species_cn", ""))
    if canonical and canonical.startswith(norm_name(species_cn)[:2]):
        # lookup 失败时可能把传入的中文名原样放回；这里仍保留，因为它就是 GT 本身。
        names.add(canonical)
    names.discard("")
    return names


def read_image_unicode(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def collect_samples(root: str, limit: int, skip_all: bool) -> List[Dict[str, Any]]:
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"GT 目录不存在: {base}")
    samples: List[Dict[str, Any]] = []
    for dirpath, _dirs, files in os.walk(str(base)):
        rel = Path(dirpath).relative_to(base).parts
        if len(rel) < 4 or rel[3].startswith("未知"):
            continue
        for fn in files:
            if Path(fn).suffix.lower() not in _IMAGE_EXTS:
                continue
            if skip_all and "_all" in fn.lower():
                continue
            samples.append({
                "path": str(Path(dirpath) / fn),
                "gt_species": rel[3],
                "order_cn": rel[0],
                "family_cn": rel[1],
                "genus_cn": rel[2],
            })
    if limit > 0 and len(samples) > limit:
        random.Random(42).shuffle(samples)
        samples = samples[:limit]
    return samples


def detect_largest_crop(yolo, image: np.ndarray, bird_conf: float) -> Tuple[Optional[np.ndarray], int, float]:
    """与 BirdAndEyeDetector.detect_birds 同口径：imgsz=1280，精细模式可中心复检。"""
    h, w = image.shape[:2]
    birds_raw = run_yolo_birds_full_and_center(
        yolo, image, bird_conf, center_pass=False
    )
    birds: List[Tuple[float, List[int]]] = []
    for bird in birds_raw:
        try:
            x1, y1, x2, y2 = [int(v) for v in bird["bbox"]]
        except (KeyError, TypeError, ValueError):
            continue
        birds.append((float(bird.get("confidence") or bird.get("conf") or 0.0),
                      [x1, y1, x2, y2]))
    if not birds:
        return None, 0, 0.0
    birds.sort(key=lambda x: x[0], reverse=True)
    conf, (x1, y1, x2, y2) = birds[0]
    x1, y1 = max(0, x1 - 10), max(0, y1 - 10)
    x2, y2 = min(w, x2 + 10), min(h, y2 + 10)
    crop = image[y1:y2, x1:x2]
    return (crop.copy() if crop.size else None), len(birds), conf


def build_label_maps(clf: BirdSpeciesClassifier) -> Dict[str, int]:
    cn_map: Dict[str, int] = {}
    for idx, row in enumerate(clf.bird_info):
        if isinstance(row, (list, tuple)) and row:
            cn = norm_name(str(row[0]))
            if cn and cn not in cn_map:
                cn_map[cn] = idx
    return cn_map


def gt_index(gt_species: str, accepted: Set[str], cn_map: Dict[str, int]) -> Optional[int]:
    for name in accepted:
        if name in cn_map:
            return cn_map[name]
    return None


def pred_record(pred: Optional[Dict]) -> Optional[Dict[str, Any]]:
    if not pred:
        return None
    try:
        idx = int(pred.get("index"))
    except (TypeError, ValueError):
        idx = None
    return {
        "index": idx,
        "cn": str(pred.get("chinese_name") or ""),
        "conf": float(pred.get("confidence") or 0.0),
    }


def is_strict_correct(pred: Optional[Dict[str, Any]], gt_idx: Optional[int], accepted: Set[str]) -> bool:
    if not pred:
        return False
    if gt_idx is not None and pred.get("index") == gt_idx:
        return True
    return norm_name(pred.get("cn", "")) in accepted


def taxonomy_relation(gt: Dict[str, Any], pred_cn: str) -> str:
    if not pred_cn:
        return "unknown"
    info = lookup_classification(pred_cn, "")
    pg, pf, po = (norm_name(info.get(k, "")) for k in ("genus_cn", "family_cn", "order_cn"))
    gg, gf, go = (norm_name(gt.get(k, "")) for k in ("genus_cn", "family_cn", "order_cn"))
    if pg and gg and pg == gg:
        return "same_genus"
    if pf and gf and pf == gf:
        return "same_family_diff_genus"
    if po and go and po == go:
        return "same_order_diff_family"
    return "different_order_or_unknown"


def macro_metrics(y_true: List[int], y_pred: List[int], idx_to_cn: Dict[int, str]) -> Dict[str, Any]:
    if not y_true:
        return {"n": 0}
    labels = sorted(set(y_true))
    out: Dict[str, Any] = {"n": len(y_true), "n_classes": len(labels)}
    if _SKLEARN_OK:
        out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
        out["macro_precision"] = float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
        out["macro_recall"] = float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
        out["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0))
    # 混淆对
    pairs: Counter = Counter()
    for t, p in zip(y_true, y_pred):
        if t != p:
            pairs[(idx_to_cn.get(t, str(t)), idx_to_cn.get(p, str(p)) if p >= 0 else "未知")] += 1
    out["top_confusions"] = [
        {"true_cn": t, "pred_cn": p, "count": n}
        for (t, p), n in pairs.most_common(30)
    ]
    return out


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "lt_0.5": round(float((arr < 0.5).mean()), 4),
        "lt_0.6": round(float((arr < 0.6).mean()), 4),
        "lt_0.7": round(float((arr < 0.7).mean()), 4),
        "lt_0.8": round(float((arr < 0.8).mean()), 4),
    }


def threshold_analysis(records: List[Dict], kind: str, cn_maps, accepted_map, thresholds: List[float]) -> List[Dict]:
    rows = []
    for t in thresholds:
        n = correct = accepted_n = accepted_correct = 0
        for rec in records:
            n += 1
            preds = rec.get("predictions", {}).get(kind) or []
            top = preds[0] if preds else None
            if top is None or top["conf"] < t:
                continue
            accepted_n += 1
            ok = is_strict_correct(top, gt_index(rec["gt_species"], accepted_map[rec["path"]], cn_maps[kind]),
                                   accepted_map[rec["path"]])
            accepted_correct += int(ok)
            correct += int(ok)
        rows.append({
            "threshold": t,
            "n": n,
            "coverage": round(accepted_n / n, 4) if n else 0,
            "unknown_rate": round(1 - accepted_n / n, 4) if n else 0,
            "accepted_precision": round(accepted_correct / accepted_n, 4) if accepted_n else 0,
            "overall_accuracy": round(correct / n, 4) if n else 0,
            "correct_count": correct,
        })
    return rows


def evaluate(records: List[Dict], classifiers, cn_maps, accepted_by_path, geo_modes, thresholds):
    raw: Dict[str, Any] = {}
    system_rows: List[Dict[str, Any]] = []
    system_summary: List[Dict[str, Any]] = []

    for kind in MODELS:
        clf = classifiers[kind]
        idx_to_cn = {i: str(row[0]) for i, row in enumerate(clf.bird_info) if row}
        y_true: List[int] = []
        y_pred: List[int] = []
        supported = 0
        strict_correct = 0
        all_n = 0
        confs = []
        relation_counts: Counter = Counter()

        for rec in records:
            accepted = accepted_by_path[rec["path"]]
            gidx = gt_index(rec["gt_species"], accepted, cn_maps[kind])
            top_list = rec.get("predictions", {}).get(kind) or []
            top = top_list[0] if top_list else None
            all_n += 1
            strict_correct += int(is_strict_correct(top, gidx, accepted))
            if top:
                confs.append(top["conf"])
                if not is_strict_correct(top, gidx, accepted):
                    relation_counts[taxonomy_relation(rec, top["cn"])] += 1
            if gidx is not None:
                supported += 1
                y_true.append(gidx)
                y_pred.append(top["index"] if top and top.get("index") is not None else -1)

        m = macro_metrics(y_true, y_pred, idx_to_cn)
        m.update({
            "n_all": all_n,
            "n_gt_in_label_list": supported,
            "strict_top1_accuracy_all": round(strict_correct / all_n, 4) if all_n else 0,
            "index_top1_accuracy_supported": round(
                sum(1 for t, p in zip(y_true, y_pred) if t == p) / supported, 4
            ) if supported else 0,
            "confidence_distribution": quantiles(confs),
            "error_taxonomy": dict(relation_counts),
        })
        raw[kind] = m

        # 每个 geo 模式独立重算；threshold 只影响最终是否判未知。
        bind_active_species_rows(clf.bird_info, kind)
        for geo in geo_modes:
            for thr in thresholds:
                n = correct = unknown = accepted_n = accepted_correct = 0
                sy_true: List[int] = []
                sy_pred: List[int] = []
                for rec in records:
                    accepted = accepted_by_path[rec["path"]]
                    gidx = gt_index(rec["gt_species"], accepted, cn_maps[kind])
                    raw_preds = rec.get("predictions", {}).get(kind) or []
                    province = rec.get("province") or None
                    city = rec.get("city") or None
                    if geo == "none":
                        province = city = None
                    preds = [dict(p) for p in raw_preds]
                    # 恢复 predict 输出字段名，供 geo 函数使用。
                    for p in preds:
                        p["chinese_name"] = p.get("cn", "")
                        p["confidence"] = p.get("conf", 0.0)
                    forced = False
                    if preds:
                        from detect_bird_and_eye import _local_model_geo_forced_unknown
                        forced = _local_model_geo_forced_unknown(preds, province, geo)
                    if forced:
                        post = []
                    elif preds:
                        post = geo_refine_species(
                            preds, province, city, geo_mode=geo,
                            outside_list_conf=_LOCAL_GEO_OUTSIDE_CONF,
                        )
                    else:
                        post = []
                    top = post[0] if post else None
                    if top is not None and thr is not None and float(top.get("confidence") or 0) < thr:
                        top = None
                    n += 1
                    unknown += int(top is None)
                    ok = is_strict_correct(top, gidx, accepted)
                    correct += int(ok)
                    if top is not None:
                        accepted_n += 1
                        accepted_correct += int(ok)
                    if gidx is not None:
                        sy_true.append(gidx)
                        sy_pred.append(top["index"] if top and top.get("index") is not None else -1)
                    system_rows.append({
                        "path": rec["path"], "gt_species": rec["gt_species"],
                        "model": kind, "geo_mode": geo, "threshold": thr,
                        "pred_cn": (top or {}).get("cn", ""),
                        "pred_conf": (top or {}).get("conf", 0.0),
                        "is_unknown": top is None, "correct": ok,
                    })
                sm = macro_metrics(sy_true, sy_pred, idx_to_cn)
                system_summary.append({
                    "model": kind, "geo_mode": geo, "threshold": thr,
                    "n": n, "unknown_rate": round(unknown / n, 4) if n else 0,
                    "coverage": round(accepted_n / n, 4) if n else 0,
                    "accepted_precision": round(accepted_correct / accepted_n, 4) if accepted_n else 0,
                    "overall_accuracy": round(correct / n, 4) if n else 0,
                    "macro_f1": round(sm.get("macro_f1", 0), 4) if "macro_f1" in sm else None,
                })
    return raw, system_rows, system_summary


def write_report(out_dir: Path, args, samples_n: int, raw, system_summary, thresholds, threshold_rows):
    lines = [
        "# Birdy 三模型评测报告", "",
        f"- GT: `{args.gt_dir}`",
        f"- 图片: {samples_n}；过滤 `_all`: {args.skip_all}",
        f"- 鸟检 conf: {args.bird_conf}；裁剪模式: {args.crop_mode}",
        "- Accuracy 使用严格物种名/模型 index 判定，不使用包含匹配。",
        "- Macro F1 的类别范围是 GT 中实际出现且能在该模型名单中映射的物种。", "",
        "## Raw top1（无 geo、无阈值）", "",
        "| 模型 | 全部样本 | GT在名单 | Top1 Acc(严格) | Index Acc(可映射) | Macro F1 | Macro P | Macro R | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in MODELS:
        m = raw[kind]
        lines.append(
            f"| {MODEL_LABELS[kind]} | {m['n_all']} | {m['n_gt_in_label_list']} | "
            f"{m['strict_top1_accuracy_all']:.2%} | {m['index_top1_accuracy_supported']:.2%} | "
            f"{m.get('macro_f1', 0):.4f} | {m.get('macro_precision', 0):.4f} | "
            f"{m.get('macro_recall', 0):.4f} | {m.get('weighted_f1', 0):.4f} |"
        )
    lines += ["", "## 置信度分布（raw top1）", "",
              "| 模型 | mean | p25 | p50 | p75 | p90 | <0.5 | <0.6 | <0.7 | <0.8 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for kind in MODELS:
        c = raw[kind]["confidence_distribution"]
        lines.append(
            f"| {MODEL_LABELS[kind]} | {c.get('mean',0):.3f} | {c.get('p25',0):.3f} | "
            f"{c.get('p50',0):.3f} | {c.get('p75',0):.3f} | {c.get('p90',0):.3f} | "
            f"{c.get('lt_0.5',0):.1%} | {c.get('lt_0.6',0):.1%} | "
            f"{c.get('lt_0.7',0):.1%} | {c.get('lt_0.8',0):.1%} |"
        )
    lines += ["", "## 错误分类关系", "", "| 模型 | 同属 | 同科不同属 | 同目不同科 | 跨目/无法分类 |",
              "|---|---:|---:|---:|---:|"]
    for kind in MODELS:
        e = raw[kind]["error_taxonomy"]
        lines.append(
            f"| {MODEL_LABELS[kind]} | {e.get('same_genus',0)} | "
            f"{e.get('same_family_diff_genus',0)} | {e.get('same_order_diff_family',0)} | "
            f"{e.get('different_order_or_unknown',0)} |"
        )
    lines += ["", "## Top 混淆对", ""]
    for kind in MODELS:
        lines += [f"### {MODEL_LABELS[kind]}", "", "| True | Pred | Count |", "|---|---|---:|"]
        for c in raw[kind].get("top_confusions", [])[:15]:
            lines.append(f"| {c['true_cn']} | {c['pred_cn']} | {c['count']} |")
        lines.append("")
    lines += ["## 阈值权衡（geo=none）", "",
              "accepted precision = 被阈值保留下来的结果中的正确率；overall accuracy = 正确数 / 全部图片。", "",
              "| 模型 | threshold | coverage | unknown | accepted precision | overall acc |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in threshold_rows:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {row['threshold']:.2f} | {row['coverage']:.1%} | "
            f"{row['unknown_rate']:.1%} | {row['accepted_precision']:.2%} | {row['overall_accuracy']:.2%} |"
        )
    lines += ["", "## Geo + 阈值组合（按 overall accuracy 排序前 30）", "",
              "| 模型 | geo | threshold | unknown | accepted precision | overall acc | macro F1 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s in sorted(system_summary, key=lambda x: x["overall_accuracy"], reverse=True)[:30]:
        lines.append(
            f"| {MODEL_LABELS[s['model']]} | {s['geo_mode']} | {s['threshold']} | "
            f"{s['unknown_rate']:.1%} | {s['accepted_precision']:.2%} | "
            f"{s['overall_accuracy']:.2%} | {s['macro_f1']} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", default=r"C:\Users\ADMIN\Pictures\Birds")
    ap.add_argument("--bird-seg", default=str(_REPO / "models" / "birdy11n.pt"))
    ap.add_argument("--bird-conf", type=float, default=0.25)
    ap.add_argument("--crop-mode", choices=["yolo", "full"], default="yolo",
                    help="yolo=主流程检测后裁剪；full=整图直接分类，用于评价分类器本身")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--include-all", action="store_true")
    ap.add_argument("--province", default="")
    ap.add_argument("--city", default="")
    ap.add_argument("--geo-modes", default="none,auto,china,province")
    ap.add_argument("--thresholds", default="none,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--resume-dir", default="", help="续跑已有目录，读取 inference.jsonl")
    ap.add_argument("--analyze-only", action="store_true", help="不跑 YOLO/推理，仅分析已有缓存")
    args = ap.parse_args()
    args.skip_all = not args.include_all

    thresholds: List[Optional[float]] = []
    for x in args.thresholds.split(","):
        x = x.strip()
        if x:
            thresholds.append(None if x.lower() in ("none", "null", "-") else float(x))
    geo_modes = [x.strip() for x in args.geo_modes.split(",") if x.strip()]

    samples = collect_samples(args.gt_dir, args.limit, args.skip_all)
    if not samples:
        raise SystemExit("没有找到样本")
    accepted_by_path = {s["path"]: gt_accepted_names(s["gt_species"]) for s in samples}

    if args.resume_dir:
        out_dir = Path(args.resume_dir)
    elif args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = _REPO / "reports" / f"species_benchmark_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "inference.jsonl"

    classifiers = {}
    cn_maps = {}
    for kind in MODELS:
        print(f"加载 {kind}…", flush=True)
        clf = BirdSpeciesClassifier(
            model_path=resolve_local_species_model_path(kind), local_species_model=kind
        )
        classifiers[kind] = clf
        cn_maps[kind] = build_label_maps(clf)
        bind_active_species_rows(clf.bird_info, kind)

    cached: Dict[str, Dict] = {}
    if cache_path.is_file():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    cached[rec["path"]] = rec
                except Exception:
                    pass
        print(f"已有缓存 {len(cached)} 张", flush=True)

    if not args.analyze_only:
        yolo = None
        if args.crop_mode == "yolo":
            from ultralytics import YOLO
            print(f"加载 YOLO {args.bird_seg}", flush=True)
            yolo = YOLO(args.bird_seg)
        todo = [s for s in samples if s["path"] not in cached]
        print(f"待推理 {len(todo)} 张；crop_mode={args.crop_mode}", flush=True)
        t0 = time.monotonic()
        with open(cache_path, "a", encoding="utf-8") as fout:
            for i, sample in enumerate(todo, 1):
                image = read_image_unicode(sample["path"])
                if image is None:
                    rec = dict(sample, seg_ok=False, predictions={}, error="read_image_failed")
                else:
                    province, city, _st, _ = gps_to_location_meta(sample["path"])
                    if not province and args.province:
                        province, city = args.province, (args.city or None)
                    if args.crop_mode == "yolo":
                        crop, n_bird, seg_conf = detect_largest_crop(yolo, image, args.bird_conf)
                        effective = crop if crop is not None else image
                    else:
                        crop, n_bird, seg_conf = image, 0, 1.0
                        effective = image
                    preds_by_model = {}
                    for kind in MODELS:
                        bind_active_species_rows(classifiers[kind].bird_info, kind)
                        preds = classifiers[kind].predict(effective, top_k=10)
                        preds_by_model[kind] = [pred_record(p) for p in preds if p]
                    rec = dict(sample, province=province, city=city,
                               crop_mode=args.crop_mode,
                               seg_ok=(crop is not None if args.crop_mode == "yolo" else None),
                               bird_count=n_bird,
                               seg_conf=round(seg_conf, 4), predictions=preds_by_model)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                cached[rec["path"]] = rec
                if i % 25 == 0 or i == len(todo):
                    elapsed = time.monotonic() - t0
                    print(f"  {i}/{len(todo)}  {elapsed:.0f}s  {elapsed/i:.2f}s/张", flush=True)

    records = [cached[s["path"]] for s in samples if s["path"] in cached]
    print(f"参与分析 {len(records)} 张", flush=True)
    raw, system_rows, system_summary = evaluate(
        records, classifiers, cn_maps, accepted_by_path, geo_modes, thresholds
    )

    with open(out_dir / "raw_metrics.json", "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    with open(out_dir / "system_summary.json", "w", encoding="utf-8") as f:
        json.dump(system_summary, f, ensure_ascii=False, indent=2)
    if system_rows:
        with open(out_dir / "system_detail.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(system_rows[0]))
            writer.writeheader()
            writer.writerows(system_rows)

    threshold_rows = []
    for kind in MODELS:
        for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            row = threshold_analysis(records, kind, cn_maps, accepted_by_path, [t])[0]
            row["model"] = kind
            threshold_rows.append(row)
    with open(out_dir / "threshold_analysis.json", "w", encoding="utf-8") as f:
        json.dump(threshold_rows, f, ensure_ascii=False, indent=2)

    write_report(out_dir, args, len(records), raw, system_summary, thresholds, threshold_rows)

    print("\n=== Raw top1 ===", flush=True)
    for kind in MODELS:
        m = raw[kind]
        print(f"{MODEL_LABELS[kind]:18s} acc={m['strict_top1_accuracy_all']:.2%} "
              f"index_acc={m['index_top1_accuracy_supported']:.2%} "
              f"macroF1={m.get('macro_f1', 0):.4f} n={m['n_all']}", flush=True)
    best = max(system_summary, key=lambda x: x["overall_accuracy"]) if system_summary else None
    if best:
        print(f"System best: {best['model']} geo={best['geo_mode']} thr={best['threshold']} "
              f"acc={best['overall_accuracy']:.2%} unknown={best['unknown_rate']:.1%}", flush=True)
    print(f"报告: {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
