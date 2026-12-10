#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用「中国观鸟记录中心 · 福建省鸟种清单」更新 Birdy 地理名单。

数据源列：鸟种编号 / 中文名 / 拉丁学名 / 英文名称 / 目 / 科 / 记录次数。

更新内容：
  1. regions.CN-35.species（eBird species_code，旧 bird_info 下标体系）：
     - 保留原有 codes（可能包含逃逸/罕见/历史记录）
     - 补入 Excel 中能映射到旧名录的物种
     - 为 code_mapping 缺失的新物种补 code 与映射
  2. code_mapping：仅在需要时追加新 code → 旧 index
  3. region_species_extra.CN-35：
     - 直接记录「当前模型名单」的 index（mnv4s 等）
     - 解决旧 index 映射不到新模型、以及旧 code_mapping 缺新 split 的问题
  4. region_aliases：
     - 旧学名 → 当前模型学名的额外映射（如 Parus minor → Parus cinereus）

同时生成 Qt 使用的 geo_cn.json（旧 index 体系）。

用法：
  python tools/update_fujian_geo.py
  python tools/update_fujian_geo.py --xlsx "C:\\Users\\ADMIN\\Downloads\\福建省鸟种清单导出.xlsx"
  python tools/update_fujian_geo.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
GEO_PATH = ROOT / "data" / "species" / "geo_species_index.json"
LEGACY_PATH = ROOT / "models" / "bird_info.json"
MNV4S_PATH = ROOT / "data" / "birdy_mnv4s_info.json"
QT_GEO_PATH = ROOT.parent / "birdy-qt" / "models" / "geo_cn.json"
QT_BUILD_GEO_PATH = ROOT.parent / "birdy-qt" / "build" / "Release" / "models" / "geo_cn.json"
DEFAULT_XLSX = Path(r"C:\Users\ADMIN\Downloads\福建省鸟种清单导出.xlsx")
FJ_KEY = "CN-35"

# 旧名录与新模型之间、以及观鸟中心/郑四名与 eBird 名录之间的已知异名。
# key 为规范化后的二名法学名（小写），value 为当前模型可能使用的学名。
SCIENTIFIC_SYNONYMS: Dict[str, List[str]] = {
    # 黄斑苇鳽 / 黑苇鳽：Ixobrychus → Botaurus
    "ixobrychus sinensis": ["botaurus sinensis"],
    "ixobrychus flavicollis": ["botaurus flavicollis"],
    # 大山雀（郑四/观鸟中心 Parus minor）在 mnv4s 中被并入苍背山雀 Parus cinereus
    "parus minor": ["parus cinereus", "parus major"],
    # 青藏沙鸻 / 蒙古沙鸻：鸻属拆到 Anarhynchus
    "charadrius atrifrons": ["anarhynchus atrifrons", "charadrius mongolus"],
    "charadrius mongolus": ["anarhynchus mongolus", "charadrius atrifrons"],
    # 长嘴剑鸻 / 金眶鸻：Thinornis 新属
    "charadrius placidus": ["thinornis placidus"],
    "charadrius dubius": ["thinornis dubius"],
    # 苍鹰：Astur gentilis
    "accipiter gentilis": ["astur gentilis"],
    # 灰林鸮：Strix nivicolum 在部分名录中作 Strix aluco
    "strix nivicolum": ["strix aluco"],
}

# 无法通过学名/中文名自动匹配、但人工确认应加入福建名单的当前模型 index。
# 这里只放「模型确实有该物种」的条目；华西柳莺等模型没有的种无法加入。
MANUAL_ACTIVE_BY_CN: Dict[str, int] = {}


def norm_cn(value: Any) -> str:
    s = str(value or "").strip()
    s = re.sub(r"[（(].*?[）)]", "", s)
    return s.replace(" ", "").replace("　", "").replace("·", "")


def norm_sci(value: Any) -> str:
    s = str(value or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    parts = s.split(" ")
    return " ".join(parts[:2]) if len(parts) >= 2 else s


def load_label_rows(path: Path) -> List[List[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("classes"), list):
        data = data["classes"]
    rows: List[List[str]] = []
    for item in data:
        if isinstance(item, dict):
            rows.append([
                str(item.get("cn") or item.get("chinese") or item.get("chinese_name") or ""),
                str(item.get("en") or item.get("english") or item.get("english_name") or ""),
                str(item.get("latin") or item.get("sci") or item.get("scientific") or item.get("scientific_name") or ""),
            ])
        elif isinstance(item, list):
            rows.append([str(x) if x is not None else "" for x in item])
    return rows


def build_index(rows: List[List[str]]) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    by_sci: Dict[str, List[int]] = defaultdict(list)
    by_cn: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        sci = norm_sci(row[2] if len(row) > 2 else "")
        cn = norm_cn(row[0] if len(row) > 0 else "")
        if sci:
            by_sci[sci].append(idx)
        if cn:
            by_cn[cn].append(idx)
    return by_sci, by_cn


def read_excel(path: Path) -> List[Dict[str, Any]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        rows: List[Dict[str, Any]] = []
        for line_no, row in enumerate(ws.iter_rows(values_only=True), 1):
            if line_no == 1:
                continue
            if not row or len(row) < 3:
                continue
            cn = str(row[1] or "").strip()
            sci = str(row[2] or "").strip()
            if not cn or cn == "undefined" or not sci or sci == "undefined":
                continue
            rows.append({
                "cn": cn,
                "sci": sci,
                "en": str(row[3] or "").strip() if len(row) > 3 else "",
                "order": str(row[4] or "").strip() if len(row) > 4 else "",
                "family": str(row[5] or "").strip() if len(row) > 5 else "",
                "records": int(row[6] or 0) if len(row) > 6 else 0,
                "line": line_no,
            })
        return rows
    finally:
        wb.close()


def first(candidates: Dict[str, List[int]], key: str) -> Optional[int]:
    values = candidates.get(key) or []
    return values[0] if values else None


def match_active_indices(
    row: Dict[str, Any],
    active_sci: Dict[str, List[int]],
    active_cn: Dict[str, List[int]],
) -> List[Tuple[int, str]]:
    """返回该物种在当前模型名单中的所有合理下标。

    名录拆分/异名可能让同一中文名或学名对应多个条目，例如绿鹭、洋燕、
    黄腹鹨。地理白名单必须全部放行，不能只取第一个，否则模型预测到
    另一个有效条目时仍会被过滤。
    """
    sci = norm_sci(row["sci"])
    cn = norm_cn(row["cn"])
    matches: List[Tuple[int, str]] = []
    seen: Set[int] = set()

    def add(indices: Optional[List[int]], how: str) -> None:
        for idx in indices or []:
            if idx not in seen:
                seen.add(idx)
                matches.append((idx, how))

    add(active_sci.get(sci), "sci")
    add(active_cn.get(cn), "cn")

    # 学名和中文名可能分别指向名录拆分后的不同条目，二者都要保留。
    # 例如 Excel 的 Butorides striata 对应“北美绿鹭”，中文名“绿鹭”
    # 对应 Butorides atricapilla；只取学名会漏掉实际预测常用的中文条目。
    for alt in SCIENTIFIC_SYNONYMS.get(sci, []):
        add(active_sci.get(alt), f"syn:{alt}")
    if matches:
        return matches
    if cn in MANUAL_ACTIVE_BY_CN:
        return [(MANUAL_ACTIVE_BY_CN[cn], "manual")]
    return []


def match_active_index(
    row: Dict[str, Any],
    active_sci: Dict[str, List[int]],
    active_cn: Dict[str, List[int]],
) -> Tuple[Optional[int], str]:
    """兼容旧调用：返回第一个匹配项。"""
    matches = match_active_indices(row, active_sci, active_cn)
    return matches[0] if matches else (None, "unmatched")


def main() -> int:
    ap = argparse.ArgumentParser(description="用福建观鸟记录清单更新地理名单")
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--dry-run", action="store_true", help="只输出计划，不写文件")
    args = ap.parse_args()

    if not args.xlsx.is_file():
        print(f"[错误] 找不到 Excel: {args.xlsx}")
        return 1

    excel_rows = read_excel(args.xlsx)
    print(f"Excel 有效物种: {len(excel_rows)}")

    geo = json.loads(GEO_PATH.read_text(encoding="utf-8"))
    code_mapping: Dict[str, int] = geo["code_mapping"]
    regions: Dict[str, Any] = geo["regions"]
    fj_region = regions[FJ_KEY]
    old_codes: List[str] = list(fj_region.get("species", []))
    old_code_set = set(old_codes)

    legacy_rows = load_label_rows(LEGACY_PATH)
    legacy_sci, legacy_cn = build_index(legacy_rows)
    active_rows = load_label_rows(MNV4S_PATH)
    active_sci, active_cn = build_index(active_rows)

    # 旧 index -> codes（一个 index 可能对应多个 eBird code，例如 split/merge）
    idx_to_codes: Dict[int, List[str]] = defaultdict(list)
    for code, idx in code_mapping.items():
        try:
            idx_to_codes[int(idx)].append(code)
        except (TypeError, ValueError):
            continue

    # 旧 index -> 当前模型 index（与 detect_bird_and_eye._legacy_to_active_index 同规则）
    active_by_sci_first = {k: v[0] for k, v in active_sci.items()}
    active_by_cn_first = {k: v[0] for k, v in active_cn.items()}
    legacy_to_active: Dict[int, int] = {}
    for idx, row in enumerate(legacy_rows):
        sci = norm_sci(row[2] if len(row) > 2 else "")
        cn = norm_cn(row[0] if len(row) > 0 else "")
        mapped = active_by_sci_first.get(sci) if sci else None
        if mapped is None and cn:
            mapped = active_by_cn_first.get(cn)
        if mapped is not None:
            legacy_to_active[idx] = mapped

    new_codes: List[str] = []
    added_legacy: List[Dict[str, Any]] = []
    active_extra_candidates: List[Dict[str, Any]] = []
    legacy_extra_no_code: Set[int] = set()
    unmatched: List[Dict[str, Any]] = []
    missing_active: List[Dict[str, Any]] = []
    matched_active = 0
    matched_legacy = 0

    # 已在福建的 legacy index 集合，用于判断是否需要补 codes
    existing_legacy_idx: Set[int] = set()
    for code in old_codes:
        if code in code_mapping:
            existing_legacy_idx.add(int(code_mapping[code]))

    # 旧福建 codes 经学名/中文名映射后，已能覆盖的当前模型 index。
    existing_active_idx: Set[int] = {
        legacy_to_active[ix] for ix in existing_legacy_idx if ix in legacy_to_active
    }
    # 旧福建名单里的学名/中文名，用于异名匹配（如 Parus minor → Parus cinereus）。
    existing_legacy_rows = [
        legacy_rows[ix] for ix in existing_legacy_idx if 0 <= ix < len(legacy_rows)
    ]

    for row in excel_rows:
        sci = norm_sci(row["sci"])
        cn = norm_cn(row["cn"])

        legacy_idx = first(legacy_sci, sci)
        if legacy_idx is None:
            legacy_idx = first(legacy_cn, cn)

        active_matches = match_active_indices(row, active_sci, active_cn)
        active_idx, active_how = active_matches[0] if active_matches else (None, "unmatched")

        # 若 Excel 学名与旧福建名单中的某个学名是已知异名（典型：大山雀
        # Parus minor → 苍背山雀 Parus cinereus），视为旧名单已覆盖，
        # 不重复写 extra，也不把旧 code 再加一遍。
        alias_covered = False
        if sci in SCIENTIFIC_SYNONYMS:
            existing_sci = {
                norm_sci(r[2] if len(r) > 2 else "") for r in existing_legacy_rows
            }
            alias_covered = any(alt in existing_sci for alt in SCIENTIFIC_SYNONYMS[sci])

        if active_matches:
            matched_active += 1
            for match_idx, match_how in active_matches:
                if (
                    match_idx not in existing_active_idx
                    and not alias_covered
                    and not any(x["index"] == match_idx for x in active_extra_candidates)
                ):
                    active_extra_candidates.append({
                        "index": match_idx,
                        "cn": row["cn"],
                        "sci": norm_sci(active_rows[match_idx][2] if len(active_rows[match_idx]) > 2 else row["sci"]),
                        "records": row["records"],
                        "match": match_how,
                    })
        else:
            missing_active.append({**row, "legacy_idx": legacy_idx})

        if legacy_idx is None:
            unmatched.append({**row, "reason": "legacy_not_found", "active_idx": active_idx})
            continue
        matched_legacy += 1

        codes = idx_to_codes.get(legacy_idx, [])
        if not codes:
            # code_mapping 没有该旧类的 code。不臆造 eBird code：
            # 通过 region_species_extra 覆盖当前模型；Qt 旧模型用 legacy_extra 放行。
            legacy_extra_no_code.add(int(legacy_idx))
            unmatched.append({
                **row,
                "reason": "no_ebird_code",
                "legacy_idx": legacy_idx,
                "active_idx": active_idx,
            })
            continue

        if legacy_idx not in existing_legacy_idx:
            for code in codes:
                if code not in old_code_set and code not in new_codes:
                    new_codes.append(code)
                    added_legacy.append({**row, "legacy_idx": legacy_idx, "code": code})
        # 若旧 index 已在福建，但其 code 不在 old_codes（同 idx 多 code），不重复添加。

    # 只把「旧福建映射不到、但清单中出现且当前模型可识别」的 index 写入 extra。
    # 加载器会把 extra 与旧映射集合取并集；切换其它模型时按学名重新映射。
    extra_sorted = sorted({x["index"] for x in active_extra_candidates})

    # 与已有 extra 合并（保留手工补充）
    extra_map = geo.setdefault("region_species_extra", {})
    prev_extra_raw = extra_map.get(FJ_KEY, [])
    prev_extra = [int(x) for x in prev_extra_raw if isinstance(x, int)]
    # 丢弃超出当前 mnv4s 名单长度的旧值（换模型后由运行时按学名再过滤）
    prev_extra = [ix for ix in prev_extra if 0 <= ix < len(active_rows)]
    merged_extra = sorted(set(prev_extra) | set(extra_sorted))

    # 保存带中文名的明细，便于人工核对；运行时只读 index。
    extra_detail = geo.setdefault("region_species_extra_detail", {})
    detail_by_idx: Dict[int, Dict[str, Any]] = {}
    for item in extra_detail.get(FJ_KEY, []) if isinstance(extra_detail.get(FJ_KEY), list) else []:
        if isinstance(item, dict) and isinstance(item.get("index"), int):
            detail_by_idx[item["index"]] = item
    for item in active_extra_candidates:
        detail_by_idx[item["index"]] = item
    extra_detail[FJ_KEY] = [detail_by_idx[ix] for ix in sorted(detail_by_idx)]

    # Qt / 旧模型补充：code_mapping 中没有 code 的旧 index（雀鹰、苍鹰、棕脸鹟莺）。
    legacy_extra_map = geo.setdefault("region_legacy_extra", {})
    prev_legacy_extra = {
        int(x) for x in legacy_extra_map.get(FJ_KEY, []) if isinstance(x, int)
    }
    merged_legacy_extra = sorted(prev_legacy_extra | legacy_extra_no_code)
    legacy_extra_map[FJ_KEY] = merged_legacy_extra

    # 记录来源与更新时间
    sources = geo.setdefault("region_sources", {})
    sources[FJ_KEY] = {
        "name": "中国观鸟记录中心·福建省鸟种清单导出",
        "file": args.xlsx.name,
        "recorded_species": len(excel_rows),
        "updated": date.today().isoformat(),
        "records_total": sum(int(r["records"]) for r in excel_rows),
        "note": "保留原有 eBird codes；新增清单物种；extra 为当前模型（mnv4s）index 补充",
    }

    print(f"匹配 legacy: {matched_legacy}/{len(excel_rows)}")
    print(f"匹配当前模型: {matched_active}/{len(excel_rows)}")
    print(f"原福建 codes: {len(old_codes)}")
    print(f"新增 codes: {len(new_codes)}")
    print(f"extra active indices: {len(prev_extra)} -> {len(merged_extra)}")
    print(f"legacy extra（无 eBird code）: {merged_legacy_extra}")
    print(f"未完全覆盖: {len(unmatched)}")

    if new_codes:
        print("\n新增到福建 eBird 名单:")
        for item in added_legacy:
            print(f"  + {item['code']:<10} {item['cn']} (legacy {item['legacy_idx']}, rec={item['records']})")

    if unmatched:
        print("\n旧 eBird code 未覆盖明细:")
        for item in unmatched:
            print(
                f"  ! {item['cn']} | {item['sci']} | rec={item['records']} "
                f"| {item['reason']} | legacy={item.get('legacy_idx')} active={item.get('active_idx')}"
            )
    if missing_active:
        print("\n当前模型名单中没有的物种（无法靠地理名单放行，需补模型）:")
        for item in missing_active:
            print(
                f"  ! {item['cn']} | {item['sci']} | rec={item['records']} "
                f"| legacy={item.get('legacy_idx')}"
            )

    if args.dry_run:
        print("\n[dry-run] 未写文件")
        return 0

    # ── 备份并写 Python geo ──
    backup = GEO_PATH.with_suffix(f".json.bak_fujian_{date.today().strftime('%Y%m%d')}")
    if not backup.exists():
        shutil.copy2(GEO_PATH, backup)
        print(f"\n已备份: {backup}")

    fj_region["species"] = sorted(set(old_codes) | set(new_codes))
    extra_map[FJ_KEY] = merged_extra
    GEO_PATH.write_text(
        json.dumps(geo, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"已更新: {GEO_PATH} (福建 codes={len(fj_region['species'])})")

    # ── 生成 Qt geo_cn.json（legacy index 体系）──
    china: Set[int] = set()
    provinces: Dict[str, Set[int]] = {}
    for key, val in regions.items():
        if not (key == "CN" or key.startswith("CN-")):
            continue
        idxs = {
            int(code_mapping[c])
            for c in val.get("species", [])
            if c in code_mapping
        }
        if key != "CN":
            idxs |= {
                int(x) for x in geo.get("region_legacy_extra", {}).get(key, [])
                if isinstance(x, int)
            }
        china |= idxs
        if key != "CN":
            name = str(val.get("name") or "").strip()
            if name and idxs:
                provinces[name] = idxs

    qt_data = {
        "china": sorted(china),
        "provinces": {k: sorted(v) for k, v in provinces.items()},
    }
    for qt_path in [QT_GEO_PATH, QT_BUILD_GEO_PATH]:
        if not qt_path.parent.is_dir():
            continue
        qt_path.write_text(
            json.dumps(qt_data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        print(f"已更新 Qt 地理名单: {qt_path}")

    print(f"\nQt 福建 legacy indices: {len(provinces.get('福建', set()))}")
    print(f"Qt 中国 legacy indices: {len(china)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
