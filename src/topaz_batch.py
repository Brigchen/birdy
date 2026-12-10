# -*- coding: utf-8 -*-
"""调用本机 Topaz Photo AI / DeNoise AI 批量处理 RAW（DxO 失败时的替代方案）。

Topaz Photo AI 的 CLI 用法（tpai.exe）：
    tpai.exe -o <输出目录> -f jpg -q 100 <输入文件...>

DeNoise AI 老版本 CLI：
    "DeNoise AI.exe" -cli -i <输入 RAW> -o <输出 JPG>

输出按源文件名主干匹配（Topaz 可能写成 stem.jpg / stem-topaz.jpg）。
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng",
    ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2",
}

_TOPAZ_EXE_NAMES = (
    "tpai.exe",
    "Topaz Photo AI.exe",
    "TopazPhotoAI.exe",
    "DeNoise AI.exe",
    "Topaz DeNoise AI.exe",
)


def _candidate_roots() -> Iterable[Path]:
    for env_name in (
        "TOPAZ_PHOTO_AI_EXE",
        "TOPAZ_EXE",
        "TOPAZ_DENOISE_EXE",
    ):
        raw = os.environ.get(env_name, "").strip().strip('"')
        if raw:
            p = Path(raw)
            if p.is_file():
                yield p
            elif p.is_dir():
                for name in _TOPAZ_EXE_NAMES:
                    if (p / name).is_file():
                        yield p / name

    roots = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
        Path("/Applications") if os.name != "nt" else None,
    ]
    for root in roots:
        if root is None or not root.is_dir():
            continue
        direct = root / "Topaz Labs LLC"
        if direct.is_dir():
            for app in direct.iterdir():
                if not app.is_dir():
                    continue
                for name in _TOPAZ_EXE_NAMES:
                    if (app / name).is_file():
                        yield app / name
        # 某些安装器直接放在 Program Files/Topaz Photo AI
        for name in ("Topaz Photo AI", "Topaz DeNoise AI"):
            app = root / name
            if app.is_dir():
                for exe in _TOPAZ_EXE_NAMES:
                    if (app / exe).is_file():
                        yield app / exe


def find_topaz_exe() -> Optional[Path]:
    """返回可用的 Topaz 可执行文件；优先 Photo AI，其次 DeNoise AI。"""
    found: List[Path] = []
    seen = set()
    for p in _candidate_roots():
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(p)
    if not found:
        return None
    found.sort(
        key=lambda p: (
            0 if "photo ai" in str(p).lower() or p.name.lower() == "tpai.exe" else 1,
            str(p).lower(),
        )
    )
    return found[0]


def _index_outputs(output_dir: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    rank = {".jpg": 0, ".jpeg": 0, ".png": 1, ".tif": 2, ".tiff": 2, ".dng": 3}
    for p in sorted(output_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        key = p.stem.lower()
        old = idx.get(key)
        if old is None or rank.get(p.suffix.lower(), 9) < rank.get(
            old.suffix.lower(), 9
        ):
            idx[key] = p
    return idx


def _match_output(idx: Dict[str, Path], source: str) -> Optional[Path]:
    stem = Path(source).stem.lower()
    for key in (stem, f"{stem}-topaz", f"{stem}_topaz", f"{stem}-enhanced"):
        if key in idx:
            return idx[key]
    return None


def _run_command(
    cmd: Sequence[str],
    *,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> int:
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )
    try:
        while proc.poll() is None:
            if should_cancel is not None and should_cancel():
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError("Topaz 处理已取消")
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.kill()
    return int(proc.returncode or 0)


def run_topaz_batch(
    raw_paths: Sequence[str],
    output_dir: str,
    *,
    log_cb: Optional[Callable[[str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """批量处理 RAW，返回 {ok, fail, total, outputs{源: 输出}}。"""
    sources = [str(p) for p in raw_paths if str(p).strip()]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = find_topaz_exe()
    if exe is None:
        raise RuntimeError(
            "未检测到 Topaz Photo AI / DeNoise AI。"
            "请安装后重试，或设置环境变量 TOPAZ_PHOTO_AI_EXE 指向 tpai.exe。"
        )
    if not sources:
        return {"ok": 0, "fail": 0, "total": 0, "outputs": {}}

    is_photo_ai = "photo ai" in str(exe).lower() or exe.name.lower() == "tpai.exe"
    if log_cb:
        log_cb(
            f"Topaz：使用 {exe.name} 处理 {len(sources)} 张 RAW → {out_dir}"
        )

    if is_photo_ai:
        cmd = [
            str(exe),
            "-o",
            str(out_dir),
            "-f",
            "jpg",
            "-q",
            "100",
            "--overwrite",
            *sources,
        ]
        code = _run_command(cmd, should_cancel=should_cancel)
        idx = _index_outputs(out_dir)
        outputs: Dict[str, str] = {}
        for src in sources:
            hit = _match_output(idx, src)
            if hit is not None:
                outputs[src] = str(hit.resolve())
        if not outputs and code not in (0, 1):
            raise RuntimeError(f"Topaz 返回码 {code}，且未生成输出文件")
    else:
        # DeNoise AI：逐张调用 CLI
        outputs = {}
        for i, src in enumerate(sources):
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Topaz 处理已取消")
            target = out_dir / f"{Path(src).stem}.jpg"
            cmd = [str(exe), "-cli", "-i", src, "-o", str(target)]
            if log_cb and (i == 0 or (i + 1) % 5 == 0):
                log_cb(f"Topaz DeNoise：{i + 1}/{len(sources)}")
            _run_command(cmd, should_cancel=should_cancel)
            if target.is_file():
                outputs[src] = str(target.resolve())

    total = len(sources)
    ok = len(outputs)
    return {"ok": ok, "fail": max(0, total - ok), "total": total, "outputs": outputs}
