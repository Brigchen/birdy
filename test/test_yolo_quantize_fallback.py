# -*- coding: utf-8 -*-
"""旧版 Ultralytics 用 SyntaxError 拒绝 quantize 时，鸟检应回退到 half。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_syntax_error_on_quantize_uses_half(monkeypatch):
    import detect_bird_and_eye as mod

    mod._YOLO_PREC_KWARG = None
    calls = []

    class _Model:
        def predict(self, **kwargs):
            calls.append(kwargs)
            if "quantize" in kwargs:
                raise SyntaxError("'quantize' is not a valid YOLO argument.")
            return ["ok"]

    monkeypatch.setattr(mod, "_yolo_half_ok", lambda: False)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    out = mod.yolo_predict_with_imgsz(_Model(), image, 0.3, imgsz=640)
    assert out == ["ok"]
    assert "quantize" in calls[0]
    assert calls[1].get("half") is False
    assert mod._YOLO_PREC_KWARG == "half"
