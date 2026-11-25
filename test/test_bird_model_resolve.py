"""鸟检默认权重固定为 models/birdy11n.pt。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detect_bird_and_eye import resolve_bird_model_path  # noqa: E402


def test_points_at_birdy11n(tmp_path):
    chosen = Path(resolve_bird_model_path(tmp_path))
    assert chosen == tmp_path / "models" / "birdy11n.pt"


def test_repo_default_is_birdy11n():
    chosen = Path(resolve_bird_model_path())
    assert chosen.name == "birdy11n.pt"
    assert chosen.is_file()
    assert chosen.stat().st_size > 1_000_000
