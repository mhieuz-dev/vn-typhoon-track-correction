import importlib.util
from pathlib import Path


def _load(name):
    p = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_2026_reported_separately():
    # thiet_ke_paper.md mục 4: quỹ đạo 2026 còn PROVISIONAL nên tách bảng riêng
    p = _load("bang_sai_so_tho").PERIODS
    assert list(p["2024-2025"]) == [2024, 2025] and list(p["2026"]) == [2026]
    assert list(p["2021-2023"]) == [2021, 2022, 2023]
