import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _load(name):
    p = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T0 = pd.Timestamp("2024-09-04 00:00")
INITS = pd.DataFrame({"sid": ["S1"], "name": ["YAGI"], "t0": [T0], "lat0": [18.0], "lon0": [120.0]})
TRACKS = pd.DataFrame({"model": ["PANG_v100", "PANG_v100", "GRAP_v100", "GRAP_v100"], "sid": "S1", "t0": T0,
                       "lead_h": [0, 24, 0, 24], "lat": [18.1, 19.5, 18.1, np.nan], "lon": [120.2, 116.0, 120.2, np.nan]})


def test_positions_lead0_uses_best_track():
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 0)
    assert len(p) == 1 and p.iloc[0].vi_tri == "best_t0"
    assert (p.iloc[0].lat, p.iloc[0].lon) == (18.0, 120.0)


def test_positions_lead_uses_model_forecast_not_best_track():
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 24).set_index("model")
    assert (p.loc["PANG_v100", "lat"], p.loc["PANG_v100", "lon"]) == (19.5, 116.0)
    assert p.loc["PANG_v100", "vi_tri"] == "PANG_v100"


def test_positions_lost_track_stays_nan():
    # GraphCast mất dấu ở 24 h: giữ NaN, không mượn vị trí mô hình khác
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 24).set_index("model")
    assert np.isnan(p.loc["GRAP_v100", "lat"]) and np.isnan(p.loc["GRAP_v100", "lon"])


def test_job_returns_none_on_unexpected_error(monkeypatch, tmp_path):
    # review 29/10: lỗi giải mã hay kiểm giá trị làm sập cả lượt chạy và bỏ kết quả của các t0 khác
    mod = _load("tai_moi_truong")

    def boom(*a, **k):
        raise ValueError("lưới lạ")

    monkeypatch.setattr(mod, "fetch_fields", boom)
    assert mod.job(T0, INITS, TRACKS, tmp_path) == (T0, None)

