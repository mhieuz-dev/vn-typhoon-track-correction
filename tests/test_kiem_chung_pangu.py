import importlib.util
from pathlib import Path

import numpy as np
import pytest
import pandas as pd


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "kiem_chung_gio_pangu.py"
    spec = importlib.util.spec_from_file_location("kiem_chung_gio_pangu", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ds():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import test_flow
    return test_flow._ds({p: 5.0 for p in test_flow.LEVELS}, {p: -3.0 for p in test_flow.LEVELS})


T0 = pd.Timestamp("2024-09-04 00:00")
PAIRS = pd.DataFrame({"sid": ["S1", "S2"], "t0": [T0, T0]})
TRACKS = pd.DataFrame({"model": "PANG_v100", "sid": ["S1", "S1", "S2", "S2"], "t0": T0, "lead_h": [24, 72, 24, 72],
                       "lat": [19.0, 20.0, 15.0, np.nan], "lon": [116.0, 112.0, 125.0, np.nan]})


def test_job_uses_pangu_position_and_own_wind(monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "LEADS", (24, 72))
    monkeypatch.setattr(mod, "fetch_ai_wind", lambda model, t0, lead: _ds())
    _, df = mod.job(T0, PAIRS, TRACKS)
    s = df.set_index(["sid", "lead_h"])
    assert (s.loc[("S1", 72), "lat"], s.loc[("S1", 72), "lon"]) == (20.0, 112.0)
    assert s.loc[("S1", 24), ["steer_u", "steer_v"]].tolist() == pytest.approx([5.0, -3.0])
    assert s.loc[("S2", 72), "trang_thai"] == "mat_dau" and np.isnan(s.loc[("S2", 72), "steer_u"])


def test_job_missing_file_and_errors(monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "LEADS", (24,))
    monkeypatch.setattr(mod, "fetch_ai_wind", lambda model, t0, lead: None)
    _, df = mod.job(T0, PAIRS, TRACKS)
    assert set(df.trang_thai) == {"missing"}

    def boom(*a):
        raise ValueError("trục thời gian lệch")
    monkeypatch.setattr(mod, "fetch_ai_wind", boom)
    assert mod.job(T0, PAIRS, TRACKS) == (T0, None)
