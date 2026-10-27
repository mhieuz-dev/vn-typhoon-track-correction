import numpy as np
import pandas as pd
import pytest

from stormtrack.errors import homogeneous, match_errors, summary

T0 = pd.Timestamp("2024-09-04 00:00")


def _storms():
    times = pd.date_range(T0, periods=9, freq="3h")
    return pd.DataFrame({"sid": "S1", "season": 2024, "name": "YAGI", "time": times,
                         "lat": 15 + 0.1 * np.arange(9), "lon": 115.0, "wind": 80})


def _tracks(model, lat_shift):
    return pd.DataFrame({"model": model, "sid": "S1", "t0": T0, "lead_h": [0, 6, 12, 18, 24],
                         "lat": 15 + 0.2 * np.arange(5) + lat_shift, "lon": 115.0})


def test_lead_matches_best_track_time():
    e = match_errors(_tracks("A", 0.0), _storms())
    # best track tại t0+6h là 15.2, dự báo 15.2 -> sai số 0
    assert e.set_index("lead_h").err_km.loc[6] == pytest.approx(0, abs=1e-6)
    assert 24 in set(e.lead_h) and e.in_scs.all()


def test_lead_beyond_best_track_dropped():
    tr = _tracks("A", 0.0)
    tr = pd.concat([tr, tr.iloc[[-1]].assign(lead_h=120)])
    assert 120 not in set(match_errors(tr, _storms()).lead_h)


def test_homogeneous_drops_missing_model():
    e = pd.concat([match_errors(_tracks("A", 0), _storms()),
                   match_errors(_tracks("B", 0.5).query("lead_h < 24"), _storms())])
    h = homogeneous(e, models=("A", "B"))
    assert 24 not in set(h.lead_h) and set(h.model) == {"A", "B"}


def test_bootstrap_by_storm():
    e = pd.DataFrame({"model": "A", "sid": ["S1", "S2"] * 10, "t0": T0, "lead_h": 24,
                      "err_km": [100.0, 300.0] * 10})
    s = summary(e).iloc[0]
    assert s.n == 20 and s.mean_km == pytest.approx(200)
    assert 100 <= s.ci_lo <= s.ci_hi <= 300


def test_homogeneous_requires_expected_models():
    e = pd.concat([match_errors(_tracks("A", 0), _storms()), match_errors(_tracks("B", 0.5), _storms())])
    assert homogeneous(e, models=("A", "B", "C")).empty
