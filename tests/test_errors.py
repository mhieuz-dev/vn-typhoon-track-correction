import numpy as np
import pandas as pd
import pytest

from stormtrack.errors import homogeneous, match_errors, paired_diff, summary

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


def _pairs(err_a, err_b, sids):
    rows = [("A", sid, T0 + pd.Timedelta(hours=12 * k), 24, ea) for k, (sid, ea) in enumerate(zip(sids, err_a))]
    rows += [("B", sid, T0 + pd.Timedelta(hours=12 * k), 24, eb) for k, (sid, eb) in enumerate(zip(sids, err_b))]
    return pd.DataFrame(rows, columns=["model", "sid", "t0", "lead_h", "err_km"])


def test_paired_diff_constant_gap_is_significant():
    sids = ["S1", "S2", "S3"] * 4
    d = paired_diff(_pairs([100.0] * 12, [150.0] * 12, sids), "A", "B").iloc[0]
    assert d.n == 12 and d.n_bao == 3
    assert d.diff_km == pytest.approx(-50) and d.ci_lo == pytest.approx(-50) and d.ci_hi == pytest.approx(-50)
    assert d.p < 0.01


def test_paired_diff_uses_only_common_cases():
    e = _pairs([100.0, 100.0], [150.0, 900.0], ["S1", "S2"])
    e = e.drop(e.index[(e.model == "A") & (e.sid == "S2")])
    d = paired_diff(e, "A", "B").iloc[0]
    assert d.n == 1 and d.diff_km == pytest.approx(-50)


def test_paired_diff_resamples_storms_not_cases():
    # S1 luôn A tốt hơn 50 km, S2 luôn A kém hơn 50 km: chỉ 2 cơn bão nên không kết luận được
    sids = ["S1", "S2"] * 10
    d = paired_diff(_pairs([100.0, 200.0] * 10, [150.0, 150.0] * 10, sids), "A", "B").iloc[0]
    assert d.diff_km == pytest.approx(0)
    assert d.ci_lo < 0 < d.ci_hi and d.p > 0.5


def test_summary_of_signed_bias_skips_missing():
    # lệch dọc quỹ đạo có dấu; NaN khi best track đứng yên (không xác định được hướng)
    e = pd.DataFrame({"model": "A", "sid": ["S1", "S2", "S3"] * 4, "t0": T0, "lead_h": 24,
                      "along_km": [-40.0, -60.0, np.nan] * 4})
    s = summary(e, value="along_km").iloc[0]
    assert s.n == 8 and s.mean_km == pytest.approx(-50)
    assert -60 <= s.ci_lo <= s.ci_hi <= -40
