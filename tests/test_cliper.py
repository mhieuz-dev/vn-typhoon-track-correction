import numpy as np
import pandas as pd
import pytest

from stormtrack.cliper import _chon_tien, bien_cliper, du_bao_cliper, khop_cliper
from stormtrack.geo import dich_km, great_circle_km

T0 = pd.Timestamp("2000-08-01 00:00")


def _storm(sid, lat, lon, u, v, season=2000, t_start=T0 - pd.Timedelta(hours=12), n=23, wind=50.0):
    """Bão đi thẳng vận tốc (u, v) m/s, điểm 6 giờ một từ t_start."""
    rows, la, lo = [], lat, lon
    for k in range(n):
        rows.append((sid, season, t_start + pd.Timedelta(hours=6 * k), la, lo, wind, True))
        la, lo = dich_km(la, lo, u * 6 * 3.6, v * 6 * 3.6)
        la, lo = float(la), float(lo)
    return pd.DataFrame(rows, columns=["sid", "season", "time", "lat", "lon", "wind", "tc"])


def test_bien_cliper_motion():
    s = _storm("A", 15.0, 130.0, -5.0, 0.0)
    b = bien_cliper(s, pd.DataFrame({"sid": ["A", "A"], "t0": [T0 - pd.Timedelta(hours=12), T0]}))
    first, at_t0 = b.iloc[0], b.iloc[1]
    assert np.isnan(first.U) and np.isnan(first.V)
    assert at_t0.U == pytest.approx(-5, abs=0.01) and at_t0.V == pytest.approx(0, abs=0.01)
    assert at_t0.INT == pytest.approx(50 * 0.5144) and at_t0.DAY == T0.day_of_year
    assert at_t0.LAT == pytest.approx(15.0) and at_t0.LON == pytest.approx(s.lon.iloc[2])


def test_stepwise_keeps_only_signal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(2000, 4)), columns=["U", "A", "B", "C"])
    y = 3 * X.U.to_numpy() + rng.normal(scale=0.5, size=2000)
    chosen = _chon_tien(X, y, alpha=0.05)
    assert "U" in chosen and len(chosen) <= 3


def test_cliper_persistence_on_straight_tracks():
    rng = np.random.default_rng(1)
    train = pd.concat([_storm(f"T{i}", rng.uniform(10, 25), rng.uniform(120, 150), rng.uniform(-8, 2),
                              rng.uniform(0, 6), wind=rng.uniform(35, 120)) for i in range(200)])
    model = khop_cliper(train, seasons=[2000])
    test = _storm("X", 18.0, 135.0, -4.0, 3.0, season=2001)
    fc = du_bao_cliper(model, bien_cliper(test, pd.DataFrame({"sid": ["X"], "t0": [T0]}))).set_index("lead_h")
    truth = test.set_index("time")
    e = great_circle_km(fc.loc[120, "lat"], fc.loc[120, "lon"], truth.loc[T0 + pd.Timedelta(hours=120), "lat"],
                        truth.loc[T0 + pd.Timedelta(hours=120), "lon"])
    assert e < 50


def test_du_bao_cliper_leads_and_missing_motion():
    rng = np.random.default_rng(2)
    train = pd.concat([_storm(f"T{i}", rng.uniform(10, 25), rng.uniform(120, 150), rng.uniform(-8, 2),
                              rng.uniform(0, 6), wind=rng.uniform(35, 120)) for i in range(60)])
    model = khop_cliper(train, seasons=[2000])
    test = _storm("X", 18.0, 135.0, -4.0, 3.0, season=2001)
    b = bien_cliper(test, pd.DataFrame({"sid": ["X", "X"], "t0": [T0 - pd.Timedelta(hours=12), T0]}))
    fc = du_bao_cliper(model, b)
    assert set(fc.model) == {"CLIP"} and sorted(fc.lead_h.unique()) == [24, 48, 72, 96, 120]
    assert set(fc.t0) == {T0}          # mốc đầu không có chuyển động 12 h trước nên không có dự báo


def test_min_wind_controls_development_sample():
    # tái lập Aberson và Sampson 2003 cần cả áp thấp nhiệt đới trong mẫu phát triển
    rng = np.random.default_rng(3)
    weak = pd.concat([_storm(f"W{i}", rng.uniform(10, 25), rng.uniform(120, 150), rng.uniform(-8, 2),
                             rng.uniform(0, 6), wind=25.0) for i in range(40)])
    assert len(khop_cliper(weak, seasons=[2000], min_wind=0)) == 20
    with pytest.raises(ValueError):
        khop_cliper(weak, seasons=[2000], min_wind=34)


def test_cliper_across_dateline():
    rng = np.random.default_rng(4)
    train = pd.concat([_storm(f"D{i}", rng.uniform(20, 30), rng.uniform(165, 178), rng.uniform(2, 8),
                              rng.uniform(0, 4), wind=rng.uniform(35, 100)) for i in range(150)])
    model = khop_cliper(train, seasons=[2000])
    test = _storm("Y", 25.0, 176.0, 6.0, 2.0, season=2001)
    fc = du_bao_cliper(model, bien_cliper(test, pd.DataFrame({"sid": ["Y"], "t0": [T0]}))).set_index("lead_h")
    truth = test.set_index("time").loc[T0 + pd.Timedelta(hours=120)]
    assert fc.loc[120, "lon"] > 180 and truth.lon > 180
    assert great_circle_km(fc.loc[120, "lat"], fc.loc[120, "lon"], truth.lat, truth.lon) < 50


def test_default_min_wind_is_paper_method():
    import inspect
    assert inspect.signature(khop_cliper).parameters["min_wind"].default == 0
