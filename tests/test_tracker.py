import numpy as np
import pytest
import xarray as xr

from stormtrack.geo import great_circle_km
from stormtrack.tracker import smooth, track

LAT = np.arange(50, -0.25, -0.25)
LON = np.arange(95, 180.25, 0.25)
GLAT, GLON = np.meshgrid(LAT, LON, indexing="ij")


def _low(lat, lon, depth_hpa, radius_deg=2.0):
    return -depth_hpa * 100 * np.exp(-((GLAT - lat) ** 2 + (GLON - lon) ** 2) / (2 * radius_deg**2))


def _field(lows_per_step):
    data = np.stack([101000 + sum((_low(*l) for l in lows), np.zeros_like(GLAT)) for lows in lows_per_step])
    return xr.DataArray(data.astype("float32"), dims=("time", "latitude", "longitude"),
                        coords={"time": np.arange(len(lows_per_step)), "latitude": LAT, "longitude": LON})


def test_track_moving_low():
    steps = [[(15, 120 - 0.5 * i, 30)] for i in range(21)]
    tr = track(_field(steps), 15.2, 119.8)
    assert list(tr.lead_h) == list(range(0, 121, 6))
    err = great_circle_km(tr.lat, tr.lon, 15, 120 - 0.5 * np.arange(21))
    assert np.all(err < 30)


def test_track_picks_nearest_low():
    steps = [[(15, 115, 40), (25, 135, 30)]] * 21
    tr = track(_field(steps), 24.5, 134.5)
    assert abs(tr.lat.iloc[0] - 25) < 0.3 and abs(tr.lon.iloc[-1] - 135) < 0.3


def test_track_stops_when_low_fills():
    steps = [[(15, 120, 30)]] * 9 + [[]] * 12
    tr = track(_field(steps), 15, 120)
    assert tr.lat.iloc[:9].notna().all()
    assert tr.lat.iloc[9:].isna().all()


def test_track_rejects_shallow_low():
    tr = track(_field([[(15, 120, 1)]] * 21), 15, 120)
    assert tr.lat.isna().all()


def test_track_pmin_in_hpa():
    tr = track(_field([[(15, 120, 30)]] * 21), 15, 120)
    assert abs(tr.pmin_hpa.iloc[0] - 980) < 0.5


def test_track_stops_when_low_leaves_north_edge():
    steps = [[(40 + i, 140, 30)] for i in range(21)]
    tr = track(_field(steps), 40, 140)
    ok = tr.lat.notna()
    assert ok.iloc[0] and not ok.iloc[-1]
    first_nan = int((~ok).values.argmax())
    assert not ok.iloc[first_nan:].any()
    err = great_circle_km(tr.lat[ok], tr.lon[ok], 40 + np.arange(21)[ok.values], 140)
    assert np.all(err < 30)


def test_track_stops_when_low_crosses_180():
    steps = [[(20, 170 + 1.5 * i, 30)] for i in range(21)]
    tr = track(_field(steps), 20, 170)
    ok = tr.lat.notna()
    err = great_circle_km(tr.lat[ok], tr.lon[ok], 20, 170 + 1.5 * np.arange(21)[ok.values])
    assert np.all(err < 30) and not ok.iloc[-1]


def test_track_ignores_stationary_imprint_of_initial_vortex():
    # Như FourCastNet với JEBI 2024-10-01 12Z: xoáy ban đầu rất nhọn để lại vết áp thấp đứng yên,
    # sâu hơn xoáy thật đang di chuyển; bám theo vết sót là sai bão.
    vortex = [(37 + 0.75 * i, 143 + 0.75 * i, 15, 1.0) for i in range(21)]
    imprint = (37, 143, 17, 0.25)
    steps = [[vortex[i], imprint] if i < 3 else [vortex[i]] for i in range(21)]
    tr = track(_field(steps), 37, 143)
    err = great_circle_km(tr.lat[:6], tr.lon[:6], 37 + 0.75 * np.arange(6), 143 + 0.75 * np.arange(6))
    assert np.all(err < 50)


def test_track_without_smoothing_keeps_old_behaviour():
    # phân tích độ nhạy trong bài cần chạy lại được bản không làm mịn
    vortex = [(37 + 0.75 * i, 143 + 0.75 * i, 15, 1.0) for i in range(21)]
    steps = [[vortex[i], (37, 143, 17, 0.25)] if i < 3 else [vortex[i]] for i in range(21)]
    tr = track(_field(steps), 37, 143, smooth_cells=0)
    assert abs(tr.lat.iloc[1] - 37) < 0.3 and abs(tr.lon.iloc[1] - 143) < 0.3


def test_track_rejects_nan_field():
    # review 29/10: NaN làm cả hai điều kiện (cực tiểu 500 km, sâu 2 hPa) luôn sai nên áp thấp nông vẫn được nhận
    f = _field([[(15, 120, 1)]] * 3)
    f[1, 40, 100] = np.nan
    with pytest.raises(ValueError):
        track(f, 15, 120)


def test_smooth_identity_when_sigma_zero():
    a = np.random.default_rng(0).normal(size=(2, 9, 11))
    assert smooth(a, 0) is a


def test_smooth_keeps_constant_and_linear_fields():
    # nhân chuẩn hoá về 1 và đối xứng: hằng số giữ nguyên mọi nơi, mặt phẳng giữ nguyên xa mép
    c = np.full((1, 30, 40), 101000.0)
    assert np.allclose(smooth(c, 2.0), c)
    i, j = np.meshgrid(np.arange(30), np.arange(40), indexing="ij")
    lin = (3.0 * i - 2.0 * j)[None]
    assert np.allclose(smooth(lin, 2.0)[:, 6:-6, 6:-6], lin[:, 6:-6, 6:-6])


def test_smooth_matches_reference_convolution():
    a = np.random.default_rng(1).normal(size=(2, 20, 25))
    r = 6
    k = np.exp(-np.arange(-r, r + 1) ** 2 / 8.0)
    k /= k.sum()
    ref = a.copy()
    for ax in (1, 2):
        ref = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), ax, ref)
    assert np.allclose(smooth(a, 2.0), ref)


def test_track_pmin_is_raw_minimum_near_center():
    # review 29/10: tâm tìm trên trường mịn, nhưng pmin phải là cực tiểu của trường gốc quanh tâm
    f = _field([[(15, 120, 30, 2.0), (15.25, 120.25, 3, 0.2)]] * 3)
    tr = track(f, 15, 120)
    raw_min = float(f[0].sel(latitude=slice(16, 14), longitude=slice(119, 121)).min()) / 100
    assert tr.pmin_hpa.iloc[0] == pytest.approx(raw_min, abs=1e-3)
