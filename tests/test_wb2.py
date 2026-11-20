import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormtrack import wb2
from stormtrack.gfs import LEVELS, LEVELS_R, guong_truong

T0 = pd.Timestamp("2018-09-12 00:00")
LV = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]


def _wb2_fake(lead=True):
    lat = np.linspace(-90, 90, 121)
    lon = np.arange(0, 360, 1.5)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    shp = (1, 1, len(LV), 121, 240) if lead else (1, len(LV), 121, 240)
    dims = ("time", "prediction_timedelta", "level", "latitude", "longitude") if lead else ("time", "level", "latitude", "longitude")
    u = np.broadcast_to(lo / 10 + 0 * la, shp).astype("float32")      # u = lon/10 để kiểm nội suy và nối lon
    v = np.broadcast_to(la / 10 + 0 * lo, shp).astype("float32")
    t = np.full(shp, 290.0, "float32")
    q = np.full(shp, 0.01, "float32")
    coords = {"time": [T0], "level": LV, "latitude": lat, "longitude": lon}
    if lead:
        coords["prediction_timedelta"] = [24]
    return xr.Dataset({"u_component_of_wind": (dims, u), "v_component_of_wind": (dims, v), "temperature": (dims, t),
                       "specific_humidity": (dims, q)}, coords=coords).transpose(*dims[:-2], "longitude", "latitude")


def test_rh_bao_hoa_la_100():
    t = np.array([300.0, 273.15])
    p = np.array([850.0, 500.0])
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    q = 0.622 * es / (p - 0.378 * es)
    np.testing.assert_allclose(wb2.rh_tu_q(q, t, p), 100, rtol=1e-6)


def test_cung_dinh_dang_gfs_va_noi_lon_qua_360(monkeypatch):
    monkeypatch.setattr(wb2, "_mo", lambda ten: _wb2_fake(ten == "pangu"))
    ds = wb2.fetch_fields_wb2(T0, 24, box=(0, 20, 350, 370))
    assert list(ds.level.values) == list(LEVELS) and list(ds.level_r.values) == list(LEVELS_R)
    la, lo = ds.latitude.values, ds.longitude.values
    assert la[0] > la[-1] and np.allclose(np.diff(la), -0.5) and np.allclose(np.diff(lo), 0.5)
    assert lo[0] == 350 and lo[-1] == 370
    # u = lon gốc / 10: ở lon 365 là dữ liệu lon 5, ở 352,25 nội suy tuyến tính đúng
    assert ds.u.sel(level=850, longitude=365).isel(latitude=0).item() == pytest.approx(0.5, abs=1e-4)
    assert ds.u.sel(level=850, longitude=352.0).isel(latitude=0).item() == pytest.approx(35.2, abs=1e-4)
    assert ((ds.r >= 0) & (ds.r <= 105)).all()


def test_han_0_lay_era5_khong_lay_pangu(monkeypatch):
    goi = []
    monkeypatch.setattr(wb2, "_mo", lambda ten: goi.append(ten) or _wb2_fake(ten == "pangu"))
    wb2.fetch_fields_wb2(T0, 0, box=(0, 20, 100, 120))
    wb2.fetch_fields_wb2(T0, 24, box=(0, 20, 100, 120))
    assert goi == ["era5", "pangu"]


def test_guong_truong_lat_va_v_doi_dau():
    lat = np.array([-10.0, -20.0])
    ds = xr.Dataset({"u": (("level", "latitude", "longitude"), np.ones((1, 2, 1))),
                     "v": (("level", "latitude", "longitude"), np.array([[[1.0], [2.0]]]))},
                    coords={"level": [850], "latitude": lat, "longitude": [150.0]})
    g = guong_truong(ds)
    assert list(g.latitude.values) == [20.0, 10.0] and list(g.v.values[0, :, 0]) == [-2.0, -1.0] and (g.u == 1).all()
