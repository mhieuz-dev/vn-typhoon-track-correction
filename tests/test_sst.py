import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.sst import sst_quanh, url_sst


def _luoi(val=28.0):
    lat = np.arange(-89.875, 90, 0.25)
    lon = np.arange(0.125, 360, 0.25)
    a = np.full((lat.size, lon.size), val, dtype="float32")
    return xr.DataArray(a, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))


def test_sst_quanh_bo_dat_lien():
    da = _luoi()
    da.loc[dict(lat=slice(15, 25), lon=slice(105, 110))] = np.nan
    da.loc[dict(lat=slice(15, 25), lon=slice(110, 115))] = 30.0
    v = sst_quanh(da, 20.0, 110.0, 200)
    assert np.isclose(v, 30.0, atol=1e-3)
    assert np.isnan(sst_quanh(da, 20.0, 107.5, 100))


def test_sst_quanh_qua_180():
    da = _luoi(20.0)
    da.loc[dict(lon=slice(180, 182))] = 30.0
    v = sst_quanh(da, 10.0, 179.9, 100)
    assert 20.0 < v < 30.0
    # cùng điểm viết theo kinh độ âm cho cùng kết quả
    assert np.isclose(v, sst_quanh(da, 10.0, -180.1, 100))


def test_sst_quanh_lon_gan_0():
    da = _luoi(20.0)
    da.loc[dict(lon=slice(359, 360))] = 30.0
    assert 20.0 < sst_quanh(da, 0.0, 0.1, 100) < 30.0


def test_sst_dung_ngay_truoc():
    u = url_sst(pd.Timestamp("2024-09-05 00:00"))
    assert u.endswith("/202409/oisst-avhrr-v02r01.20240904.nc")
    assert url_sst(pd.Timestamp("2024-09-01 12:00")).endswith("/202408/oisst-avhrr-v02r01.20240831.nc")
