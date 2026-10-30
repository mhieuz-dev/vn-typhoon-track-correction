import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormtrack import gio_ai
from stormtrack.flow import WEIGHTS

T0 = pd.Timestamp("2024-09-04 00:00")


def _fake_file(path, shift_h=0):
    """File giả cùng bố cục kho NOAA: (time, level, latitude, longitude), vĩ độ giảm dần, lon 0-359,75."""
    lat = np.arange(90, -90.25, -0.25)
    lon = np.arange(0, 360, 0.25)
    lev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50])
    time = pd.date_range(T0 + pd.Timedelta(hours=shift_h), periods=21, freq="6h")
    u = np.broadcast_to(lev[None, :, None, None] / 100.0 + np.arange(21)[:, None, None, None],
                        (21, lev.size, lat.size, lon.size)).astype("float32")
    ds = xr.Dataset({"u": (("time", "level", "latitude", "longitude"), u),
                     "v": (("time", "level", "latitude", "longitude"), -u)},
                    coords={"time": time, "level": lev, "latitude": lat, "longitude": lon})
    ds.to_netcdf(path, engine="h5netcdf")
    return path


def test_fetch_ai_wind_crops_box_and_picks_lead(tmp_path, monkeypatch):
    f = _fake_file(tmp_path / "pang.nc")
    monkeypatch.setattr(gio_ai, "_open_h5", lambda url: h5py.File(f, "r"))
    ds = gio_ai.fetch_ai_wind("PANG_v100", T0, 72)
    assert list(ds.level.values) == list(WEIGHTS)
    assert float(ds.latitude[0]) == 60 and float(ds.latitude[-1]) == -5
    assert float(ds.longitude[0]) == 85 and float(ds.longitude[-1]) == 195
    # hạn 72 h là bước thứ 12 (u = mực/100 + chỉ số bước)
    assert float(ds.u.sel(level=850).values[0, 0]) == pytest.approx(8.5 + 12)


def test_fetch_ai_wind_rejects_time_axis_not_from_t0(tmp_path, monkeypatch):
    # trục thời gian lệch t0 thì hạn L đọc sai bước, phải dừng
    f = _fake_file(tmp_path / "pang.nc", shift_h=6)
    monkeypatch.setattr(gio_ai, "_open_h5", lambda url: h5py.File(f, "r"))
    with pytest.raises(ValueError):
        gio_ai.fetch_ai_wind("PANG_v100", T0, 72)


def test_fetch_ai_wind_missing_file_returns_none(monkeypatch):
    def nf(url):
        raise FileNotFoundError(url)
    monkeypatch.setattr(gio_ai, "_open_h5", nf)
    assert gio_ai.fetch_ai_wind("PANG_v100", T0, 72) is None
