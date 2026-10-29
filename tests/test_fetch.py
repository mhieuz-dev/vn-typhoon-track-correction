import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormtrack import fetch

T0 = pd.Timestamp("2024-09-04 00:00")


def _fake_global():
    lat = np.arange(90, -90.25, -0.25)
    lon = np.arange(0, 360, 0.25)
    msl = np.full((41, lat.size, lon.size), 101000.0, dtype="float32")
    return xr.Dataset({"msl": (("time", "latitude", "longitude"), msl)},
                      coords={"time": np.arange(41), "latitude": lat, "longitude": lon})


def test_forecast_url():
    assert fetch.forecast_url("PANG_v100", T0) == (
        "https://noaa-oar-mlwp-data.s3.amazonaws.com/PANG_v100_GFS/2024/0904/"
        "PANG_v100_GFS_2024090400_f000_f240_06.nc")


def test_fetch_crops_box(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_open_remote", lambda url: _fake_global())
    out = fetch.fetch_crop("PANG_v100", T0, tmp_path)
    ds = xr.open_dataset(out)
    assert out == tmp_path / "PANG_v100" / "2024090400.nc"
    assert (ds.latitude.max(), ds.latitude.min()) == (50, 0)
    assert (ds.longitude.min(), ds.longitude.max()) == (95, 180)
    assert ds.msl.dtype == "float32" and ds.sizes["time"] == 21


def test_fetch_skips_existing(tmp_path, monkeypatch):
    p = tmp_path / "PANG_v100" / "2024090400.nc"
    p.parent.mkdir()
    p.write_bytes(b"x")

    def boom(url):
        raise AssertionError("không được gọi mạng")
    monkeypatch.setattr(fetch, "_open_remote", boom)
    assert fetch.fetch_crop("PANG_v100", T0, tmp_path) == p


def test_fetch_404_returns_none(tmp_path, monkeypatch):
    def missing(url):
        raise FileNotFoundError(url)
    monkeypatch.setattr(fetch, "_open_remote", missing)
    assert fetch.fetch_crop("PANG_v100", T0, tmp_path) is None
    assert not (tmp_path / "PANG_v100" / "2024090400.nc").exists()


@pytest.mark.network
@pytest.mark.parametrize("model", ["PANG_v100", "GRAP_v100", "FOUR_v200"])
def test_fetch_real_yagi(tmp_path, model):
    out = fetch.fetch_crop(model, T0, tmp_path)
    ds = xr.open_dataset(out)
    assert float(ds.msl.isel(time=0).min()) < 99000


def test_fetch_handles_ascending_latitude(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_open_remote", lambda url: _fake_global().sortby("latitude"))
    ds = xr.open_dataset(fetch.fetch_crop("PANG_v100", T0, tmp_path))
    assert ds.sizes["latitude"] == 201 and float(ds.latitude[0]) == 50


def test_fetch_rejects_hpa_units(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_open_remote", lambda url: _fake_global() / 100)
    with pytest.raises(ValueError):
        fetch.fetch_crop("PANG_v100", T0, tmp_path)
    assert not (tmp_path / "PANG_v100" / "2024090400.nc").exists()
