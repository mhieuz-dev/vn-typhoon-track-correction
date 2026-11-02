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


def _fake_bien(ds):
    """msl = 100000 + lon (độ) + 10 * lat: đọc ngược được vị trí của từng ô sau khi cắt."""
    la, lo = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    ds["msl"] = ds.msl.copy(data=np.broadcast_to(100000 + lo + 10 * la, ds.msl.shape).astype("float32").copy())
    return ds


def test_o_luu_vuc_NA_qua_kinh_tuyen_goc_lien_mach(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_open_remote", lambda url: _fake_bien(_fake_global()))
    out = fetch.fetch_crop("PANG_v100", T0, tmp_path, luu_vuc="NA")
    ds = xr.open_dataset(out)
    assert out == tmp_path / "PANG_v100" / "NA" / "2024090400.nc"
    lo = ds.longitude.values
    assert lo[0] == fetch.BOX_LUU_VUC["NA"][2] and lo[-1] == fetch.BOX_LUU_VUC["NA"][3] and (np.diff(lo) == 0.25).all()
    # ô ở lon 365 phải là dữ liệu lon 5 của lưới gốc
    v = ds.msl.isel(time=0).sel(latitude=20, longitude=365.0).item()
    assert v == pytest.approx(100000 + 5 + 200)


def test_o_ban_cau_nam_lat_guong(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_open_remote", lambda url: _fake_bien(_fake_global()))
    ds = xr.open_dataset(fetch.fetch_crop("PANG_v100", T0, tmp_path, luu_vuc="SP"))
    la = ds.latitude.values
    assert la[0] > la[-1] and la.min() >= -5 and la.max() == -fetch.BOX_LUU_VUC["SP"][0]
    # vĩ độ lật +30 là vĩ độ thật -30
    assert ds.msl.isel(time=0).sel(latitude=30, longitude=180.0).item() == pytest.approx(100000 + 180 - 300)


def test_wb2_bat_dau_t0_buoc_6_gio_va_buoc_0_tu_era5(monkeypatch, tmp_path):
    lat = np.arange(-90, 90.25, 0.25)
    lon = np.arange(0, 360, 0.25)
    pg = xr.Dataset({"mean_sea_level_pressure": (("time", "prediction_timedelta", "latitude", "longitude"),
                                                 np.full((1, 40, lat.size, lon.size), 100500.0, "float32"))},
                    coords={"time": [T0], "prediction_timedelta": np.arange(6, 246, 6),
                            "latitude": lat, "longitude": lon})
    e5 = xr.Dataset({"mean_sea_level_pressure": (("time", "latitude", "longitude"),
                                                 np.full((1, lat.size, lon.size), 101000.0, "float32"))},
                    coords={"time": [T0], "latitude": lat, "longitude": lon})
    monkeypatch.setattr(fetch, "_open_wb2", lambda ten: pg if ten == "pangu" else e5)
    ds = xr.open_dataset(fetch.fetch_crop_wb2(T0, tmp_path, "WP"))
    t = pd.to_datetime(ds.time.values)
    assert t[0] == T0 and (np.diff(t) == pd.Timedelta(hours=6)).all() and len(t) == 21
    assert float(ds.msl.isel(time=0).mean()) == 101000.0 and float(ds.msl.isel(time=1).mean()) == 100500.0
    assert ds.latitude.values[0] > ds.latitude.values[-1]
