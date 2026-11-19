import importlib.util
from pathlib import Path

import numpy as np
import xarray as xr


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "lai_15_05.py"
    spec = importlib.util.spec_from_file_location("lai_15_05", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ds(f):
    la = np.arange(30.0, -0.25, -0.5)
    lo = np.arange(100.0, 150.25, 0.5)
    L, O = np.meshgrid(la, lo, indexing="ij")
    u = np.stack([f(L, O)] * 2).astype("float32")
    return xr.Dataset({"u": (("level", "latitude", "longitude"), u), "v": (("level", "latitude", "longitude"), -u)},
                      coords={"level": [850, 200], "latitude": la, "longitude": lo})


def test_gop_15_giu_truong_tuyen_tinh_va_xoa_song_ngan():
    m = _load()
    lin = _ds(lambda L, O: 0.3 * L - 0.1 * O)
    g = m.gop_15(lin)
    assert g.u.shape == lin.u.shape and (g.latitude.values == lin.latitude.values).all()
    assert np.isfinite(g.u.values).all()   # mép ô không được NaN: flow nhân trọng số 0 với NaN vẫn ra NaN
    trong = dict(latitude=slice(28, 2), longitude=slice(102, 148))
    assert np.allclose(g.u.sel(**trong), lin.u.sel(**trong), atol=1e-4)
    # sóng bàn cờ bước 0,5 độ bị trung bình 3x3 xoá gần hết
    co = _ds(lambda L, O: np.cos(np.pi * L / 0.5) * np.cos(np.pi * O / 0.5))
    assert np.abs(m.gop_15(co).u.sel(**trong)).max() < 0.2
    # ô 1,5 độ tâm ở bội số 1,5 độ: điểm lưới 1,5 độ giữ đúng trung bình 3x3 quanh nó
    r = _ds(lambda L, O: np.sin(L) + np.cos(2 * O))
    tam = r.u.sel(latitude=slice(15.5, 14.5), longitude=slice(119.5, 120.5)).mean().item()
    assert np.isclose(m.gop_15(r).u.sel(latitude=15.0, longitude=120.0).isel(level=0).item(), tam, atol=1e-5)


def test_lech_vecto_va_huong():
    m = _load()
    d = m.so_cap(np.array([1.0, 0.0]), np.array([0.0, 2.0]), np.array([0.0, 0.0]), np.array([1.0, 2.0]))
    assert np.allclose(d["lech"], [np.sqrt(2), 0.0]) and np.allclose(d["lech_huong"], [90.0, 0.0])


def test_bo_era5_khi_t0_sau_cuoi_kho(monkeypatch):
    import pandas as pd
    m = _load()
    lin = _ds(lambda L, O: 0.3 * L - 0.1 * O)
    monkeypatch.setattr(m, "fetch_fields", lambda t0, lead: lin)
    monkeypatch.setattr(m, "fetch_fields_wb2", lambda t0, lead: lin)
    monkeypatch.setattr(m, "_dac_trung", lambda ds, lat, lon: [0.0] * 6)
    monkeypatch.setattr(m, "ERA5_HET", pd.Timestamp("2021-12-31 18:00"))
    ca = pd.DataFrame({"sid": ["A"], "lat": [15.0], "lon": [125.0]})
    assert [r[2] for r in m.viec(pd.Timestamp("2021-12-31 18:00"), ca)] == ["G05", "G15", "E15"]
    assert [r[2] for r in m.viec(pd.Timestamp("2022-01-01 00:00"), ca)] == ["G05", "G15"]
