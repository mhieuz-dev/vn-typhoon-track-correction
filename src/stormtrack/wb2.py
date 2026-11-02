"""Trường gió, ẩm cho tầng D2 từ WeatherBench2 lưới 1,5° (Sửa đổi 1 của plans/2026-11-03-gd2-chot-quy-trinh.md): hạn
24-120 giờ là dự báo Pangu khởi tạo ERA5, hạn 0 là ERA5 tại t0 (phân tích lúc khởi tạo, không phải tương lai). Nội suy
song tuyến về lưới 0,5° của gfs.fetch_fields để dùng nguyên flow.steering, venti2, shear, patch."""
import functools

import numpy as np
import xarray as xr

from stormtrack.gfs import LEVELS, LEVELS_R

WB2 = "https://storage.googleapis.com/weatherbench2/datasets"
ZARR = {"pangu": "pangu/2018-2022_0012_240x121_equiangular_with_poles_conservative.zarr",
        "era5": "era5/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"}
_TEN = {"u": "u_component_of_wind", "v": "v_component_of_wind", "t": "temperature", "q": "specific_humidity"}


@functools.lru_cache(maxsize=None)   # mở kho zarr tốn vài giây: mỗi tiến trình mở một lần
def _mo(ten):
    return xr.open_zarr(f"{WB2}/{ZARR[ten]}", consolidated=True)


def rh_tu_q(q, t, p_hpa):
    """Độ ẩm tương đối % so với nước (Bolton 1980) từ q kg/kg, T K, áp suất hPa."""
    e = q * p_hpa / (0.622 + 0.378 * q)
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return 100 * e / es


def fetch_fields_wb2(t0, lead_h, box=(-5, 60, 85, 195)):
    """Cùng định dạng gfs.fetch_fields: u, v (level, latitude, longitude) m/s, r (level_r, ...) %, vĩ độ giảm dần,
    lon liền mạch theo box (được vượt 360)."""
    lat0, lat1, lon0, lon1 = box
    ds = _mo("era5").sel(time=t0) if lead_h == 0 else _mo("pangu").sel(time=t0, prediction_timedelta=lead_h)
    ds = ds[list(_TEN.values())].rename({v: k for k, v in _TEN.items()})
    ds = xr.concat([ds, ds.assign_coords(longitude=ds.longitude + 360)], dim="longitude")
    ds = ds.sel(latitude=slice(lat0 - 3, lat1 + 3), longitude=slice(lon0 - 3, lon1 + 3)).load()
    la = np.arange(lat1, lat0 - 0.25, -0.5)
    lo = np.arange(lon0, lon1 + 0.25, 0.5)
    g = ds.interp(latitude=la, longitude=lo)
    uv = g[["u", "v"]].sel(level=list(LEVELS)).transpose("level", "latitude", "longitude")
    tq = g[["t", "q"]].sel(level=list(LEVELS_R)).transpose("level", "latitude", "longitude")
    p = np.array(LEVELS_R, float)[:, None, None]
    r = np.clip(rh_tu_q(tq.q.values, tq.t.values, p), 0, 100).astype("float32")
    out = xr.Dataset({"u": uv.u.astype("float32"), "v": uv.v.astype("float32")})
    out["r"] = (("level_r", "latitude", "longitude"), r)
    out = out.assign_coords(level_r=list(LEVELS_R)).drop_vars(["time", "prediction_timedelta"], errors="ignore")
    if not np.isfinite(out.u.values).all() or np.abs(out.u.values).max() > 150:
        raise ValueError(f"WB2 {t0} {lead_h}: gió NaN hoặc ngoài khoảng")
    return out
