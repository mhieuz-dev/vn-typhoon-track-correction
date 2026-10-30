"""Gió u, v của chính mô hình AI tại một hạn, cắt cùng ô với gfs.fetch_fields, để kiểm chứng dòng dẫn GFS (RQ3).

Kho NOAA lưu u, v theo khối: trước 2025-05-27 mỗi khối là 1 bước x 13 mực toàn cầu (khoảng 37 MB), từ đó 1 bước x
1 mực (khoảng 1,8 MB). Đọc thẳng bằng h5py: mỗi khối tải đúng một lần (đo 31/10/2026: 79 MB cho một hạn kiểu cũ,
cần 75 MB; qua xarray là 197 MB vì cùng khối bị đọc lại).
"""
import fsspec
import h5py
import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.fetch import forecast_url
from stormtrack.flow import WEIGHTS


def _open_h5(url):
    return h5py.File(fsspec.open(url, block_size=2**20, cache_type="none").open(), "r")


def _times(h):
    """Trục thời gian theo thuộc tính units "X since Y" của biến time."""
    units = h["time"].attrs["units"]
    units = units.decode() if isinstance(units, bytes) else units
    step, _, origin = units.partition(" since ")
    return pd.Timestamp(origin) + pd.to_timedelta(h["time"][:], unit={"hours": "h", "days": "D", "minutes": "min",
                                                                       "seconds": "s"}[step.strip()])


def fetch_ai_wind(model, t0, lead_h, box=(-5, 60, 85, 195)):
    """Dataset u, v (level, latitude, longitude) m/s ở các mực của flow.WEIGHTS, vĩ độ giảm dần, lon 85-195;
    None khi kho không có file."""
    lat0, lat1, lon0, lon1 = box
    try:
        h = _open_h5(forecast_url(model, t0))
    except FileNotFoundError:
        return None
    with h:
        k = lead_h // 6
        t = _times(h)[k]
        if t != t0 + pd.Timedelta(hours=lead_h):
            raise ValueError(f"{model} {t0}: bước {k} là {t}, không phải t0 + {lead_h} h")
        lat, lon, lev = h["latitude"][:], h["longitude"][:], list(h["level"][:])
        if h["u"].shape[1:] != (len(lev), lat.size, lon.size) or not lat[0] > lat[-1]:
            raise ValueError(f"{model} {t0}: bố cục lạ {h['u'].shape}, vĩ độ {lat[0]}..{lat[-1]}")
        ri = np.where((lat <= lat1) & (lat >= lat0))[0]
        ci = np.where((lon >= lon0) & (lon <= lon1))[0]
        li = [lev.index(p) for p in WEIGHTS]
        x = {c: h[c][k, :, ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1][li].astype("float32") for c in ("u", "v")}
    if any(not np.isfinite(a).all() or np.abs(a).max() > 150 for a in x.values()):
        raise ValueError(f"{model} {t0} +{lead_h} h: gió có NaN hoặc ngoài khoảng vật lý (m/s)")
    return xr.Dataset({c: (("level", "latitude", "longitude"), a) for c, a in x.items()},
                      coords={"level": list(WEIGHTS), "latitude": lat[ri], "longitude": lon[ci]})
