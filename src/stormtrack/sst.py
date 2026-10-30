"""SST OISST v2.1 (NOAA NCEI, 0,25°, hằng ngày) quanh tâm bão tại t0, lấy ngày trước t0."""
import numpy as np
import pandas as pd

from stormtrack.geo import great_circle_km, wrap_lon

BASE = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"


def url_sst(t0):
    """File của ngày t0 - 1 ngày: trường ngày đó đã đóng trước giờ khởi tạo."""
    d = (pd.Timestamp(t0).normalize() - pd.Timedelta(days=1)).strftime("%Y%m%d")
    return f"{BASE}/{d[:6]}/oisst-avhrr-v02r01.{d}.nc"


def sst_quanh(da, lat, lon, r_km):
    """Trung bình các ô biển (không NaN) trong bán kính r_km; da là DataArray 2 chiều (lat, lon 0-360)."""
    lon = float(wrap_lon(lon))
    dlat = r_km / 111.0 + 0.5
    dlon = dlat / max(np.cos(np.radians(min(abs(lat) + dlat, 89.0))), 0.05)
    sub = da.sel(lat=slice(lat - dlat, lat + dlat))
    lons = sub.lon.values
    d_lon = (lons - lon + 180) % 360 - 180
    sub = sub.isel(lon=np.where(np.abs(d_lon) <= dlon)[0])
    la, lo = np.meshgrid(sub.lat.values, sub.lon.values, indexing="ij")
    v = sub.values
    ok = (great_circle_km(lat, lon, la, lo) <= r_km) & ~np.isnan(v)
    return float(v[ok].mean()) if ok.any() else np.nan
