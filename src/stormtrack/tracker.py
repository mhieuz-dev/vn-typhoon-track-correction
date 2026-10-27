"""Bám tâm bão trên trường MSLP dự báo theo quy tắc WGNE (Yamaguchi và cs. 2017, 2025)."""
import numpy as np
import pandas as pd

from stormtrack.geo import great_circle_km

SEARCH_KM = 500.0   # bán kính tìm quanh điểm dự đoán và bán kính phải là cực tiểu
ENV_KM = 1000.0     # bán kính lấy trung bình môi trường
MIN_DEPTH_PA = 200.0
EDGE_CELLS = 2


def _find_center(p, lat, lon, glat, glon, lat_g, lon_g):
    """Ứng viên hợp lệ gần điểm dự đoán nhất, hoặc None."""
    near = great_circle_km(glat, glon, lat_g, lon_g) <= SEARCH_KM
    # chỉ xét cực tiểu địa phương 3x3 để giảm số điểm phải kiểm
    pad = np.pad(p, 1, constant_values=np.inf)
    neigh = np.stack([pad[1 + di:pad.shape[0] - 1 + di, 1 + dj:pad.shape[1] - 1 + dj]
                      for di in (-1, 0, 1) for dj in (-1, 0, 1)])
    cand = near & (p <= neigh.min(axis=0))
    # mép khung cắt: áp suất có thể còn giảm ra ngoài khung, không phải tâm thật
    cand[:EDGE_CELLS], cand[-EDGE_CELLS:], cand[:, :EDGE_CELLS], cand[:, -EDGE_CELLS:] = False, False, False, False
    best, best_d = None, np.inf
    for i, j in zip(*np.nonzero(cand)):
        d = great_circle_km(glat, glon, lat[i], lon[j])
        if p[i, j] > p[d <= SEARCH_KM].min():
            continue
        if p[d <= ENV_KM].mean() - p[i, j] < MIN_DEPTH_PA:
            continue
        dg = great_circle_km(lat[i], lon[j], lat_g, lon_g)
        if dg < best_d:
            best, best_d = (i, j), dg
    return best


def track(msl, lat0, lon0, max_lead_h=120):
    lat, lon = msl.latitude.values, msl.longitude.values
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    n = min(msl.sizes["time"], max_lead_h // 6 + 1)
    out = np.full((n, 3), np.nan)
    guess = (lat0, lon0)
    for k in range(n):
        c = _find_center(msl.isel(time=k).values, lat, lon, glat, glon, *guess)
        if c is None:
            break
        out[k] = lat[c[0]], lon[c[1]], msl.isel(time=k).values[c] / 100
        if k == 0:
            guess = tuple(out[0, :2])
        else:
            guess = tuple(2 * out[k, :2] - out[k - 1, :2])
    return pd.DataFrame({"lead_h": np.arange(n) * 6, "lat": out[:, 0], "lon": out[:, 1], "pmin_hpa": out[:, 2]})
