"""Bám tâm bão trên trường MSLP dự báo theo quy tắc WGNE (Yamaguchi và cs. 2017, 2025)."""
import numpy as np
import pandas as pd

from stormtrack.geo import great_circle_km

SEARCH_KM = 500.0   # bán kính tìm quanh điểm dự đoán và bán kính phải là cực tiểu
ENV_KM = 1000.0     # bán kính lấy trung bình môi trường
MIN_DEPTH_PA = 200.0
EDGE_CELLS = 2
# Làm mịn Gauss (độ lệch chuẩn 2 ô lưới = 0,5 độ theo cả hai trục, đẳng hướng theo ô chứ không theo km:
# khoảng 56 km theo vĩ tuyến, 43 km theo kinh tuyến ở 40N) trước khi tìm tâm: xoáy ban đầu
# của GFS rất nhọn, FourCastNet để lại vết áp thấp đứng yên ở ô cũ nên tracker bắt nhầm bão.
# Đo trên 250 t0: tâm FCN đứng yên sau 6 h giảm 34% -> 3%, sai số 72-120 h của cả 3 mô hình đổi < 15 km.
SMOOTH_CELLS = 2.0
PMIN_CELLS = 2      # pmin là cực tiểu trường gốc trong cửa sổ +-2 ô quanh tâm tìm trên trường mịn


def smooth(p, sigma_cells):
    """Lọc Gauss tách được theo hai trục cuối (vĩ độ, kinh độ), lấy biên bằng giá trị mép."""
    if sigma_cells <= 0:
        return p
    r = int(3 * sigma_cells)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma_cells**2))
    k /= k.sum()
    for ax in (-2, -1):
        n = p.shape[ax]
        pad = [(0, 0)] * p.ndim
        pad[ax] = (r, r)
        q = np.pad(p, pad, mode="edge")
        p = sum(w * np.take(q, np.arange(i, i + n), axis=ax) for i, w in enumerate(k))
    return p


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


def track(msl, lat0, lon0, max_lead_h=120, smooth_cells=SMOOTH_CELLS):
    """Vị trí tâm tìm trên trường đã làm mịn; pmin_hpa là cực tiểu trường gốc trong +-PMIN_CELLS ô quanh tâm."""
    lat, lon = msl.latitude.values, msl.longitude.values
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    n = min(msl.sizes["time"], max_lead_h // 6 + 1)
    out = np.full((n, 3), np.nan)
    raw = msl.values[:n]
    if not np.isfinite(raw).all():
        # NaN làm mọi phép so sánh trong _find_center sai, áp thấp nông sẽ lọt qua
        raise ValueError("msl có NaN hoặc vô cực")
    ps = smooth(raw.astype("float64"), smooth_cells)
    guess = (lat0, lon0)
    for k in range(n):
        c = _find_center(ps[k], lat, lon, glat, glon, *guess)
        if c is None:
            break
        i, j = c
        win = raw[k][max(i - PMIN_CELLS, 0):i + PMIN_CELLS + 1, max(j - PMIN_CELLS, 0):j + PMIN_CELLS + 1]
        out[k] = lat[i], lon[j], win.min() / 100
        if k == 0:
            guess = tuple(out[0, :2])
        else:
            guess = tuple(2 * out[k, :2] - out[k - 1, :2])
    return pd.DataFrame({"lead_h": np.arange(n) * 6, "lat": out[:, 0], "lon": out[:, 1], "pmin_hpa": out[:, 2]})
