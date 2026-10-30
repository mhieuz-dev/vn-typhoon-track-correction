"""CLIPER5 Tây Bắc Thái Bình Dương (khí hậu và quán tính) theo Aberson và Sampson (2003, MWR 131, 1491-1497).

Sáu biến gốc tại t0: LAT, LON, INT (m/s), DAY (ngày trong năm), U, V (chuyển động 12 h trước t0). Ứng viên là
biến gốc và mọi tích bậc hai (27 số hạng); đích là độ dịch đông và bắc (km) của từng khoảng 12 h tới 120 h, mỗi
khoảng và mỗi thành phần một phương trình, chọn tiến dần giữ số hạng có ý nghĩa 95%.
"""
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

from stormtrack.cv import LEADS
from stormtrack.geo import _east_north_km, dich_km, wrap_lon

BASE = ("LAT", "LON", "INT", "DAY", "U", "V")
TERMS = BASE + tuple(f"{a}*{b}" for a, b in combinations_with_replacement(BASE, 2))
KT_TO_MS = 0.5144
STEPS_H = tuple(range(12, 121, 12))


def bien_cliper(storms, times):
    """Biến gốc cho mỗi (sid, t0) trong times; U, V NaN khi best track không có điểm đúng t0 - 12 h."""
    pos = storms[["sid", "time", "lat", "lon", "wind"]]
    b = times[["sid", "t0"]].merge(pos.rename(columns={"time": "t0"}), on=["sid", "t0"])
    prev = pos[["sid", "time", "lat", "lon"]].rename(columns={"time": "t0", "lat": "lat_p", "lon": "lon_p"})
    b = b.merge(prev.assign(t0=prev.t0 + pd.Timedelta(hours=12)), on=["sid", "t0"], how="left")
    x, y = _east_north_km(b.lat_p, b.lon_p, b.lat, b.lon)
    ms = 1000 / (12 * 3600)
    return pd.DataFrame({"sid": b.sid, "t0": b.t0, "LAT": b.lat, "LON": wrap_lon(b.lon), "INT": b.wind * KT_TO_MS,
                         "DAY": b.t0.dt.day_of_year.astype(float), "U": np.asarray(x) * ms, "V": np.asarray(y) * ms})


def _terms(b):
    out = {t: b[t].to_numpy(float) for t in BASE}
    for a, c in combinations_with_replacement(BASE, 2):
        out[f"{a}*{c}"] = out[a] * out[c]
    return pd.DataFrame(out, index=b.index)


def _rss(A, y):
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ coef
    return float(r @ r)


def _chon_tien(X, y, alpha=0.05):
    """Chọn tiến dần: mỗi bước thêm số hạng có F từng phần lớn nhất, dừng khi p của nó không dưới alpha."""
    n = len(y)
    chosen, left = [], list(X.columns)
    A = np.ones((n, 1))
    rss = _rss(A, y)
    while left:
        best = None
        for c in left:
            A1 = np.column_stack([A, X[c].to_numpy(float)])
            r1 = _rss(A1, y)
            dof = n - A1.shape[1]
            F = (rss - r1) / (r1 / dof) if r1 > 0 else np.inf
            if best is None or F > best[1]:
                best = (c, F, r1, dof)
        c, F, r1, dof = best
        if f_dist.sf(F, 1, dof) >= alpha:
            break
        chosen.append(c)
        left.remove(c)
        A = np.column_stack([A, X[c].to_numpy(float)])
        rss = r1
    return chosen


def khop_cliper(storms, seasons, alpha=0.05, min_wind=0):
    """Khớp 20 phương trình trên các mốc 00/06/12/18 UTC của các mùa seasons mà điểm là xoáy thuận nhiệt đới, gió
    từ min_wind kt và có chuyển động 12 h trước. Khoảng 12 h thứ k chỉ dùng mẫu có đủ điểm best track từ t0 tới 12k h.
    Mặc định min_wind=0 là cách bài gốc (mọi mốc xoáy thuận nhiệt đới, kể cả áp thấp). Chỉ chọn tiến, không loại
    lùi; mốc thiếu gió bị bỏ.
    Trả {(giờ cuối khoảng, "e"/"n"): (số hạng đã chọn, hệ số [chặn, ...])}."""
    s = storms[storms.season.isin(list(seasons))]
    t = s[s.time.dt.hour.isin([0, 6, 12, 18]) & (s.time.dt.minute == 0) & s.tc.astype(bool) & (s.wind >= min_wind)]
    b = bien_cliper(s, t.rename(columns={"time": "t0"})).dropna(subset=["U", "V"]).reset_index(drop=True)
    if b.empty:
        raise ValueError("không có mẫu phát triển nào thỏa tiêu chí")
    pos = s[["sid", "time", "lat", "lon"]]
    for h in (0, *STEPS_H):
        p = pos.rename(columns={"time": "t0", "lat": f"lat{h}", "lon": f"lon{h}"})
        b = b.merge(p.assign(t0=p.t0 - pd.Timedelta(hours=h)), on=["sid", "t0"], how="left")
    X = _terms(b)
    model, ok = {}, np.ones(len(b), bool)
    for h0, h in zip((0, *STEPS_H[:-1]), STEPS_H):
        ok &= b[f"lat{h}"].notna().to_numpy()
        de, dn = _east_north_km(b[f"lat{h0}"], b[f"lon{h0}"], b[f"lat{h}"], b[f"lon{h}"])
        for comp, y in (("e", np.asarray(de)), ("n", np.asarray(dn))):
            Xk, yk = X[ok], y[ok]
            chosen = _chon_tien(Xk, yk, alpha)
            A = np.column_stack([np.ones(ok.sum()), Xk[chosen].to_numpy(float)])
            model[(h, comp)] = (chosen, np.linalg.lstsq(A, yk, rcond=None)[0])
    return model


def du_bao_cliper(model, bien):
    """Quỹ đạo CLIPER ở LEADS: cộng dồn độ dịch từng khoảng 12 h từ vị trí t0; mẫu thiếu U, V không có dự báo."""
    b = bien.dropna(subset=["U", "V"]).reset_index(drop=True)
    X = _terms(b)
    lat, lon = b.LAT.to_numpy(float), b.LON.to_numpy(float)
    out = []
    for h in STEPS_H:
        d = {}
        for comp in ("e", "n"):
            chosen, coef = model[(h, comp)]
            d[comp] = coef[0] + X[chosen].to_numpy(float) @ coef[1:]
        lat, lon = dich_km(lat, lon, d["e"], d["n"])
        if h in LEADS:
            out.append(pd.DataFrame({"model": "CLIP", "sid": b.sid, "t0": b.t0, "lead_h": h, "lat": lat, "lon": lon}))
    return pd.concat(out, ignore_index=True)
