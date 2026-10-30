"""So dòng dẫn GFS với dòng dẫn từ gió của chính Pangu tại cùng vị trí dự báo (kiểm chứng RQ3)."""
import numpy as np
import pandas as pd

KEYS = ["sid", "t0", "lead_h"]
MIN_SPEED = 1.0   # m/s; dưới mức này hướng không xác định


def goc_lech(u1, v1, u2, v2):
    """Góc từ hướng (u2, v2) tới hướng (u1, v1), dương là lệch phải, -180..180; NaN khi một vectơ dưới MIN_SPEED."""
    u1, v1, u2, v2 = (np.asarray(x, dtype=float) for x in (u1, v1, u2, v2))
    g = (np.degrees(np.arctan2(u1, v1)) - np.degrees(np.arctan2(u2, v2)) + 180) % 360 - 180
    return np.where((np.hypot(u1, v1) < MIN_SPEED) | (np.hypot(u2, v2) < MIN_SPEED), np.nan, g)


def ghep(pangu, gfs):
    """Ghép dòng dẫn Pangu (cột steer_*) với dòng dẫn GFS ở vị trí Pangu; cả hai "ok"; vị trí phải trùng."""
    p = pangu[pangu.trang_thai == "ok"][KEYS + ["lat", "lon", "steer_u", "steer_v"]]
    g = gfs[(gfs.model == "PANG_v100") & (gfs.trang_thai == "ok")][KEYS + ["lat", "lon", "steer_u", "steer_v"]]
    m = p.merge(g, on=KEYS, suffixes=("_p", "_g"))
    if not (np.allclose(m.lat_p, m.lat_g) and np.allclose(m.lon_p, m.lon_g)):
        raise ValueError("vị trí tính dòng dẫn Pangu và GFS không trùng")
    return m


def _goc_mv(d):
    """Góc từ dòng dẫn Pangu và từ dòng dẫn GFS tới chuyển động mv, NaN ở cả hai khi một trong hai không xác định
    để hai dòng dẫn luôn được so trên đúng cùng các ca."""
    a_p = goc_lech(d.mv_u, d.mv_v, d.steer_u_p, d.steer_v_p)
    a_g = goc_lech(d.mv_u, d.mv_v, d.steer_u_g, d.steer_v_g)
    bad = np.isnan(a_p) | np.isnan(a_g)
    return np.where(bad, np.nan, a_p), np.where(bad, np.nan, a_g)


def sai_huong(m, mv):
    """Sai số hướng |góc| (độ) của từng dòng dẫn so với chuyển động mv, dạng dài (model "pangu"/"gfs", cột err_km
    để dùng chung errors.paired_diff), chỉ các ca có đủ cả hai."""
    d = m.merge(mv[KEYS + ["mv_u", "mv_v"]], on=KEYS)
    a_p, a_g = _goc_mv(d)
    ok = np.isfinite(a_p)
    base = d.loc[ok, KEYS].reset_index(drop=True)
    return pd.concat([base.assign(model="pangu", err_km=np.abs(a_p[ok])),
                      base.assign(model="gfs", err_km=np.abs(a_g[ok]))], ignore_index=True)


def bang_so_sanh(m, mv):
    """Theo hạn: lệch vectơ |Δ| (m/s, trung vị và phân vị 90), tương quan u, v, MAE hướng Pangu so GFS, và MAE hướng
    của chuyển động bão mv (12 h) so với từng dòng dẫn trên n_mv ca có đủ cả hai."""
    d = m.merge(mv[KEYS + ["mv_u", "mv_v"]], on=KEYS, how="left")
    rows = []
    for lead, g in d.groupby("lead_h"):
        dv = np.hypot(g.steer_u_p - g.steer_u_g, g.steer_v_p - g.steer_v_g)
        a_pg = goc_lech(g.steer_u_p, g.steer_v_p, g.steer_u_g, g.steer_v_g)
        a_mp, a_mg = _goc_mv(g)
        corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(g) > 2 else np.nan
        rows.append({"lead_h": lead, "n": len(g), "n_bao": g.sid.nunique(),
                     "lech_vec_tv": float(np.median(dv)), "lech_vec_p90": float(np.percentile(dv, 90)),
                     "corr_u": corr(g.steer_u_p, g.steer_u_g), "corr_v": corr(g.steer_v_p, g.steer_v_g),
                     "mae_huong_pg": float(np.nanmean(np.abs(a_pg))), "n_mv": int(np.isfinite(a_mp).sum()),
                     "mae_huong_mv_pangu": float(np.nanmean(np.abs(a_mp))),
                     "mae_huong_mv_gfs": float(np.nanmean(np.abs(a_mg)))})
    return pd.DataFrame(rows)
