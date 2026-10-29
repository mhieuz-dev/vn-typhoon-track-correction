"""Lệch gió: vận tốc bão trong quỹ đạo dự báo AI so với dòng dẫn GFS tại cùng hạn và vị trí."""
import numpy as np
import pandas as pd

from stormtrack.geo import _east_north_km

KEYS = ["model", "sid", "t0", "lead_h"]


def motion(tracks):
    """mv_u, mv_v (m/s) từ vị trí hạn L-6 tới hạn L của từng quỹ đạo; hạn 0 và vị trí thiếu cho NaN."""
    t = tracks.sort_values(KEYS).copy()
    g = t.groupby(["model", "sid", "t0"])
    lat_p, lon_p = g.lat.shift(), g.lon.shift()
    x, y = _east_north_km(lat_p, lon_p, t.lat, t.lon)
    dt = (t.lead_h - g.lead_h.shift()) * 3600
    t["mv_u"], t["mv_v"] = np.asarray(x) * 1000 / dt, np.asarray(y) * 1000 / dt
    return t[KEYS + ["mv_u", "mv_v"]].reset_index(drop=True)


def lech_gio(motion_df, env_df):
    """Thêm dv = mv - steer và goc_deg: góc từ hướng dòng dẫn tới hướng đi, dương là lệch phải, trong -180..180."""
    m = motion_df.merge(env_df[KEYS + ["steer_u", "steer_v"]], on=KEYS)
    m["dv_u"], m["dv_v"] = m.mv_u - m.steer_u, m.mv_v - m.steer_v
    b_mv = np.degrees(np.arctan2(m.mv_u, m.mv_v))           # phương vị từ bắc, theo chiều kim đồng hồ
    b_st = np.degrees(np.arctan2(m.steer_u, m.steer_v))
    m["goc_deg"] = (b_mv - b_st + 180) % 360 - 180
    return m
