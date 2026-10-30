"""Lệch gió: vận tốc bão trong quỹ đạo dự báo AI so với dòng dẫn GFS tại cùng hạn và vị trí."""
import numpy as np
import pandas as pd

from stormtrack.geo import _east_north_km

KEYS = ["model", "sid", "t0", "lead_h"]
# vị trí AI rơi đúng lưới 0,25 độ: trên 6 h sai số làm tròn ~0,5 m/s mỗi thành phần, ngang vận tốc bão chậm
# (phân vị 10 của vận tốc 6 h là 1,75 m/s), nên lấy hiệu 12 h
WINDOW_H = 12
MIN_SPEED = 1.0   # m/s; dưới mức này hướng đi hoặc hướng dòng dẫn không xác định


def motion(tracks, window_h=WINDOW_H):
    """mv_u, mv_v (m/s) từ vị trí hạn L - window_h tới hạn L của từng quỹ đạo; thiếu điểm đầu hoặc cuối cho NaN."""
    t = tracks.sort_values(KEYS)
    prev = t.assign(lead_h=t.lead_h + window_h)[KEYS + ["lat", "lon"]]
    m = t.merge(prev, on=KEYS, how="left", suffixes=("", "_p"))
    x, y = _east_north_km(m.lat_p, m.lon_p, m.lat, m.lon)
    m["mv_u"], m["mv_v"] = np.asarray(x) * 1000 / (window_h * 3600), np.asarray(y) * 1000 / (window_h * 3600)
    return m[KEYS + ["mv_u", "mv_v"]].reset_index(drop=True)


def lech_gio(motion_df, env_df):
    """Thêm dv = mv - steer và goc_deg: góc từ hướng dòng dẫn tới hướng đi, dương là lệch phải, trong -180..180;
    NaN khi tốc độ bão hoặc dòng dẫn dưới MIN_SPEED."""
    m = motion_df.merge(env_df[KEYS + ["steer_u", "steer_v"]], on=KEYS)
    m["dv_u"], m["dv_v"] = m.mv_u - m.steer_u, m.mv_v - m.steer_v
    b_mv = np.degrees(np.arctan2(m.mv_u, m.mv_v))           # phương vị từ bắc, theo chiều kim đồng hồ
    b_st = np.degrees(np.arctan2(m.steer_u, m.steer_v))
    still = (np.hypot(m.mv_u, m.mv_v) < MIN_SPEED) | (np.hypot(m.steer_u, m.steer_v) < MIN_SPEED)
    m["goc_deg"] = ((b_mv - b_st + 180) % 360 - 180).where(~still)
    return m
