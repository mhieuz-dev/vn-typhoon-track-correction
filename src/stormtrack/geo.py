"""Khoảng cách trên mặt cầu và tách sai số dọc/ngang quỹ đạo."""
import numpy as np

R_EARTH_KM = 6371.0


def wrap_lon(lon):
    return np.asarray(lon, dtype=float) % 360


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(wrap_lon(lon2) - wrap_lon(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _east_north_km(lat_ref, lon_ref, lat, lon):
    """Toạ độ phẳng cục bộ (km) của điểm so với điểm tham chiếu."""
    dlon = (wrap_lon(lon) - wrap_lon(lon_ref) + 180) % 360 - 180
    k = np.pi / 180 * R_EARTH_KM
    return dlon * k * np.cos(np.radians(lat_ref)), (np.asarray(lat) - lat_ref) * k


def along_cross_km(lat_prev, lon_prev, lat_obs, lon_obs, lat_fc, lon_fc):
    """Sai số dự báo so với vị trí thật, chiếu lên hướng chuyển động thật (prev -> obs).

    along > 0: dự báo đi nhanh hơn; cross > 0: dự báo lệch phải hướng chuyển động.
    """
    mx, my = _east_north_km(lat_obs, lon_obs, lat_obs, lon_obs)
    px, py = _east_north_km(lat_obs, lon_obs, lat_prev, lon_prev)
    ex, ey = _east_north_km(lat_obs, lon_obs, lat_fc, lon_fc)
    ux, uy = mx - px, my - py
    norm = np.hypot(ux, uy)
    ux, uy = ux / norm, uy / norm
    return ex * ux + ey * uy, ex * uy - ey * ux


def dich_km(lat, lon, de_km, dn_km):
    """Vị trí sau khi dịch (de_km đông, dn_km bắc) từ (lat, lon): nghịch đảo đúng của _east_north_km với điểm
    tham chiếu (lat, lon); kinh độ trả về 0-360."""
    k = np.pi / 180 * R_EARTH_KM
    lat = np.asarray(lat, dtype=float)
    return lat + np.asarray(dn_km) / k, wrap_lon(np.asarray(lon) + np.asarray(de_km) / (k * np.cos(np.radians(lat))))


def trung_binh_vi_tri(lats, lons):
    """Trung bình các vị trí trên mặt cầu (trung bình vectơ đơn vị), bỏ NaN; kinh độ 0-360."""
    la, lo = np.radians(np.asarray(lats, dtype=float)), np.radians(np.asarray(lons, dtype=float))
    ok = np.isfinite(la) & np.isfinite(lo)
    if not ok.any():
        return np.nan, np.nan
    la, lo = la[ok], lo[ok]
    x, y, z = (np.cos(la) * np.cos(lo)).mean(), (np.cos(la) * np.sin(lo)).mean(), np.sin(la).mean()
    return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(wrap_lon(np.degrees(np.arctan2(y, x))))
