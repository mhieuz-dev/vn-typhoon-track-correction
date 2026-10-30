"""Dòng dẫn, dòng thông gió Venti2 (Liu 2026) và đứt gió trên trường GFS cắt bởi gfs.fetch_fields."""
import numpy as np

from stormtrack.geo import _east_north_km, great_circle_km
from stormtrack.gfs import FIELDS

KM_PER_DEG = 111.195
# tầng 850-300 hPa, trọng số = nửa khoảng áp suất tới mực kề (Global Constraints của plan bước 3)
_DP = {850: 75, 700: 125, 600: 100, 500: 100, 400: 100, 300: 50}
WEIGHTS = {p: w / sum(_DP.values()) for p, w in _DP.items()}


def _inside(ds, lat, lon, r):
    """Vòng bán kính r độ quanh tâm nằm trọn trong ô cắt; ngoài ô thì chỉ số numpy âm sẽ quay vòng im lặng."""
    if not np.isfinite([lat, lon]).all():
        return False
    la, lo = ds.latitude.values, ds.longitude.values
    dlon = r / np.cos(np.radians(min(abs(lat) + r, 89.0)))
    # bất đẳng thức chặt: điểm nằm đúng mép làm nội suy song tuyến đọc hàng/cột kế tiếp ngoài mảng
    return la.min() < lat - r and lat + r < la.max() and lo.min() < lon - dlon and lon + dlon < lo.max()


def _lon(ds, lon):
    """Đưa kinh độ về cùng quy ước với ô cắt (85-195): -178 thành 182."""
    return lon + 360 if np.isfinite(lon) and lon < ds.longitude.values.min() else lon


def _grid(ds):
    return np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")


def _layer_mean(ds, mask):
    """Trung bình trọng số cos(vĩ độ) trên mask, rồi trọng số áp suất 850-300 hPa."""
    w = np.cos(np.radians(ds.latitude.values))[:, None] * mask
    out = np.zeros(2)
    for p, wp in WEIGHTS.items():
        out += wp * np.array([(ds[c].sel(level=p).values * w).sum() / w.sum() for c in ("u", "v")])
    return out


def steering(ds, lat, lon, r_in=3.0, r_out=5.0):
    """Dòng dẫn (u, v) m/s: trung bình gió trên vành r_in-r_out độ cung quanh tâm, tầng 850-300 hPa."""
    lon = _lon(ds, lon)
    if not _inside(ds, lat, lon, r_out):
        return np.array([np.nan, np.nan])
    glat, glon = _grid(ds)
    d = great_circle_km(glat, glon, lat, lon) / KM_PER_DEG
    return _layer_mean(ds, (d >= r_in) & (d <= r_out))


def shear(ds, lat, lon, r=5.0):
    """Đứt gió (u200 - u850, v200 - v850) trung bình trong r độ quanh tâm."""
    lon = _lon(ds, lon)
    if not _inside(ds, lat, lon, r):
        return np.array([np.nan, np.nan])
    glat, glon = _grid(ds)
    mask = great_circle_km(glat, glon, lat, lon) / KM_PER_DEG <= r
    w = np.cos(np.radians(ds.latitude.values))[:, None] * mask
    return np.array([((ds[c].sel(level=200).values - ds[c].sel(level=850).values) * w).sum() / w.sum()
                     for c in ("u", "v")])


def _bilinear(field, lat_axis, lon_axis, lat, lon):
    """Nội suy song tuyến trên lưới đều (vĩ độ giảm dần)."""
    fi = (lat_axis[0] - lat) / (lat_axis[0] - lat_axis[1])
    fj = (lon - lon_axis[0]) / (lon_axis[1] - lon_axis[0])
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    di, dj = fi - i0, fj - j0
    f = field
    return ((1 - di) * (1 - dj) * f[i0, j0] + (1 - di) * dj * f[i0, j0 + 1]
            + di * (1 - dj) * f[i0 + 1, j0] + di * dj * f[i0 + 1, j0 + 1])


def disc_mean(ds, lat, lon, r=5.0, dr=0.5, n_az=24):
    """Trung bình (u, v) trên đúng lưới cực của venti2, trọng số bán kính, tầng 850-300 hPa, không lọc sóng.
    Bằng venti2 về toán học (trung bình trọn vòng triệt tiêu mọi sóng khác sóng 1); để ghim kết luận đó."""
    lon = _lon(ds, lon)
    if not _inside(ds, lat, lon, r):
        return np.array([np.nan, np.nan])
    radii = np.arange(dr, r + dr / 2, dr)
    az = np.radians(np.arange(n_az) * 360 / n_az)
    rr, aa = np.meshgrid(radii, az, indexing="ij")
    plat, plon = lat + rr * np.cos(aa), lon + rr * np.sin(aa) / np.cos(np.radians(lat))
    la, lo = ds.latitude.values, ds.longitude.values
    w = np.broadcast_to(radii[:, None], rr.shape)
    out = np.zeros(2)
    for p, wp in WEIGHTS.items():
        for k, c in enumerate(("u", "v")):
            x = _bilinear(ds[c].sel(level=p).values, la, lo, plat, plon)
            out[k] += wp * (x * w).sum() / w.sum()
    return out


def venti2(ds, lat, lon, r=5.0, dr=0.5, n_az=24):
    """Dòng thông gió Venti2 (u, v) m/s theo Liu 2026: không trừ vận tốc bão, đổi gió sang Vt, Vr quanh tâm,
    giữ sóng số 1 theo phương vị, dựng lại u, v, trung bình trọng số bán kính trong r độ, tầng 850-300 hPa."""
    lon = _lon(ds, lon)
    if not _inside(ds, lat, lon, r):
        return np.array([np.nan, np.nan])
    radii = np.arange(dr, r + dr / 2, dr)
    az = np.radians(np.arange(n_az) * 360 / n_az)              # phương vị từ bắc, theo chiều kim đồng hồ
    rr, aa = np.meshgrid(radii, az, indexing="ij")
    # điểm lưới cực trên mặt phẳng cục bộ (cùng phép chiếu với _east_north_km)
    plat = lat + rr * np.cos(aa)
    plon = lon + rr * np.sin(aa) / np.cos(np.radians(lat))
    la, lo = ds.latitude.values, ds.longitude.values
    er_x, er_y = np.sin(aa), np.cos(aa)                        # hướng ra ngoài
    et_x, et_y = -np.cos(aa), np.sin(aa)                       # tiếp tuyến ngược chiều kim đồng hồ
    out = np.zeros(2)
    for p, wp in WEIGHTS.items():
        u = _bilinear(ds.u.sel(level=p).values, la, lo, plat, plon)
        v = _bilinear(ds.v.sel(level=p).values, la, lo, plat, plon)
        vr, vt = u * er_x + v * er_y, u * et_x + v * et_y
        wn1 = []
        for x in (vr, vt):
            c = np.fft.fft(x, axis=1)
            keep = np.zeros_like(c)
            keep[:, 1], keep[:, -1] = c[:, 1], c[:, -1]
            wn1.append(np.fft.ifft(keep, axis=1).real)
        vr1, vt1 = wn1
        u1, v1 = vr1 * er_x + vt1 * et_x, vr1 * er_y + vt1 * et_y
        w = np.broadcast_to(radii[:, None], u1.shape)
        out += wp * np.array([(u1 * w).sum() / w.sum(), (v1 * w).sum() / w.sum()])
    return out


def patch(ds, lat, lon, half_deg=5.0):
    """Ô (16, 21, 21) float32 theo thứ tự gfs.FIELDS, tâm là điểm lưới gần nhất; NaN ngoài ô cắt hoặc khi thiếu vị trí."""
    lon = _lon(ds, lon)
    n = int(round(half_deg / 0.5))
    out = np.full((len(FIELDS), 2 * n + 1, 2 * n + 1), np.nan, dtype="float32")
    if not np.isfinite([lat, lon]).all():
        return out
    la, lo = ds.latitude.values, ds.longitude.values
    i = int(round((la[0] - lat) / 0.5))
    j = int(round((lon % 360 - lo[0]) / 0.5)) if lon % 360 >= lo[0] else int(round((lon - lo[0]) / 0.5))
    for k, (c, p) in enumerate(FIELDS):
        arr = ds[c].sel(level=p).values if c != "r" else ds.r.sel(level_r=p).values
        for di in range(-n, n + 1):
            ii = i + di
            if not 0 <= ii < la.size:
                continue
            jj = np.arange(j - n, j + n + 1)
            ok = (jj >= 0) & (jj < lo.size)
            out[k, di + n, ok] = arr[ii, jj[ok]]
    return out
