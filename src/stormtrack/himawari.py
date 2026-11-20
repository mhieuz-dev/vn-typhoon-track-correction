"""Ô ảnh hồng ngoại Himawari B13 (10,4 µm) quanh tâm bão, tải đúng các đoạn đĩa cần."""
import numpy as np
import pandas as pd
from pyresample import AreaDefinition, SwathDefinition, kd_tree

SWITCH = pd.Timestamp("2022-12-13 00:00")   # Himawari-9 thay Himawari-8
EXT = 5499999.901174725                      # lấy từ satpy ahi_hsd trên file thật 2024-09-04
AREA = AreaDefinition("ahi_fldk_2km", "Himawari full disk 2 km", "geos",
                      "+proj=geos +lon_0=140.7 +h=35785863 +x_0=0 +y_0=0 +a=6378137 +rf=298.257024882273 +units=m",
                      5500, 5500, (-EXT, -EXT, EXT, EXT))
ROWS_PER_SEG = 550


def sat_for(t):
    return "noaa-himawari8" if t < SWITCH else "noaa-himawari9"


def slots(t0):
    """Khung quét dùng cho mốc t0: bắt đầu 10 phút trước (quét xong trước t0), dự phòng 20 phút trước."""
    return [t0 - pd.Timedelta(minutes=10), t0 - pd.Timedelta(minutes=20)]


def candidates(t0):
    """(khung, kho) thử lần lượt: vệ tinh chính rồi vệ tinh kia cùng khung, sau đó khung dự phòng.
    10-11/2025 kho Himawari-9 trống nhưng Himawari-8 có dữ liệu (đo 30/10/2026); cả hai ở 140,7°E."""
    out = []
    for t in slots(t0):
        main = sat_for(t)
        out += [(t, main), (t, "noaa-himawari8" if main == "noaa-himawari9" else "noaa-himawari9")]
    return out


def khung_label(t, sat=None):
    """Nhãn khung đã dùng "YYYYmmddHHMM" + chữ số vệ tinh; nhận cả nhãn cũ 12 ký tự (ghi trước khi có vệ tinh dự
    phòng, lúc đó luôn là vệ tinh chính theo ngày)."""
    if isinstance(t, str):
        if len(t) != 12:
            return t
        t = pd.to_datetime(t, format="%Y%m%d%H%M")
    return f"{t:%Y%m%d%H%M}{(sat or sat_for(t))[-1]}"


def slot_urls(t, segments, sat=None):
    sat = sat or sat_for(t)
    n = sat[-1]
    return [f"https://{sat}.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/"
            f"HS_H0{n}_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S{s:02d}10.DAT.bz2" for s in segments]



def slot_url_mot_file(t, sat=None):
    """Kho 2018-2019 (một phần 2020) lưu cả đĩa B13 thành một file S0101 thay vì 10 đoạn (kiểm 03/11/2026)."""
    sat = sat or sat_for(t)
    return (f"https://{sat}.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/"
            f"HS_H0{sat[-1]}_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S0101.DAT.bz2")


def _wrap(lon):
    return (np.asarray(lon, dtype=float) + 180) % 360 - 180


def _box_indices(lat0, lon0, half_deg):
    """(cột, dòng) trên đĩa của các điểm biên và tâm ô cắt; điểm ngoài đĩa bỏ qua."""
    edge = np.linspace(-half_deg, half_deg, 41)
    pts = [(lat0 + a, lon0 + b) for a in (-half_deg, half_deg) for b in edge]
    pts += [(lat0 + a, lon0 + b) for b in (-half_deg, half_deg) for a in edge] + [(lat0, lon0)]
    out = []
    for la, lo in pts:
        try:
            c, r = AREA.get_array_indices_from_lonlat(_wrap(lo), la)
        except ValueError:
            continue
        if not (np.ma.is_masked(c) or np.ma.is_masked(r)):
            out.append((int(c), int(r)))
    return out


def segments_for_box(lat0, lon0, half_deg=5.12):
    """Các đoạn (1-10, liên tiếp) chứa ô cắt; điểm ngoài đĩa bỏ qua."""
    idx = _box_indices(lat0, lon0, half_deg)
    if not idx:
        return []
    segs = sorted({r // ROWS_PER_SEG + 1 for _, r in idx})
    return list(range(segs[0], segs[-1] + 1))


def window(lat0, lon0, half_deg=5.12, margin=20):
    """(dòng đầu, dòng cuối, cột đầu, cột cuối) trên đĩa bao trọn ô cắt: tính từ mọi điểm biên vì lưới địa tĩnh
    cong, cột ở mép trên/dưới ô lệch khỏi cột ở vĩ độ tâm."""
    idx = _box_indices(lat0, lon0, half_deg)
    if not idx:
        return None
    cols, rows = [c for c, _ in idx], [r for _, r in idx]
    return (max(min(rows) - margin, 0), min(max(rows) + margin + 1, AREA.height),
            max(min(cols) - margin, 0), min(max(cols) + margin + 1, AREA.width))


def crop_bt(bt, lons, lats, lat0, lon0, half_deg=5.12, res_deg=0.04):
    """Ô (256, 256) float16 trên lưới kinh vĩ đều quanh tâm, vĩ độ giảm dần; NaN ngoài vùng có ảnh."""
    n = int(round(2 * half_deg / res_deg))
    tla = lat0 + half_deg - res_deg * (np.arange(n) + 0.5)
    tlo = lon0 - half_deg + res_deg * (np.arange(n) + 0.5)
    glo, gla = np.meshgrid(_wrap(tlo), tla)
    ok = np.isfinite(lons) & np.isfinite(lats)
    src = SwathDefinition(_wrap(lons[ok]), lats[ok])
    dst = SwathDefinition(glo, gla)
    out = kd_tree.resample_nearest(src, np.asarray(bt, dtype="float32")[ok], dst, radius_of_influence=5000,
                                   fill_value=np.nan)
    return out.astype("float16")
