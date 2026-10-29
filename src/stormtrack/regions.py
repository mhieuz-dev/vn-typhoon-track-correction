"""Khung tọa độ tạm cho Biển Đông và vùng gần bờ Việt Nam (thiet_ke_paper.md mục 4)."""
import numpy as np

SCS_BOX = (5.0, 23.0, 105.0, 120.0)
VN_BOX = (8.0, 23.5, 102.0, 110.5)


def _in_box(lat, lon, box):
    lat0, lat1, lon0, lon1 = box
    lat, lon = np.asarray(lat), np.asarray(lon) % 360
    return (lat >= lat0) & (lat <= lat1) & (lon >= lon0) & (lon <= lon1)


def in_scs(lat, lon):
    return _in_box(lat, lon, SCS_BOX)


def near_vn(lat, lon):
    return _in_box(lat, lon, VN_BOX)
