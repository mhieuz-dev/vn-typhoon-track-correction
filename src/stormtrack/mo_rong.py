"""Tầng dữ liệu mở rộng của bước 5b (plans/2026-11-03-gd2-chot-quy-trinh.md): D1 lưu vực khác WP 2021-2025, D2 mọi
lưu vực 2018-2020. Bán cầu Nam lật gương ngay lúc nạp (Sửa đổi 2)."""
from pathlib import Path

import pandas as pd

from stormtrack.ibtracs import init_times, lat_guong, load_storms

ROOT = Path(__file__).resolve().parents[2]
LUU_VUC = ("EP", "NA", "NI", "SI", "SP", "WP")
GFS_TU = pd.Timestamp("2020-09-30 00:00")   # mốc đầu của PANG_v100_GFS trong kho NOAA (kiểm 03/11/2026)


def mau_tang(tang, csv_path=ROOT / "du_lieu" / "ibtracs" / "all.csv"):
    """Lần khởi tạo (sid, t0, basin, lat0 đã lật gương, lon0) của tầng; basin lấy tại đúng điểm t0."""
    if tang == "D1":
        years, basins = range(2021, 2026), tuple(b for b in LUU_VUC if b != "WP")
    elif tang == "D2":
        years, basins = range(2018, 2021), LUU_VUC
    else:
        raise ValueError(tang)
    # mùa IBTrACS bán cầu Nam y chạy từ 07/(y-1): lấy rộng một mùa mỗi bên rồi lọc theo năm dương lịch của t0, để các
    # lần chia theo năm cắt đúng theo ngày (cùng ngày có chung trạng thái khí quyển giữa các lưu vực)
    s = lat_guong(load_storms(csv_path, range(years.start - 1, years.stop + 1), basins=basins))
    it = init_times(s)
    it = it[it.t0.dt.year.isin(list(years))]
    return it.merge(s.rename(columns={"time": "t0"})[["sid", "t0", "basin"]].drop_duplicates(["sid", "t0"]),
                    on=["sid", "t0"])


def viec(mau):
    """[(nguồn, lưu vực, t0)]; nguồn là tên mô hình NOAA hoặc "PANG_ERA5"."""
    out = []
    for (b, t0), _ in mau.groupby(["basin", "t0"]):
        if t0 >= GFS_TU:
            out += [("PANG_v100", b, t0), ("FOUR_v200", b, t0)]
        else:
            out.append(("PANG_ERA5", b, t0))
    return out
