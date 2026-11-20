"""Bước 5c: hiệu chuẩn nón bất định của một lần chạy NET. Hệ số co giãn sigma theo hạn của mỗi lần ngoài chỉ ước lượng
trên dự báo ngoài fold bên trong train (trong_*.csv từ scripts/chay_trong.py), rồi áp lên dự báo test của lần đó.
So với nón khí hậu: bán kính cố định theo hạn bằng phân vị p của sai số ngoài fold bên trong (cùng nguồn train), để
đo nón NET có hẹp hơn ở cùng độ phủ không. Mẫu chấm "tc", WP. Ghi hieu_chuan_<tên>_<thiết kế>_<tầng>.csv.
Sau rà soát (15/11/2026): bên trong D2 có mùa 2018-2020 khởi tạo ERA5, sai số nhỏ hơn hẳn ca test khởi tạo GFS, nên nón
khí hậu tính trên cả bể bị hẹp; thêm cột _gfs (nón khí hậu và hệ số c chỉ từ dự báo bên trong có t0 từ GFS_TU) làm
mốc công bằng và phân tích độ nhạy của c. Cột cũ giữ nguyên như đăng ký trước.

Dùng: hieu_chuan_sigma.py <thư mục kết quả> <tên> <thiết kế> <tầng>, ví dụ ket_qua/van_hanh NET-anh-op loso D2."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.errors import chon_mau, match_errors
from stormtrack.hieu_chuan import ban_kinh, do_phu_ci, he_so_scale, nll
from stormtrack.ibtracs import load_storms
from stormtrack.mo_rong import GFS_TU

ROOT = Path(__file__).resolve().parents[1]
P = (0.5, 0.7, 0.9)


def _r(df, storms):
    """Sai số great-circle (km) tại t0 + hạn, chỉ điểm best track còn là xoáy thuận nhiệt đới; giữ sigma_km, fold."""
    e = chon_mau(match_errors(df[["model", "sid", "t0", "lead_h", "lat", "lon"]], storms), "tc")
    e = e.merge(df[["sid", "t0", "lead_h", "sigma_km", "fold", *(["mua_trong"] if "mua_trong" in df else [])]],
                on=["sid", "t0", "lead_h"])
    return e.rename(columns={"err_km": "r_km"})


def _he_so(gi):
    """Hệ số c và bán kính nón khí hậu theo phân vị P từ sai số bên trong gi (r_km, sigma_km, t0) của một fold và hạn:
    trên cả bể và trên phần khởi tạo GFS (t0 từ GFS_TU, cùng nguồn với ca test)."""
    g = gi[gi.t0 >= GFS_TU]
    return {"c": he_so_scale(gi.r_km, gi.sigma_km), "c_gfs": he_so_scale(g.r_km, g.sigma_km),
            **{f"r_khi_hau_{p}": np.quantile(gi.r_km, p) for p in P},
            **{f"r_khi_hau_gfs_{p}": np.quantile(g.r_km, p) for p in P}}


def main():
    thu_muc, ten, tk, tang = Path(sys.argv[1]), *sys.argv[2:5]
    test = pd.read_csv(thu_muc / f"quy_dao_{ten}_{tk}_{tang}.csv", parse_dates=["t0"], dtype={"fold": str})
    trong = pd.read_csv(thu_muc / f"trong_{ten}_{tk}_{tang}.csv", parse_dates=["t0"], dtype={"fold": str})
    # chi_danh_gia chỉ chấm WP, kể cả mùa bên trong 2018-2020 của D2: lấy best track WP 2017-2025 từ all.csv
    wp = load_storms(ROOT / "du_lieu" / "ibtracs" / "all.csv", range(2017, 2026))
    et, ei = _r(test, wp), _r(trong, wp)
    rows = []
    for (fold, L), g in et.groupby(["fold", "lead_h"]):
        gi = ei[(ei.fold == fold) & (ei.lead_h == L)]
        rows.append(et.loc[g.index].assign(**_he_so(gi)))
    e = pd.concat(rows)
    out = []
    for L, g in e.groupby("lead_h"):
        d = {"lead_h": L, "n": len(g), "c_tb": g.c.mean(), "c_gfs_tb": g.c_gfs.mean(),
             "nll_goc": nll(g.r_km, g.sigma_km).mean(),
             "nll_hieu_chuan": nll(g.r_km, g.c * g.sigma_km).mean()}
        for p in P:
            for nhan, cc in (("goc", 1.0), ("hc", g.c.to_numpy()), ("hc_gfs", g.c_gfs.to_numpy())):
                m, lo, hi = do_phu_ci(g.assign(sigma_km=g.sigma_km * cc), p)
                d |= {f"phu_{nhan}_{p}": m, f"phu_{nhan}_{p}_lo": lo, f"phu_{nhan}_{p}_hi": hi}
            for nhan in ("khi_hau", "khi_hau_gfs"):
                kh = g[f"r_{nhan}_{p}"]
                d |= {f"phu_{nhan}_{p}": float((g.r_km <= kh).mean()), f"ban_kinh_{nhan}_{p}": kh.mean()}
            d |= {f"ban_kinh_hc_{p}": float(ban_kinh(g.c * g.sigma_km, p).mean()),
                  f"ban_kinh_hc_gfs_{p}": float(ban_kinh(g.c_gfs * g.sigma_km, p).mean())}
        out.append(d)
    t = pd.DataFrame(out)
    t.to_csv(thu_muc / f"hieu_chuan_{ten}_{tk}_{tang}.csv", index=False)
    cot = ["lead_h", "n", "c_tb", "c_gfs_tb", "nll_goc", "nll_hieu_chuan",
           *(f"phu_{n}_{p}" for p in P for n in ("goc", "hc", "hc_gfs", "khi_hau", "khi_hau_gfs")),
           *(f"ban_kinh_{n}_{p}" for p in P for n in ("hc", "hc_gfs", "khi_hau", "khi_hau_gfs"))]
    print(t[cot].round(3).T.to_string())


if __name__ == "__main__":
    main()
