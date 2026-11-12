"""Bước 5c, phân tích KHÁM PHÁ (không vào họ Holm): Pangu sai ở đâu và NET sửa ở đâu. Sai số tách dọc quỹ đạo (along > 0:
dự báo đi nhanh hơn thật) và ngang quỹ đạo (cross > 0: lệch phải), theo chế độ:
  doi_huong   bão đổi hướng: chuyển động đông-tây 12 h của best track đổi từ đi tây (u < 0) tại t0 sang đi đông (u > 0)
              tại t0 + hạn. Dựa vào quỹ đạo thật nên chỉ để mô tả, không dùng để chọn mô hình.
  cham        tốc độ 12 h trước t0 dưới 3 m/s (biết được tại t0).
  vi_do       dải vĩ độ tại t0: dưới 15, 15 đến 25, từ 25 độ.
  scs         điểm kiểm tra nằm trong Biển Đông.
Mô hình: Pangu, NET-D2 và (nếu có) NET-anh-op-D2. Mẫu chấm "tc", đồng nhất. Ghi ket_qua/van_hanh/co_che_<thiết kế>.csv.
Dùng: bang_co_che.py [loso|thoi_gian]."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import SEASONS
from stormtrack.errors import chon_mau, homogeneous, match_errors, paired_diff
from stormtrack.geo import _east_north_km
from stormtrack.ibtracs import load_storms

ROOT = Path(__file__).resolve().parents[1]
MR, VH = ROOT / "ket_qua" / "mo_rong", ROOT / "ket_qua" / "van_hanh"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
MS = 1000 / (12 * 3600)


def chuyen_dong(storms):
    """u, v (m/s) của best track trong 12 h kết thúc tại mỗi mốc."""
    s = storms[["sid", "time", "lat", "lon"]]
    p = s.assign(time=s.time + pd.Timedelta(hours=12))
    m = s.merge(p, on=["sid", "time"], suffixes=("", "_p"))
    x, y = _east_north_km(m.lat_p, m.lon_p, m.lat, m.lon)
    return m.assign(u=np.asarray(x) * MS, v=np.asarray(y) * MS)[["sid", "time", "lat", "u", "v"]]


def che_do(e, storms):
    cd = chuyen_dong(storms)
    t0 = cd.rename(columns={"time": "t0", "lat": "lat_t0", "u": "u_t0", "v": "v_t0"})
    e = e.merge(t0, on=["sid", "t0"], how="left")
    e["time"] = e.t0 + pd.to_timedelta(e.lead_h, unit="h")
    e = e.merge(cd[["sid", "time", "u"]].rename(columns={"u": "u_L"}), on=["sid", "time"], how="left")
    e["doi_huong"] = (e.u_t0 < 0) & (e.u_L > 0)
    e["cham"] = np.hypot(e.u_t0, e.v_t0) < 3
    e["vi_do"] = pd.cut(e.lat_t0, [-90, 15, 25, 90], right=False, labels=["<15", "15-25", ">=25"]).astype(str)
    return e


def main():
    tk = sys.argv[1] if len(sys.argv) > 1 else "loso"
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    dc = pd.read_csv(ROOT / "ket_qua" / "doi_chung" / "quy_dao_doi_chung.csv", parse_dates=["t0"])
    parts = [dc[(dc.thiet_ke == tk) & (dc.model == "PANG_v100")][COLS]]
    for thu_muc, v in ((MR, "NET"), (VH, "NET-anh-op")):
        p = thu_muc / f"quy_dao_{v}_{tk}_D2.csv"
        if p.exists():
            parts.append(pd.read_csv(p, parse_dates=["t0"]).assign(model=f"{v}-D2")[COLS])
    tr = pd.concat(parts, ignore_index=True)
    models = sorted(set(tr.model))
    e = che_do(homogeneous(chon_mau(match_errors(tr, storms), "tc"), models), storms)
    e = e.assign(abs_along=e.along_km.abs(), abs_cross=e.cross_km.abs())
    nhom = {"tat_ca": np.ones(len(e), bool), "doi_huong": e.doi_huong.to_numpy(), "cham": e.cham.to_numpy(),
            "scs": e.in_scs.to_numpy(), **{f"vi_do{b}": (e.vi_do == b).to_numpy() for b in ("<15", "15-25", ">=25")}}
    rows, diffs = [], []
    for ten, mask in nhom.items():
        g = e[mask]
        if g.empty:
            continue
        s = g.groupby(["model", "lead_h"]).agg(n=("err_km", "size"), n_bao=("sid", "nunique"), err=("err_km", "mean"),
                                               along=("along_km", "mean"), abs_along=("abs_along", "mean"),
                                               cross=("cross_km", "mean"), abs_cross=("abs_cross", "mean"))
        rows.append(s.reset_index().assign(che_do=ten))
        for m in models:
            if m != "PANG_v100":
                for val in ("err_km", "along_km", "cross_km"):
                    d = paired_diff(g.assign(err_km=g[val]), m, "PANG_v100", n_boot=2000)
                    diffs.append(d.assign(che_do=ten, a=m, gia_tri=val))
    t = pd.concat(rows, ignore_index=True)
    VH.mkdir(parents=True, exist_ok=True)
    t.to_csv(VH / f"co_che_{tk}.csv", index=False)
    d = pd.concat(diffs, ignore_index=True)
    d.to_csv(VH / f"co_che_hieu_{tk}.csv", index=False)
    pd.set_option("display.width", 200)
    for ten in nhom:
        x = t[t.che_do == ten]
        if x.empty:
            continue
        print(f"\n== {tk} {ten} (km; along > 0 nhanh hơn thật, cross > 0 lệch phải) ==")
        print(x.pivot(index="lead_h", columns="model", values=["n", "err", "along", "cross"]).round(1).to_string())
        y = d[(d.che_do == ten)]
        print(y.assign(k=y.a + " " + y.gia_tri).pivot(index="k", columns="lead_h", values="diff_km").round(1)
              .to_string())


if __name__ == "__main__":
    main()
