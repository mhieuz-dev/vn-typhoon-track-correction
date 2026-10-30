"""Bảng sai số các đối chứng B2-B5 so với Pangu thô (B0) trên mẫu đồng nhất, mẫu chấm điểm "tc".

Họ kiểm định chốt trước: mỗi bảng vùng-thiết kế gồm 4 phương pháp trừ B0 x 5 hạn = 20 kiểm định, Holm; độ nhạy lấy
mẫu lại theo nhóm bão đồng thời. Bảng 2022-2025 thêm GraphCast, FourCastNet thô và XGB_G (XGBoost có đặc trưng
GraphCast); các so sánh thêm này là một họ Holm riêng ("phu") để họ chính vẫn đúng 20 kiểm định."""
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import SEASONS, them_mua
from stormtrack.errors import add_storm_groups, chon_mau, holm, homogeneous, match_errors, paired_diff, summary
from stormtrack.ibtracs import load_storms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua" / "doi_chung"
B0 = "PANG_v100"
METHODS = [B0, "CONS", "BIAS", "CLIP", "XGB"]
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
DOI_CHUNG = ("CONS", "BIAS", "CLIP", "XGB")


def them_holm(t):
    """p_holm trong từng họ: "doi_chung" (B2-B5 trừ B0) và "phu" (mọi so sánh thêm ở bảng độ nhạy)."""
    t = t.assign(ho=np.where(t.a.isin(DOI_CHUNG), "doi_chung", "phu"))
    t["p_holm"] = np.nan
    for _, g in t.groupby("ho"):
        t.loc[g.index, "p_holm"] = holm(g.p).to_numpy()
    return t


def bang(e, methods, name):
    """Ghi sai_so_<name>.csv (km, CI, lệch dọc/ngang) và so_sanh_<name>[_nhom].csv (mỗi phương pháp trừ B0)."""
    e = homogeneous(e, methods)
    s = summary(e)
    lech = e.groupby(["model", "lead_h"])[["along_km", "cross_km"]].mean().reset_index()
    s = s.merge(lech, on=["model", "lead_h"])
    s.to_csv(OUT / f"sai_so_{name}.csv", index=False)
    res = {}
    for unit, suffix in (("sid", ""), ("nhom", "_nhom")):
        t = pd.concat([paired_diff(e, m, B0, unit=unit).assign(a=m, b=B0) for m in methods if m != B0],
                      ignore_index=True)
        t = them_holm(t)
        t.to_csv(OUT / f"so_sanh_{name}{suffix}.csv", index=False)
        res[unit] = t
    return s, res


def main():
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    out = pd.read_csv(OUT / "quy_dao_doi_chung.csv", parse_dates=["t0"])
    pct = []
    for tk in ("loso", "thoi_gian"):
        # nhóm bão đồng thời tính trên toàn tập trước khi cắt vùng, như so_sanh_cap.py
        e = add_storm_groups(chon_mau(match_errors(out[out.thiet_ke == tk][COLS], storms), "tc"))
        for vung, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            s, res = bang(sub, METHODS, f"{tk}_{vung}")
            w = s.pivot(index="lead_h", columns="model", values="mean_km")
            pct.append((100 * (w.div(w[B0], axis=0) - 1)).round(1).reset_index().assign(thiet_ke=tk, vung=vung))
            if vung in ("wnp", "scs"):
                print(f"\n== {tk} {vung}: km (số ca, số bão) ==")
                print(s.pivot(index="lead_h", columns="model", values="mean_km").round(1)[METHODS].to_string())
                print(s[s.model == B0].set_index("lead_h")[["n", "n_bao"]].to_string())
                r = res["sid"]
                print(r.pivot(index="lead_h", columns="a", values="diff_km").round(1).to_string())
                print("p_holm theo bão:\n" + r.pivot(index="lead_h", columns="a", values="p_holm").round(3).to_string())
                print("p_holm theo nhóm:\n" + res["nhom"].pivot(index="lead_h", columns="a", values="p_holm")
                      .round(3).to_string())
    pd.concat(pct).to_csv(OUT / "phan_tram.csv", index=False)
    # độ nhạy: chỉ mùa 2022-2025, thêm GraphCast và FourCastNet thô
    e = them_mua(match_errors(out[out.thiet_ke == "loso"][COLS], storms), storms)
    e = add_storm_groups(chon_mau(e[e.season.isin(range(2022, 2026))], "tc"))
    for vung, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
        bang(sub, METHODS + ["GRAP_v100", "FOUR_v200", "XGB_G"], f"do_nhay_2022-2025_{vung}")


if __name__ == "__main__":
    main()
