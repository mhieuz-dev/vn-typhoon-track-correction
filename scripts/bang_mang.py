"""Bảng bước 5: mạng đề xuất (NET) so với Pangu thô, B2 (CONS), B5 (XGB), B6 (TXTC, code công bố) và B6r (TXTCr, thêm đầu ra dư); ablation RQ3 (mỗi biến thể
NET-* trừ NET); hiệu chuẩn độ lệch chuẩn dự báo của NET. Mẫu chấm "tc", đồng nhất trên mọi phương pháp đã chạy.

Họ Holm: "mang" = NET trừ 5 mốc x 5 hạn = 25 kiểm định; "ablation" = 7 biến thể trừ NET x 5 hạn = 35 (NET-mt, tắt
cùng lúc ô gió và dẫn đường, thêm sau rà soát vì hai nhóm thay thế nhau). Mẫu đồng nhất lọc cả BIAS, CLIP như bước 4;
BIAS, CLIP và NET-s2 (sàn nhiễu seed) chỉ vào bảng km."""
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import SEASONS
from stormtrack.errors import add_storm_groups, chon_mau, holm, homogeneous, match_errors, paired_diff, summary
from stormtrack.ibtracs import load_storms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua" / "mang"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
MOC = ("PANG_v100", "CONS", "XGB", "TXTC", "TXTCr")
ABLATION = ("NET-anh", "NET-o", "NET-dan", "NET-tan", "NET-sst", "NET-mt", "NET-qk")
PHU = ("BIAS", "CLIP", "NET-s2")
CAP_MANG = tuple(("NET", b) for b in MOC)


def mo_hinh(co):
    """Thứ tự các phương pháp có mặt trong co dùng cho mẫu đồng nhất và bảng km."""
    return [m for m in (*MOC, *PHU[:2], "NET", PHU[2], *ABLATION) if m in co]


def cap_so_sanh(models):
    """Các cặp (a, b) có đủ cả hai phương pháp trong models."""
    caps = [c for c in CAP_MANG] + [(v, "NET") for v in ABLATION]
    return [(a, b) for a, b in caps if a in models and b in models]


def them_ho(t):
    t = t.assign(ho=np.where(t.b == "NET", "ablation", "mang"))
    t["p_holm"] = np.nan
    for _, g in t.groupby("ho"):
        t.loc[g.index, "p_holm"] = holm(g.p).to_numpy()
    return t


def hieu_chuan(e):
    """Theo hạn: tỉ lệ ca rơi trong vòng 1 sigma, 2 sigma (Gauss 2 chiều đẳng hướng: 39,3% và 86,5%) và
    spread/skill = sqrt(mean 2 sigma^2) / sqrt(mean err^2)."""
    g = e.assign(r=e.err_km / e.sigma_km).groupby("lead_h")
    return pd.DataFrame({"n": g.size(), "trong_1s": g.r.apply(lambda r: (r <= 1).mean()),
                         "trong_2s": g.r.apply(lambda r: (r <= 2).mean()),
                         "spread_skill": g.apply(lambda d: np.sqrt((2 * d.sigma_km ** 2).mean() / (d.err_km ** 2).mean()),
                                                 include_groups=False)}).reset_index()


def _doc(tk):
    dc = pd.read_csv(ROOT / "ket_qua" / "doi_chung" / "quy_dao_doi_chung.csv", parse_dates=["t0"])
    parts = [dc[(dc.thiet_ke == tk) & dc.model.isin((*MOC, *PHU[:2]))][COLS]]
    sigma = None
    for p in sorted(OUT.glob(f"quy_dao_*_{tk}.csv")):
        d = pd.read_csv(p, parse_dates=["t0"])
        parts.append(d[COLS])
        if d.model.iloc[0] == "NET":
            sigma = d[["sid", "t0", "lead_h", "sigma_km"]]
    return pd.concat(parts, ignore_index=True), sigma


def main():
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    for tk in ("loso", "thoi_gian"):
        tr, sigma = _doc(tk)
        if "NET" not in set(tr.model):
            continue
        models = mo_hinh(set(tr.model))
        e = add_storm_groups(chon_mau(match_errors(tr, storms), "tc"))
        for vung, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            sub = homogeneous(sub, models)
            s = summary(sub)
            s.to_csv(OUT / f"sai_so_{tk}_{vung}.csv", index=False)
            print(f"\n== {tk} {vung}: km ==\n" + s.pivot(index="lead_h", columns="model", values="mean_km")
                  .round(1)[models].to_string())
            print(s[s.model == "NET"].set_index("lead_h")[["n", "n_bao"]].to_string())
            for unit, suf in (("sid", ""), ("nhom", "_nhom")):
                t = them_ho(pd.concat([paired_diff(sub, a, b, unit=unit).assign(a=a, b=b)
                                       for a, b in cap_so_sanh(models)], ignore_index=True))
                t.to_csv(OUT / f"so_sanh_{tk}_{vung}{suf}.csv", index=False)
                for ho, g in t.groupby("ho"):
                    print(f"{ho} theo {unit}: hiệu km / p_holm\n" + g.pivot(index="lead_h", columns="b" if ho == "mang"
                          else "a", values="diff_km").round(1).to_string() + "\n" + g.pivot(
                          index="lead_h", columns="b" if ho == "mang" else "a", values="p_holm").round(3).to_string())
            if sigma is not None:
                h = hieu_chuan(sub[sub.model == "NET"].merge(sigma, on=["sid", "t0", "lead_h"]))
                h.to_csv(OUT / f"hieu_chuan_{tk}_{vung}.csv", index=False)
                print("hiệu chuẩn NET:\n" + h.round(3).to_string())


if __name__ == "__main__":
    main()
