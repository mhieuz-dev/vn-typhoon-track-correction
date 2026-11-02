"""Bảng bước 5b (plans/2026-11-03-gd2-chot-quy-trinh.md mục 6): mạng và đối chứng train trên tầng D0, D1, D2, test WP
2021-2025. Mẫu chấm "tc", đồng nhất trên mọi phương pháp đã chạy cộng BIAS, CLIP như bước 5.

Họ Holm chốt trước: "chinh" = NET-D2 trừ {Pangu, CONS, XGB-D2, TXTCr-D2} x 5 hạn = 20; "duong_cong" = NET-D1 trừ
NET-D0, NET-D2 trừ NET-D1, TXTCr-D2 trừ TXTCr-D0 x 5 = 15; "ablation" = {NET-anh, NET-mt, NET-qk}-D2 trừ NET-D2 x 5 = 15.
NET-s2-D2 (sàn nhiễu seed) và BIAS, CLIP chỉ vào bảng km."""
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import SEASONS
from stormtrack.errors import add_storm_groups, chon_mau, holm, homogeneous, match_errors, paired_diff, summary
from stormtrack.ibtracs import load_storms

ROOT = Path(__file__).resolve().parents[1]
MR = ROOT / "ket_qua" / "mo_rong"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
HO = {
    "chinh": [("NET-D2", b) for b in ("PANG_v100", "CONS", "XGB-D2", "TXTCr-D2")],
    "duong_cong": [("NET-D1", "NET-D0"), ("NET-D2", "NET-D1"), ("TXTCr-D2", "TXTCr-D0")],
    "ablation": [(f"{v}-D2", "NET-D2") for v in ("NET-anh", "NET-mt", "NET-qk")],
}
PHU = ("BIAS", "CLIP")


def cap_ho(models):
    """[(a, b, họ)] của các cặp có đủ hai phương pháp."""
    return [(a, b, h) for h, caps in HO.items() for a, b in caps if a in models and b in models]


def them_holm(t):
    t = t.copy()
    t["p_holm"] = np.nan
    for _, g in t.groupby("ho"):
        t.loc[g.index, "p_holm"] = holm(g.p).to_numpy()
    return t


def _doc(tk):
    """Quỹ đạo các phương pháp; model của file tầng đặt tên <biến thể>-<tầng>."""
    dc = pd.read_csv(ROOT / "ket_qua" / "doi_chung" / "quy_dao_doi_chung.csv", parse_dates=["t0"])
    parts = [dc[(dc.thiet_ke == tk) & dc.model.isin(("PANG_v100", "CONS", *PHU))][COLS]]
    for p in sorted(MR.glob(f"quy_dao_*_{tk}_D?.csv")):
        v, tang = p.stem.removeprefix("quy_dao_").removesuffix(f"_{tk}_{p.stem[-2:]}"), p.stem[-2:]
        d = pd.read_csv(p, parse_dates=["t0"])
        parts.append(d.assign(model=f"{v}-{tang}")[COLS])
    return pd.concat(parts, ignore_index=True)


def main():
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    for tk in ("loso", "thoi_gian"):
        tr = _doc(tk)
        models = sorted(set(tr.model))
        if not any(m.startswith("NET-") for m in models):
            continue
        e = add_storm_groups(chon_mau(match_errors(tr, storms), "tc"))
        for vung, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            sub = homogeneous(sub, models)
            s = summary(sub)
            s.to_csv(MR / f"sai_so_{tk}_{vung}.csv", index=False)
            print(f"\n== {tk} {vung}: km ==\n" + s.pivot(index="lead_h", columns="model", values="mean_km").round(1).to_string())
            if tk == "loso" and vung == "wnp":
                p72 = s[(s.model == "PANG_v100") & (s.lead_h == 72)].iloc[0]
                print(f"kiểm khớp bước 5: Pangu 72 h {p72.mean_km:.2f} km n {p72.n} (bước 5: 181,96 n 607)")
            if not cap_ho(models):
                continue
            for unit, suf in (("sid", ""), ("nhom", "_nhom")):
                t = pd.concat([paired_diff(sub, a, b, unit=unit).assign(a=a, b=b, ho=h) for a, b, h in cap_ho(models)],
                              ignore_index=True)
                t = them_holm(t)
                t.to_csv(MR / f"so_sanh_{tk}_{vung}{suf}.csv", index=False)
                print(f"theo {unit}:\n" + t.assign(cap=t.a + " - " + t.b).pivot(index="cap", columns="lead_h", values="diff_km")
                      .round(1).to_string() + "\n" + t.assign(cap=t.a + " - " + t.b).pivot(
                      index="cap", columns="lead_h", values="p_holm").round(3).to_string())


if __name__ == "__main__":
    main()
