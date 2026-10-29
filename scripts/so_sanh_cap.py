"""So sánh ghép cặp sai số quỹ đạo giữa các mô hình nền, bootstrap theo cơn bão (RQ1)."""
from pathlib import Path

import pandas as pd

from stormtrack.errors import holm, paired_diff

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua"
PERIODS = {"2021-2023": range(2021, 2024), "2024-2025": range(2024, 2026), "2026": range(2026, 2027)}
# Họ kiểm định chốt trước: 3 cặp x 5 hạn chính trong mỗi bảng vùng-giai đoạn, hiệu chỉnh Holm.
# Các vùng lồng nhau (VN phần lớn nằm trong Biển Đông, cả hai nằm trong WNP) nên các bảng không độc lập.
KEY_LEADS = (24, 48, 72, 96, 120)
PAIRS = [("GRAP_v100", "PANG_v100"), ("PANG_v100", "FOUR_v200"), ("GRAP_v100", "FOUR_v200")]


def main():
    errs = pd.read_csv(OUT / "sai_so_tho_chi_tiet.csv", parse_dates=["t0"])
    for period, years in PERIODS.items():
        e = errs[errs.t0.dt.year.isin(list(years))]
        for tap, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            t = pd.concat([paired_diff(sub, a, b).assign(a=a, b=b) for a, b in PAIRS], ignore_index=True)
            key = t.lead_h.isin(KEY_LEADS)
            t["p_holm"] = holm(t.p.where(key))
            t.to_csv(OUT / f"so_sanh_cap_{tap}_{period}.csv", index=False)
            k = t[t.lead_h.isin([24, 48, 72, 96, 120])]
            print(f"\n== {tap} {period} ==")
            print(k[["a", "b", "lead_h", "n", "n_bao", "diff_km", "ci_lo", "ci_hi", "p", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
