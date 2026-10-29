"""So sánh ghép cặp sai số quỹ đạo giữa các mô hình nền, bootstrap theo cơn bão (RQ1)."""
import argparse
from pathlib import Path

import pandas as pd

from stormtrack.errors import add_storm_groups, holm, paired_diff

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua"
PERIODS = {"2021-2023": range(2021, 2024), "2024-2025": range(2024, 2026), "2026": range(2026, 2027)}
# Họ kiểm định chốt trước: 3 cặp x 5 hạn chính trong mỗi bảng vùng-giai đoạn, hiệu chỉnh Holm.
# Các vùng lồng nhau (VN phần lớn nằm trong Biển Đông, cả hai nằm trong WNP) nên các bảng không độc lập.
KEY_LEADS = (24, 48, 72, 96, 120)
PAIRS = [("GRAP_v100", "PANG_v100"), ("PANG_v100", "FOUR_v200"), ("GRAP_v100", "FOUR_v200")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT, help="thư mục có sai_so_tho_chi_tiet.csv (mặc định ket_qua)")
    out = ap.parse_args().out
    # nhóm tính trên toàn bộ tập để hai cơn bão đồng thời luôn cùng nhóm dù chỉ một cơn vào Biển Đông
    errs = add_storm_groups(pd.read_csv(out / "sai_so_tho_chi_tiet.csv", parse_dates=["t0"]))
    for period, years in PERIODS.items():
        e = errs[errs.t0.dt.year.isin(list(years))]
        for tap, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            # độ nhạy: đơn vị lấy mẫu lại là nhóm bão đồng thời (chung lần chạy mô hình) thay vì từng cơn bão
            for unit, suffix in (("sid", ""), ("nhom", "_nhom")):
                t = pd.concat([paired_diff(sub, a, b, unit=unit).assign(a=a, b=b) for a, b in PAIRS],
                              ignore_index=True)
                t["p_holm"] = holm(t.p.where(t.lead_h.isin(KEY_LEADS)))
                t.to_csv(out / f"so_sanh_cap{suffix}_{tap}_{period}.csv", index=False)
            k = t[t.lead_h.isin([24, 48, 72, 96, 120])]
            print(f"\n== {tap} {period} ==")
            print(k[["a", "b", "lead_h", "n", "n_bao", "diff_km", "ci_lo", "ci_hi", "p", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
