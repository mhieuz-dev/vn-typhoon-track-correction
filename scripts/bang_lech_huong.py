"""Lệch có hệ thống theo hướng chuyển động của bão (RQ1): dọc quỹ đạo (+ nhanh hơn) và ngang (+ lệch phải)."""
import argparse
from pathlib import Path

import pandas as pd

from stormtrack.errors import summary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua"
PERIODS = {"2021-2023": range(2021, 2024), "2024-2025": range(2024, 2026), "2026": range(2026, 2027)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT, help="thư mục có sai_so_tho_chi_tiet.csv (mặc định ket_qua)")
    out = ap.parse_args().out
    errs = pd.read_csv(out / "sai_so_tho_chi_tiet.csv", parse_dates=["t0"])
    for period, years in PERIODS.items():
        e = errs[errs.t0.dt.year.isin(list(years))]
        for tap, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            parts = [summary(sub, value=v).rename(columns={"mean_km": f"{v[:-3]}_km", "ci_lo": f"{v[:-3]}_lo",
                                                           "ci_hi": f"{v[:-3]}_hi"}) for v in ("along_km", "cross_km")]
            t = parts[0].merge(parts[1].drop(columns=["n", "n_bao"]), on=["model", "lead_h"])
            t.to_csv(out / f"lech_huong_{tap}_{period}.csv", index=False)
            print(f"\n== {tap} {period} ==")
            print(t[t.lead_h.isin([24, 48, 72, 120])].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
