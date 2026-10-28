"""Lệch có hệ thống theo hướng chuyển động của bão (RQ1): dọc quỹ đạo (+ nhanh hơn) và ngang (+ lệch phải)."""
from pathlib import Path

import pandas as pd

from stormtrack.errors import summary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua"
PERIODS = {"2021-2023": range(2021, 2024), "2024-2025": range(2024, 2026), "2026": range(2026, 2027)}


def main():
    errs = pd.read_csv(OUT / "sai_so_tho_chi_tiet.csv", parse_dates=["t0"])
    for period, years in PERIODS.items():
        e = errs[errs.t0.dt.year.isin(list(years))]
        for tap, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            parts = [summary(sub, value=v).rename(columns={"mean_km": f"{v[:-3]}_km", "ci_lo": f"{v[:-3]}_lo",
                                                           "ci_hi": f"{v[:-3]}_hi"}) for v in ("along_km", "cross_km")]
            t = parts[0].merge(parts[1].drop(columns="n"), on=["model", "lead_h"])
            t["n_bao"] = t.set_index(["model", "lead_h"]).index.map(
                sub.dropna(subset=["along_km"]).groupby(["model", "lead_h"]).sid.nunique())
            t.to_csv(OUT / f"lech_huong_{tap}_{period}.csv", index=False)
            print(f"\n== {tap} {period} ==")
            print(t[t.lead_h.isin([24, 48, 72, 120])].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
