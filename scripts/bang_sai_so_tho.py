"""Bám tâm trên mọi dự báo nền đã tải và lập bảng sai số quỹ đạo thô (RQ1)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.errors import coverage, homogeneous, match_errors, summary
from stormtrack.fetch import MODELS
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.tracker import track

ROOT = Path(__file__).resolve().parents[1]
NEN = ROOT / "du_lieu" / "nen"
OUT = ROOT / "ket_qua"
PERIODS = {"2021-2023": range(2021, 2024), "2024-2025": range(2024, 2026), "2026": range(2026, 2027)}


def all_tracks(inits):
    rows = []
    for model in MODELS:
        for t0, g in inits.groupby("t0"):
            f = NEN / model / f"{t0:%Y%m%d%H}.nc"
            if not f.exists():
                continue
            with xr.open_dataset(f) as ds:
                msl = ds.msl.load()
            # tracker coi bước thứ k là hạn 6k giờ; file lệch mốc thì sai số sai toàn bộ
            assert pd.Timestamp(msl.time.values[0]) == t0, f"{f} không bắt đầu ở {t0}"
            assert (pd.Series(msl.time.values).diff().dropna() == pd.Timedelta(hours=6)).all(), f
            assert np.isfinite(msl.values).all(), f"{f} có NaN"
            for r in g.itertuples():
                tr = track(msl, r.lat0, r.lon0)
                rows.append(tr.assign(model=model, sid=r.sid, t0=t0))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi-bang", action="store_true",
                    help="không bám tâm lại, lập bảng từ ket_qua/quy_dao_nen.csv đã có (khi dữ liệu nền không ở máy)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2027))
    if args.chi_bang:
        tracks = pd.read_csv(OUT / "quy_dao_nen.csv", parse_dates=["t0"])
    else:
        tracks = all_tracks(init_times(storms))
        tracks.to_csv(OUT / "quy_dao_nen.csv", index=False)
    # mẫu đồng nhất bỏ các ca có mô hình mất dấu bão, nên báo kèm tỉ lệ còn bám theo hạn
    cov = coverage(tracks, storms)
    cov.assign(ty_le=np.round(cov.n_bam / cov.n_co_obs, 3)).to_csv(OUT / "ty_le_bam.csv", index=False)
    errs = homogeneous(match_errors(tracks, storms), MODELS)
    errs.to_csv(OUT / "sai_so_tho_chi_tiet.csv", index=False)
    for period, years in PERIODS.items():
        e = errs[errs.t0.dt.year.isin(list(years))]
        for tap, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            s = summary(sub)
            s.to_csv(OUT / f"sai_so_tho_{tap}_{period}.csv", index=False)
            print(f"\n== {tap} {period} ==")
            print(s.pivot(index="lead_h", columns="model", values="mean_km").round(1).to_string())


if __name__ == "__main__":
    main()
