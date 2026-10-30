"""Kiểm phân tích GFS 0,5 độ có khớp f000 của Pangu-GFS không (giả định của thiet_ke_paper.md mục 3, 5)."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.fetch import _open_remote, forecast_url
from stormtrack.flow import steering
from stormtrack.gfs import LEVELS, fetch_fields
from stormtrack.ibtracs import init_times, load_storms

ROOT = Path(__file__).resolve().parents[1]
THANG = ["2021-08", "2022-09", "2023-07", "2024-09-04 00", "2025-10", "2026-09"]


def pangu_f000(t0, like):
    """u, v của Pangu ở f000, lấy điểm trùng lưới 0,5 độ của ô GFS (không nội suy)."""
    with _open_remote(forecast_url("PANG_v100", t0)) as ds:
        a = ds[["u", "v"]].isel(time=0).sel(level=list(LEVELS)).load()
    a = a.sel(latitude=like.latitude.values, longitude=like.longitude.values % 360)
    return xr.Dataset({c: (("level", "latitude", "longitude"), a[c].values.astype("float32")) for c in ("u", "v")},
                      coords={"level": list(LEVELS), "latitude": like.latitude.values,
                              "longitude": like.longitude.values})


def main():
    inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2027)))
    for key in THANG:
        cand = inits[inits.t0.astype(str).str.startswith(key)]
        r = cand.iloc[len(cand) // 2]
        g = fetch_fields(r.t0, 0)
        p = pangu_f000(r.t0, g)
        box = dict(latitude=slice(50, 0), longitude=slice(95, 180))
        stats = []
        for c in ("u", "v"):
            for lev in (850, 500):
                d = (p[c].sel(level=lev, **box) - g[c].sel(level=lev, **box)).values
                stats.append(f"{c}{lev} rms {np.sqrt(np.mean(d ** 2)):.2f} bias {d.mean():+.2f}")
        # RH: Pangu không có, FourCastNet v2 có r ở f000 (cùng phân tích GFS)
        with _open_remote(forecast_url("FOUR_v200", r.t0)) as ds:
            rh = ds["r"].isel(time=0).sel(level=[700, 500]).load()
        rh = rh.sel(latitude=g.latitude.values, longitude=g.longitude.values % 360)
        rh = rh.assign_coords(longitude=g.longitude.values)
        for lev in (700, 500):
            d = (rh.sel(level=lev, **box) - g.r.sel(level_r=lev, **box)).values
            stats.append(f"RH{lev} rms {np.sqrt(np.mean(d ** 2)):.2f} bias {d.mean():+.2f} %")
        sg, sp = steering(g, r.lat0, r.lon0), steering(p, r.lat0, r.lon0)
        print(f"{r.t0} {r['name']}: " + "; ".join(stats)
              + f"; steer GFS ({sg[0]:.2f}, {sg[1]:.2f}) Pangu ({sp[0]:.2f}, {sp[1]:.2f}) lệch {np.hypot(*(sg - sp)):.2f} m/s")


if __name__ == "__main__":
    main()
