"""H3 (phụ, đã chốt 03/11/2026, chỉ mô tả kèm CI theo bão): điều kiện đầu ERA5 so với GFS làm sai số Pangu đổi bao nhiêu.
Cùng bão, cùng lần khởi tạo WP 2021-2022 (năm cuối WeatherBench2 có Pangu khởi tạo ERA5), cùng lưới 0,25 độ, cùng bộ
bám tâm và đoán đầu best track như bước 2. Bản ERA5 tải bằng fetch_crop_wb2 (như tầng D2), bám xong xoá file.
Ghi ket_qua/h3/quy_dao_era5.csv (chạy lại được, bỏ t0 đã có) và bảng h3_<vùng>.csv; in tóm tắt.

Dùng: h3_khoi_tao.py [--workers 4]."""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import xarray as xr

from stormtrack.cv import SEASONS
from stormtrack.errors import chon_mau, homogeneous, match_errors, paired_diff, summary
from stormtrack.fetch import fetch_crop_wb2
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import append_csv
from stormtrack.tracker import track

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua" / "h3"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
NAM = (2021, 2022)


def viec(t0, g, tam):
    """Tải Pangu ERA5 tại t0, bám từng bão trong g, xoá file. Trả DataFrame quỹ đạo hoặc None khi lỗi."""
    try:
        f = fetch_crop_wb2(t0, tam, "WP")
        with xr.open_dataset(f) as ds:
            msl = ds.msl.load()
        f.unlink()
    except Exception as e:   # mạng: ghi lại để chạy lại, không dừng cả lượt
        print(f"{t0}: {type(e).__name__}: {e}", flush=True)
        return None
    assert pd.Timestamp(msl.time.values[0]) == t0
    return pd.concat([track(msl, r.lat0, r.lon0).assign(model="PANG_ERA5", sid=r.sid, t0=t0) for r in g.itertuples()],
                     ignore_index=True)


def bang(storms, era5):
    gfs = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    gfs = gfs[(gfs.model == "PANG_v100") & gfs.t0.dt.year.isin(NAM)]
    tr = pd.concat([gfs[COLS], era5[COLS]], ignore_index=True)
    e = homogeneous(chon_mau(match_errors(tr, storms), "tc"), ["PANG_v100", "PANG_ERA5"])
    for vung, sub in {"wnp": e, "scs": e[e.in_scs]}.items():
        s = summary(sub)
        lech = [summary(sub, value=v)[["model", "lead_h", "mean_km"]].rename(columns={"mean_km": v})
                for v in ("along_km", "cross_km")]
        s = s.merge(lech[0], on=["model", "lead_h"]).merge(lech[1], on=["model", "lead_h"])
        d = paired_diff(sub, "PANG_ERA5", "PANG_v100")
        s.to_csv(OUT / f"h3_{vung}.csv", index=False)
        d.to_csv(OUT / f"h3_hieu_{vung}.csv", index=False)
        print(f"\n== H3 {vung}: Pangu khởi tạo ERA5 so với GFS, mẫu đồng nhất 'tc' ==")
        print(s.pivot(index="lead_h", columns="model", values=["n", "mean_km", "along_km", "cross_km"]).round(1)
              .to_string())
        print("ERA5 trừ GFS (km, CI 95 % theo bão, p đổi dấu):")
        print(d.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    it = init_times(storms)
    it = it[it.t0.dt.year.isin(NAM)]
    p = OUT / "quy_dao_era5.csv"
    xong = set(pd.read_csv(p, parse_dates=["t0"]).t0) if p.exists() else set()
    todo = [(t0, g) for t0, g in it.groupby("t0") if t0 not in xong]
    print(f"{it.t0.nunique()} t0 ({len(it)} lần khởi tạo), còn {len(todo)} t0", flush=True)
    tam = OUT / "tam"
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(viec, t0, g, tam) for t0, g in todo]
        for k, f in enumerate(as_completed(futs), 1):
            df = f.result()
            if df is not None:
                append_csv(p, df)
            if k % 25 == 0:
                print(f"{k}/{len(todo)} t0", flush=True)
    shutil.rmtree(tam, ignore_errors=True)
    era5 = pd.read_csv(p, parse_dates=["t0"])
    assert not era5.duplicated(["sid", "t0", "lead_h"]).any()
    bang(storms, era5)


if __name__ == "__main__":
    main()
