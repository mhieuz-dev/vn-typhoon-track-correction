"""Họ độ nhạy sst_van_hanh (đăng ký trước 20/11/2026, commit defbf13): SST của ca test WP 2021-2025 lấy từ nhiệt độ
bề mặt TMP:surface trong phân tích GFS 0,5° f000 tại t0 (có ở lúc phát tin như chính điều kiện đầu của Pangu-GFS),
chỉ ô biển (LAND:surface < 0,5), đổi sang độ C, trung bình 200 và 500 km quanh CARQ bằng đúng sst.sst_quanh như OISST.
Ghi du_lieu/van_hanh/sst_D0_gfs.csv (sid, t0, sst_r2, sst_r5); chạy lại được (bỏ t0 đã có)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import requests
import xarray as xr

from stormtrack.gfs import gfs_urls, parse_idx
from stormtrack.sst import sst_quanh

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"
OUT = VH / "sst_D0_gfs.csv"
KHOA = ("TMP:surface", "LAND:surface")


def truong_sst(tmp, land):
    """DataArray SST độ C (lat tăng dần -90..90, lon 0..359,5), NaN trên đất, từ hai lưới GFS 0,5° (hàng 0 là 90N)."""
    v = np.where(land < 0.5, tmp - 273.15, np.nan)[::-1]
    return xr.DataArray(v, dims=("lat", "lon"),
                        coords={"lat": np.arange(-90, 90.25, 0.5), "lon": np.arange(0, 360, 0.5)})


def _lay(t0, s):
    for url in gfs_urls(t0, 0):
        r = s.get(url + ".idx", timeout=60)
        if r.status_code == 200:
            break
    else:
        raise FileNotFoundError(f"không có GFS f000 {t0}")
    recs = {name: (a, b) for name, a, b in parse_idx(r.text) if name in KHOA}
    assert set(recs) == set(KHOA), (t0, recs)
    out = {}
    for k, (a, b) in recs.items():
        resp = s.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
        assert resp.status_code == 206, (url, resp.status_code)
        h = eccodes.codes_new_from_message(resp.content)
        try:
            g = [eccodes.codes_get(h, x) for x in ("Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                    "longitudeOfFirstGridPointInDegrees")]
            assert g == [720, 361, 90.0, 0.0], (url, k, g)
            out[k] = eccodes.codes_get_values(h).reshape(361, 720)
        finally:
            eccodes.codes_release(h)
    return truong_sst(out["TMP:surface"], out["LAND:surface"])


def viec(t0, ca):
    da = _lay(t0, requests.Session())
    return [{"sid": r.sid, "t0": t0, "sst_r2": sst_quanh(da, r.lat0_op, r.lon0_op, 200),
             "sst_r5": sst_quanh(da, r.lat0_op, r.lon0_op, 500)} for r in ca.itertuples()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    op = pd.read_csv(VH / "op_t0.csv", parse_dates=["t0"])
    op = op[(op.tang == "D0") & (op.ly_do == "ok")]
    cu = pd.read_csv(OUT, parse_dates=["t0"]) if OUT.exists() else pd.DataFrame(columns=["sid", "t0", "sst_r2", "sst_r5"])
    con = op[~op.set_index(["sid", "t0"]).index.isin(cu.set_index(["sid", "t0"]).index)]
    print(f"{len(op)} ca, còn {len(con)} ca, {con.t0.nunique()} lần khởi tạo", flush=True)
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        fut = [ex.submit(viec, t0, ca) for t0, ca in con.groupby("t0")]
        for i, f in enumerate(as_completed(fut), 1):
            rows += f.result()
            if i % 100 == 0:
                print(f"{i}/{len(fut)}", flush=True)
    kq = pd.concat([cu, pd.DataFrame(rows)], ignore_index=True).sort_values(["t0", "sid"])
    kq.to_csv(OUT, index=False)
    print(f"ghi {len(kq)} ca, NaN sst_r2 {kq.sst_r2.isna().sum()}, sst_r5 {kq.sst_r5.isna().sum()}")


if __name__ == "__main__":
    main()
