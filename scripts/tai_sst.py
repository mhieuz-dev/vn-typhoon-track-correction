"""SST OISST v2.1 quanh best track tại mọi t0 2021-2026 (ngày trước t0), bán kính 200 và 500 km. Xoá file gốc ngay."""
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import xarray as xr

from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import append_csv
from stormtrack.sst import sst_quanh, url_sst

ROOT = Path(__file__).resolve().parents[1]
WP = ROOT / "du_lieu" / "ibtracs" / "wp.csv"
OUT = ROOT / "du_lieu" / "sst" / "sst_t0.csv"
NAM = tuple(range(2021, 2027))


def _tai(url, tmp):
    r = requests.get(url, timeout=180)
    if r.status_code == 404:   # vài tuần gần nhất chỉ có bản sơ bộ
        url = url.removesuffix(".nc") + "_preliminary.nc"
        r = requests.get(url, timeout=180)
    r.raise_for_status()
    p = Path(tmp) / Path(url).name
    p.write_bytes(r.content)
    return p


def _ngay(p, rows):
    """Đọc ở luồng chính: thư viện HDF5/netCDF không an toàn khi nhiều luồng cùng mở file."""
    with xr.open_dataset(p) as ds:
        da = ds.sst.isel(time=0, zlev=0).load()
    p.unlink()
    return pd.DataFrame([{"sid": s, "t0": t, "sst_r2": sst_quanh(da, la, lo, 200),
                          "sst_r5": sst_quanh(da, la, lo, 500)} for s, t, la, lo in rows])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", choices=["D0", "D1", "D2"], help="tầng mở rộng bước 5b (D0 chỉ dùng với --van-hanh)")
    ap.add_argument("--van-hanh", action="store_true", help="bước 5c: SST quanh vị trí CARQ thay cho best track")
    a = ap.parse_args()
    global OUT
    assert a.tang or not a.van_hanh, "--van-hanh cần --tang"
    if a.van_hanh:
        import importlib.util
        spec = importlib.util.spec_from_file_location("tai_moi_truong_op", Path(__file__).parent / "tai_moi_truong_op.py")
        tmo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tmo)
        from stormtrack.fetch import BAN_CAU_NAM
        OUT = ROOT / "du_lieu" / "van_hanh" / f"sst_{a.tang}.csv"
        inits = tmo.inits_op(a.tang)
        # tra SST theo vĩ độ THẬT: inits_op đã lật gương bán cầu Nam
        inits.loc[inits.basin.isin(BAN_CAU_NAM), "lat0"] *= -1
    elif a.tang:
        assert a.tang != "D0", "D0 thường chạy không có --tang"
        from stormtrack.fetch import BAN_CAU_NAM
        from stormtrack.mo_rong import mau_tang
        OUT = ROOT / "du_lieu" / "mo_rong" / f"sst_{a.tang}.csv"
        inits = mau_tang(a.tang)
        # tra SST theo vĩ độ THẬT: mau_tang đã lật gương bán cầu Nam
        inits.loc[inits.basin.isin(BAN_CAU_NAM), "lat0"] *= -1
    else:
        inits = init_times(load_storms(WP, NAM))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # bỏ qua theo cặp (sid, t0): mẫu mới ở một t0 đã làm (ví dụ thêm CARQ) vẫn phải được tính
    xong = set(map(tuple, pd.read_csv(OUT, parse_dates=["t0"])[["sid", "t0"]].values)) if OUT.exists() else set()
    con = inits[[k not in xong for k in zip(inits.sid, inits.t0)]]
    nhom = {u: g[["sid", "t0", "lat0", "lon0"]].itertuples(index=False, name=None)
            for u, g in con.groupby(con.t0.map(url_sst))}
    print(f"{len(inits)} mẫu, còn {len(con)} mẫu, {len(nhom)} file", flush=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(_tai, u, tmp): u for u in nhom}
        for i, f in enumerate(as_completed(futs), 1):
            append_csv(OUT, _ngay(f.result(), list(nhom[futs[f]])))
            if i % 50 == 0:
                print(f"{i}/{len(nhom)} file", flush=True)


if __name__ == "__main__":
    main()
