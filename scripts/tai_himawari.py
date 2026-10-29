"""Ô ảnh Himawari B13 quanh mọi bão tại t0 - 6 h, t0 - 3 h, t0 (khung quét xong trước mốc). Xoá file gốc ngay."""
import argparse
import bz2
import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from stormtrack.himawari import AREA, ROWS_PER_SEG, crop_bt, segments_for_box, slot_urls, slots
from stormtrack.ibtracs import init_times, load_storms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "du_lieu" / "himawari"
OFFSETS_H = (-6, -3, 0)


def _download(t, segs, tmp, s):
    """Tải và giải nén các đoạn của khung t; False nếu thiếu đoạn nào."""
    paths = []
    for url in slot_urls(t, segs):
        r = s.get(url, timeout=120)
        if r.status_code != 200:
            return None
        p = tmp / Path(url).name.removesuffix(".bz2")
        p.write_bytes(bz2.decompress(r.content))
        paths.append(p)
    return paths


def _crops(paths, storms):
    """Ô ảnh cho từng (sid, lat0, lon0) từ các đoạn đã tải."""
    from satpy import Scene
    sc = Scene(reader="ahi_hsd", filenames=[str(p) for p in paths])
    sc.load(["B13"])
    da = sc["B13"]
    out = {}
    for sid, la, lo in storms:
        segs = segments_for_box(la, lo)
        r0, r1 = (segs[0] - 1) * ROWS_PER_SEG, segs[-1] * ROWS_PER_SEG
        cols = [AREA.get_array_indices_from_lonlat(((lo + d + 180) % 360) - 180, la)[0] for d in (-5.5, 0, 5.5)]
        cols = [int(c) for c in cols if not np.ma.is_masked(c)]
        c0, c1 = max(min(cols) - 20, 0), min(max(cols) + 20, AREA.width)
        bt = da[r0:r1, c0:c1].values
        lons, lats = AREA.get_lonlats(data_slice=(slice(r0, r1), slice(c0, c1)))
        lons, lats = np.where(np.isfinite(lons) & (np.abs(lons) < 1e30), lons, np.nan), np.where(np.abs(lats) < 1e30, lats, np.nan)
        out[sid] = crop_bt(bt, lons, lats, la, lo)
    return out


def job(t0, storms, tmp_root):
    """storms: [(sid, lat0, lon0)]. Trả (t0, {sid: (bt, khung, nan_frac)}) hoặc (t0, None) khi lỗi mạng."""
    warnings.filterwarnings("ignore")
    import dask
    dask.config.set(scheduler="synchronous")
    s = requests.Session()
    res = {sid: ([], [], []) for sid, _, _ in storms}
    segs = sorted({k for _, la, lo in storms for k in segments_for_box(la, lo)})
    for off in OFFSETS_H:
        tmp = Path(tempfile.mkdtemp(dir=tmp_root))
        try:
            got, used = None, ""
            for t in slots(t0 + pd.Timedelta(hours=off)):
                got = _download(t, segs, tmp, s) if segs else None
                if got:
                    used = f"{t:%Y%m%d%H%M}"
                    break
            crops = _crops(got, storms) if got else {}
        except requests.RequestException:
            return t0, None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for sid, _, _ in storms:
            img = crops.get(sid, np.full((256, 256), np.nan, dtype="float16"))
            res[sid][0].append(img)
            res[sid][1].append(used)
            res[sid][2].append(float(np.isnan(img.astype("float32")).mean()))
    return t0, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N t0 đầu (chạy thử)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp_root = OUT / "tmp"
    tmp_root.mkdir(exist_ok=True)
    log = OUT / "log.csv"
    inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2027)))
    done = set(pd.read_csv(log, parse_dates=["t0"]).t0) if log.exists() else set()
    todo = [pd.Timestamp(t) for t in sorted(inits.t0.unique()) if pd.Timestamp(t) not in done]
    if args.gioi_han:
        todo = todo[:args.gioi_han]
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, t, [tuple(x) for x in inits[inits.t0 == t][["sid", "lat0", "lon0"]].values.tolist()],
                          tmp_root) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            t0, res = f.result()
            if res is None:
                print(f"lỗi mạng ở {t0}, để lần chạy sau", flush=True)
                continue
            rows = []
            for sid, (imgs, khung, nanf) in res.items():
                np.savez_compressed(OUT / f"{sid}_{t0:%Y%m%d%H}.npz", bt=np.stack(imgs), khung=np.array(khung),
                                    nan_frac=np.array(nanf))
                rows.append({"t0": t0, "sid": sid, "khung": "|".join(khung), "nan_frac": "|".join(f"{x:.3f}" for x in nanf)})
            pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False)
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
