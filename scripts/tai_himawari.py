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

from stormtrack.himawari import (AREA, candidates, crop_bt, khung_label, segments_for_box, slot_url_mot_file,
                                 slot_urls, window)
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import append_csv, done_t0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "du_lieu" / "himawari"
OFFSETS_H = (-6, -3, 0)
# đoạn B13 bình thường nén 1,2-3,2 MB; khung 2024-11-10 23:50 chỉ 18-26 KB (quét hỏng), coi như thiếu
MIN_BYTES = 200_000


def _download(t, segs, tmp, s, sat):
    """Tải và giải nén các đoạn của khung t ở kho sat; kho cũ chỉ có một file cả đĩa thì lấy file đó; None nếu thiếu."""
    paths = []
    for k, url in enumerate(slot_urls(t, segs, sat)):
        r = s.get(url, timeout=120)
        mot_file = k == 0 and r.status_code == 404
        if mot_file:
            url = slot_url_mot_file(t, sat)
            r = s.get(url, timeout=300)
        if r.status_code == 429 or r.status_code >= 500:
            raise requests.HTTPError(f"{r.status_code} tạm thời")
        if r.status_code != 200 or len(r.content) < MIN_BYTES:
            return None
        p = tmp / Path(url).name.removesuffix(".bz2")
        p.write_bytes(bz2.decompress(r.content))
        paths.append(p)
        if mot_file:   # một file đã là cả đĩa
            break
    return paths


def _crops(paths, storms):
    """Ô ảnh cho từng (sid, lat0, lon0) từ các đoạn đã tải."""
    from satpy import Scene
    sc = Scene(reader="ahi_hsd", filenames=[str(p) for p in paths])
    sc.load(["B13"])
    da = sc["B13"]
    out = {}
    for sid, la, lo in storms:
        w = window(la, lo)
        if w is None:
            continue
        r0, r1, c0, c1 = w
        bt = da[r0:r1, c0:c1].values
        lons, lats = AREA.get_lonlats(data_slice=(slice(r0, r1), slice(c0, c1)))
        lons, lats = np.where(np.isfinite(lons) & (np.abs(lons) < 1e30), lons, np.nan), np.where(np.abs(lats) < 1e30, lats, np.nan)
        out[sid] = crop_bt(bt, lons, lats, la, lo)
    return out


def _frame(t, storms, tmp_root, s):
    """{sid: (ô ảnh, nhãn khung)} cho mốc t, thử lần lượt các khung/vệ tinh; bão không có ảnh thì vắng mặt."""
    segs = sorted({k for _, la, lo in storms for k in segments_for_box(la, lo)})
    if not segs:
        return {}
    tmp = Path(tempfile.mkdtemp(dir=tmp_root))
    try:
        for tt, sat in candidates(t):
            got = _download(tt, segs, tmp, s, sat)
            if got:
                return {sid: (img, khung_label(tt, sat)) for sid, img in _crops(got, storms).items()}
        return {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def job(t0, storms, tmp_root):
    """storms: [(sid, lat0, lon0)]. Trả (t0, {sid: (bt, khung, nan_frac)}) hoặc (t0, None) khi lỗi mạng."""
    warnings.filterwarnings("ignore")
    import dask
    dask.config.set(scheduler="synchronous")
    s = requests.Session()
    res = {sid: ([], [], []) for sid, _, _ in storms}
    nan_img = np.full((256, 256), np.nan, dtype="float16")
    for off in OFFSETS_H:
        try:
            got = _frame(t0 + pd.Timedelta(hours=off), storms, tmp_root, s)
            # thiếu một đoạn chỉ làm mất khung của bão cần đoạn đó: thử lại từng bão với đúng các đoạn của nó
            if len(storms) > 1 and any(sid not in got for sid, _, _ in storms):
                for st in storms:
                    if st[0] not in got:
                        got.update(_frame(t0 + pd.Timedelta(hours=off), [st], tmp_root, s))
        except Exception as e:
            # lỗi mạng hay lỗi đọc file: không ghi log để lần sau làm lại, không làm sập cả lượt chạy
            print(f"{t0}: {type(e).__name__}: {e}", flush=True)
            return t0, None
        for sid, _, _ in storms:
            img, used = got.get(sid, (nan_img, ""))
            res[sid][0].append(img)
            res[sid][1].append(used)
            res[sid][2].append(float(np.isnan(img.astype("float32")).mean()))
    return t0, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N t0 đầu (chạy thử)")
    ap.add_argument("--tang", choices=["D2"], help="tầng mở rộng bước 5b: chỉ bão WP (Sửa đổi 2)")
    args = ap.parse_args()
    global OUT
    if args.tang:
        OUT = ROOT / "du_lieu" / "mo_rong" / f"himawari_{args.tang}"
    OUT.mkdir(parents=True, exist_ok=True)
    tmp_root = OUT / "tmp"
    tmp_root.mkdir(exist_ok=True)
    log = OUT / "log.csv"
    if args.tang:
        from stormtrack.mo_rong import mau_tang
        inits = mau_tang(args.tang)
        inits = inits[inits.basin == "WP"]
    else:
        inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2027)))
    done = done_t0(log)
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
            append_csv(log, pd.DataFrame(rows))
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
