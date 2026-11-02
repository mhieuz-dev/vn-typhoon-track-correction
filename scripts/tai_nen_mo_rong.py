"""Tải dự báo nền cho tầng D1 (lưu vực khác WP, 2021-2025, Pangu và FourCastNet khởi tạo GFS) và D2 (mọi lưu vực
2018-2020: Pangu khởi tạo ERA5 từ WeatherBench2; từ 2020-09-30 dùng bản GFS của kho NOAA). Mỗi việc là một (nguồn,
lưu vực, t0) nên nhiều bão cùng lưu vực cùng t0 dùng chung một file. Chạy lại được: file đã có thì bỏ qua.

Bám tâm xong thì chuyển file cắt lên Drive và xoá bản máy (ổ đĩa hạn chế); xem scripts/bam_tam_mo_rong.py.
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from stormtrack.fetch import fetch_crop, fetch_crop_wb2
from stormtrack.mo_rong import mau_tang, viec

ROOT = Path(__file__).resolve().parents[1]


def run(nguon, b, t0, out):
    s = time.time()
    try:
        f = fetch_crop_wb2(t0, out, b) if nguon == "PANG_ERA5" else fetch_crop(nguon, t0, out, luu_vuc=b)
        status = "ok" if f else "missing"
    except Exception as e:  # lỗi mạng: ghi lại, lần chạy sau thử lại
        status = f"error:{type(e).__name__}"
    return nguon, b, t0, status, round(time.time() - s, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", required=True, choices=["D1", "D2"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--nam", type=int, nargs="*", help="chỉ các năm này (chạy cuốn chiếu theo năm)")
    ap.add_argument("--out", type=Path, default=ROOT / "du_lieu" / "nen_mo_rong")
    a = ap.parse_args()
    mau = mau_tang(a.tang)
    if a.nam:
        mau = mau[mau.t0.dt.year.isin(a.nam)]
    jobs = viec(mau)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "log_tai.csv"
    new = not log.exists() or log.stat().st_size == 0
    print(f"{a.tang}: {len(mau)} lần khởi tạo, {len(jobs)} file", flush=True)
    with open(log, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["nguon", "luu_vuc", "t0", "status", "seconds"])
        futs = [pool.submit(run, *j, a.out) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            n, b, t, status, sec = fu.result()
            w.writerow([n, b, f"{t:%Y-%m-%d %H}", status, sec])
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
