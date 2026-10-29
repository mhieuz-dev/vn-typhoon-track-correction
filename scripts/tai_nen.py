"""Tải dự báo nền cho mọi lần khởi tạo có bão. Chạy lại được: file đã có thì bỏ qua.

Dùng đa tiến trình vì h5py giữ khoá toàn cục, đa luồng sẽ chạy tuần tự.
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from stormtrack.fetch import MODELS, fetch_crop
from stormtrack.ibtracs import init_times, load_storms

ROOT = Path(__file__).resolve().parents[1]


def run(m, t, out):
    s = time.time()
    try:
        status = "ok" if fetch_crop(m, t, out) else "missing"
    except Exception as e:  # lỗi mạng: ghi lại, lần chạy sau thử lại
        status = f"error:{type(e).__name__}"
    return m, t, status, round(time.time() - s, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--years", nargs=2, type=int, default=[2021, 2026])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "du_lieu" / "nen")
    a = ap.parse_args()

    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(a.years[0], a.years[1] + 1))
    t0s = sorted(init_times(storms).t0.unique())
    jobs = [(m, t) for m in a.models for t in t0s]
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "log_tai.csv"
    new = not log.exists() or log.stat().st_size == 0
    with open(log, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "t0", "status", "seconds"])
        futs = [pool.submit(run, m, t, a.out) for m, t in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            m, t, status, sec = fu.result()
            w.writerow([m, f"{t:%Y-%m-%d %H}", status, sec])
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
