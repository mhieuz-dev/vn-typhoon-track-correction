"""Kiểm chứng RQ3: dòng dẫn và Venti2 tính từ gió của chính Pangu, tại vị trí dự báo của Pangu, cho bão Biển Đông
2021-2025, hạn 24, 72, 120 h; để so với dòng dẫn GFS cùng vị trí trong du_lieu/moi_truong/dac_trung.csv.

Tải theo luồng, chỉ lưu đặc trưng (vài trăm KB). User duyệt 30/10/2026 (~41 GB tải).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.flow import steering, venti2
from stormtrack.gio_ai import fetch_ai_wind
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import append_csv, done_t0, repair
from stormtrack.regions import in_scs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "du_lieu" / "kiem_chung_pangu"
MODEL = "PANG_v100"
LEADS = (24, 72, 120)
COLS = ["sid", "t0", "lead_h", "lat", "lon", "steer_u", "steer_v", "venti_u", "venti_v", "trang_thai"]


def job(t0, pairs, tracks):
    """pairs: các (sid, t0) Biển Đông ở t0 này. Trả (t0, None) khi có lỗi để lần sau làm lại."""
    try:
        rows = []
        for lead in LEADS:
            ds = fetch_ai_wind(MODEL, t0, lead)
            tr = tracks[(tracks.model == MODEL) & (tracks.lead_h == lead)].set_index("sid")
            for sid in pairs.sid:
                lat, lon = (tr.loc[sid, "lat"], tr.loc[sid, "lon"]) if sid in tr.index else (np.nan, np.nan)
                if ds is None:
                    feat, st = [np.nan] * 4, "missing"
                elif not np.isfinite([lat, lon]).all():
                    feat, st = [np.nan] * 4, "mat_dau"
                else:
                    feat = [*steering(ds, lat, lon), *venti2(ds, lat, lon)]
                    st = "ok" if np.isfinite(feat).all() else "ngoai_o"
                rows.append([sid, t0, lead, lat, lon, *feat, st])
        return t0, pd.DataFrame(rows, columns=COLS)
    except Exception as e:
        print(f"{t0}: {type(e).__name__}: {e}", flush=True)
        return t0, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N t0 đầu (chạy thử)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log, out = OUT / "log.csv", OUT / "dac_trung_pangu.csv"
    inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2026)))
    pairs = inits[in_scs(inits.lat0, inits.lon0)][["sid", "t0"]]
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    pairs = pairs[pairs.t0.isin(tracks[tracks.model == MODEL].t0)]
    repair(out, log)
    done = done_t0(log)
    todo = [pd.Timestamp(t) for t in sorted(pairs.t0.unique()) if pd.Timestamp(t) not in done]
    if args.gioi_han:
        todo = todo[:args.gioi_han]
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, t, pairs[pairs.t0 == t], tracks[tracks.t0 == t]) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            t0, df = f.result()
            if df is None:
                continue
            append_csv(out, df)
            append_csv(log, pd.DataFrame({"t0": [t0], "n": [len(df)]}))
            if k % 20 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
