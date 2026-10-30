"""Đặc trưng môi trường GFS 0,5° (dòng dẫn, Venti2, đứt gió, ô gió/ẩm) cho mọi mẫu (sid, t0), hạn 0-120 h.

Hạn 0 tính quanh vị trí best track tại t0; hạn L tính trên dự báo GFS cùng lần khởi tạo t0, quanh vị trí dự báo
của từng mô hình AI tại L. Tải theo luồng, không lưu file GRIB.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.flow import patch, shear, steering, venti2
from stormtrack.gfs import fetch_fields
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import append_csv, done_t0, repair

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "du_lieu" / "moi_truong"
LEADS = (0, 24, 48, 72, 96, 120)
COLS = ["sid", "t0", "lead_h", "model", "vi_tri", "lat", "lon", "steer_u", "steer_v", "venti_u", "venti_v",
        "shear_u", "shear_v", "trang_thai"]


def positions(inits, tracks, lead_h):
    """Vị trí tính đặc trưng: hạn 0 là best track t0 (model "best"); hạn L là vị trí dự báo của từng mô hình,
    NaN giữ nguyên khi mô hình mất dấu."""
    if lead_h == 0:
        return pd.DataFrame({"sid": inits.sid.values, "t0": inits.t0.values, "lead_h": 0, "model": "best",
                             "vi_tri": "best_t0", "lat": inits.lat0.values, "lon": inits.lon0.values})
    tr = tracks[tracks.lead_h == lead_h].merge(inits[["sid", "t0"]], on=["sid", "t0"])
    return pd.DataFrame({"sid": tr.sid.values, "t0": tr.t0.values, "lead_h": lead_h, "model": tr.model.values,
                         "vi_tri": tr.model.values, "lat": tr.lat.values, "lon": tr.lon.values})


def job(t0, inits, tracks, o_dir):
    """Trả (t0, None) khi có lỗi (mạng, giải mã, kiểm giá trị) để t0 không vào log và được làm lại ở lần sau."""
    try:
        return _job(t0, inits, tracks, o_dir)
    except Exception as e:
        print(f"{t0}: {type(e).__name__}: {e}", flush=True)
        return t0, None


def _job(t0, inits, tracks, o_dir):
    rows, patches = [], {}
    for lead in LEADS:
        pos = positions(inits, tracks, lead)
        if pos.empty:
            continue
        ds = fetch_fields(t0, lead)
        for r in pos.itertuples():
            if ds is None:
                feat, st = [np.nan] * 6, "missing"
            elif not np.isfinite([r.lat, r.lon]).all():
                feat, st = [np.nan] * 6, "mat_dau"
            else:
                feat = [*steering(ds, r.lat, r.lon), *venti2(ds, r.lat, r.lon), *shear(ds, r.lat, r.lon)]
                st = "ok" if np.isfinite(feat).all() else "ngoai_o"
                key = "lead_0" if lead == 0 else f"{r.model}_lead_{lead}"
                patches.setdefault(r.sid, {})[key] = patch(ds, r.lat, r.lon)
            rows.append([r.sid, t0, lead, r.model, r.vi_tri, r.lat, r.lon, *feat, st])
    for sid, d in patches.items():
        np.savez_compressed(o_dir / f"{sid}_{t0:%Y%m%d%H}.npz", **d)
    return t0, pd.DataFrame(rows, columns=COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N t0 đầu (chạy thử)")
    args = ap.parse_args()
    o_dir = OUT / "o"
    o_dir.mkdir(parents=True, exist_ok=True)
    log, out = OUT / "log.csv", OUT / "dac_trung.csv"
    inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2027)))
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    repair(out, log)
    done = done_t0(log)
    todo = [t for t in sorted(inits.t0.unique()) if pd.Timestamp(t) not in done]
    if args.gioi_han:
        todo = todo[:args.gioi_han]
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, pd.Timestamp(t), inits[inits.t0 == t], tracks[tracks.t0 == t], o_dir) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            t0, df = f.result()
            if df is None:
                print(f"lỗi mạng ở {t0}, để lần chạy sau", flush=True)
                continue
            # ghi từng t0 xong ngay để chạy lại được khi đứt mạng
            append_csv(out, df)
            append_csv(log, pd.DataFrame({"t0": [t0], "n": [len(df)]}))
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
