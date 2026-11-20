"""Đặc trưng môi trường cho tầng D1, D2 bằng đúng code bước 3 (scripts/tai_moi_truong.py), chỉ đổi nguồn trường và ô
cắt theo lưu vực. Trường: GFS 0,5° khi t0 từ 2021-01-01 (GFS_TU), WeatherBench2 1,5° nội suy về 0,5° trước đó (Sửa đổi 1). Bán
cầu Nam: cắt theo vĩ độ thật rồi lật gương (gfs.guong_truong), khớp quỹ đạo đã lật ở bam_tam_mo_rong. Mỗi việc là một
(lưu vực, t0); chạy lại được (log theo lưu vực và t0).
"""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from stormtrack.fetch import BAN_CAU_NAM, BOX_LUU_VUC
from stormtrack.gfs import fetch_fields, guong_truong
from stormtrack.mo_rong import GFS_TU, mau_tang
from stormtrack.nhat_ky import append_csv
from stormtrack.wb2 import fetch_fields_wb2

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("tai_moi_truong", Path(__file__).parent / "tai_moi_truong.py")
TMT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TMT)


def o_truong(b):
    """Ô cắt trường theo vĩ độ thật: lề như bước 3 (5 độ phía xích đạo, 10 độ phía cực, 10 độ tây, 15 độ đông)."""
    la0, la1, lo0, lo1 = BOX_LUU_VUC[b]
    return (la0 - 10, la1 + 5, lo0 - 10, lo1 + 15) if b in BAN_CAU_NAM else (la0 - 5, la1 + 10, lo0 - 10, lo1 + 15)


def o_nen_da_lat(b):
    """Ô dữ liệu nền theo quy ước đã lật gương, để nhận ra bão ra khỏi khung."""
    la0, la1, lo0, lo1 = BOX_LUU_VUC[b]
    return (-la1, -la0, lo0, lo1) if b in BAN_CAU_NAM else (la0, la1, lo0, lo1)


def lay_truong(b):
    def lay(t0, lead):
        f = fetch_fields_wb2 if t0 < GFS_TU else fetch_fields
        ds = f(t0, lead, box=o_truong(b))
        return guong_truong(ds) if ds is not None and b in BAN_CAU_NAM else ds
    return lay


def viec(b, t0, inits, tracks, o_dir):
    t0, df = TMT.job(t0, inits, tracks, o_dir, lay=lay_truong(b), box_nen=o_nen_da_lat(b))
    return b, t0, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", required=True, choices=["D1", "D2"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gioi-han", type=int, default=0)
    a = ap.parse_args()
    out_dir = ROOT / "du_lieu" / "mo_rong" / f"moi_truong_{a.tang}"
    o_dir = out_dir / "o"
    o_dir.mkdir(parents=True, exist_ok=True)
    log, out = out_dir / "log.csv", out_dir / "dac_trung.csv"
    inits = mau_tang(a.tang)
    tracks = pd.read_csv(ROOT / "ket_qua" / "mo_rong" / f"quy_dao_nen_{a.tang}.csv", parse_dates=["t0"],
                         keep_default_na=False, na_values=[""])
    done = set()
    if log.exists():
        d = pd.read_csv(log, parse_dates=["t0"], keep_default_na=False, na_values=[""])
        done = set(zip(d.basin, d.t0))
    todo = [(b, t) for (b, t), _ in inits.groupby(["basin", "t0"]) if (b, t) not in done]
    if a.gioi_han:
        todo = todo[:a.gioi_han]
    print(f"{a.tang}: {len(todo)} việc (lưu vực, t0)", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = []
        for b, t in todo:
            it = inits[(inits.basin == b) & (inits.t0 == t)]
            futs.append(ex.submit(viec, b, pd.Timestamp(t), it, tracks[(tracks.t0 == t) & tracks.sid.isin(it.sid)], o_dir))
        for k, f in enumerate(as_completed(futs), 1):
            b, t0, df = f.result()
            if df is None:
                continue
            append_csv(out, df.assign(basin=b))
            append_csv(log, pd.DataFrame({"basin": [b], "t0": [t0], "n": [len(df)]}))
            if k % 100 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
