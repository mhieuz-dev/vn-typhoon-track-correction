"""Bám tâm trên file cắt của tầng D1, D2 (scripts/tai_nen_mo_rong.py), tham số bộ bám giữ như bước 2. Ghi
ket_qua/mo_rong/quy_dao_nen_<tang>.csv (gộp với lần chạy trước, bỏ trùng khoá) với model PANG_v100 hoặc FOUR_v200 và cột
khoi_tao ("gfs" hoặc "era5") để phần sau dùng chung code với bước 5. Vĩ độ bán cầu Nam đã lật gương.

--day-len: sau khi bám, chép file cắt lên Drive (rclone copy rồi rclone check MD5) và chỉ xoá bản máy của các file đã khớp.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.tracker import track
from stormtrack.mo_rong import GFS_TU, mau_tang

ROOT = Path(__file__).resolve().parents[1]
NEN = ROOT / "du_lieu" / "nen_mo_rong"
OUT = ROOT / "ket_qua" / "mo_rong"
DRIVE = "gdrive:PAPER_STORM/du_lieu/nen_mo_rong"
KHOA = ["model", "sid", "t0", "lead_h"]



def doc_quy_dao(p):
    """Đọc quy_dao_nen_<tang>.csv giữ mã lưu vực "NA" (mặc định pandas đọc thành NaN); ô trống vẫn là NaN."""
    return pd.read_csv(p, parse_dates=["t0"], keep_default_na=False, na_values=[""])


def bam(mau, nen=NEN):
    """Một dòng mỗi (model, sid, t0, lead_h) có file cắt; ghi lại file đã dùng để biết được phép xoá file nào."""
    rows, dung = [], []
    for (b, t0), g in mau.groupby(["basin", "t0"]):
        nguon = ["PANG_v100", "FOUR_v200"] if t0 >= GFS_TU else ["PANG_ERA5"]
        for n in nguon:
            f = nen / n / b / f"{t0:%Y%m%d%H}.nc"
            if not f.exists():
                continue
            with xr.open_dataset(f) as ds:
                msl = ds.msl.load()
            assert pd.Timestamp(msl.time.values[0]) == t0, f"{f} không bắt đầu ở {t0}"
            assert (pd.Series(msl.time.values).diff().dropna() == pd.Timedelta(hours=6)).all(), f
            assert np.isfinite(msl.values).all(), f"{f} có NaN"
            for r in g.itertuples():
                tr = track(msl, r.lat0, r.lon0)
                rows.append(tr.assign(model="PANG_v100" if n == "PANG_ERA5" else n, sid=r.sid, t0=t0, basin=b,
                                      khoi_tao="era5" if n == "PANG_ERA5" else "gfs"))
            dung.append(f)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=KHOA)), dung


def day_len(files, nen=NEN):
    """Chép lên Drive, check MD5, chỉ xoá file đã khớp; trả số file đã xoá."""
    rel = sorted(str(f.relative_to(nen)) for f in files)
    lst = nen / "_danh_sach.txt"
    lst.write_text("\n".join(rel) + "\n")
    subprocess.run(["rclone", "copy", str(nen), DRIVE, "--files-from", str(lst), "--transfers", "8"], check=True)
    r = subprocess.run(["rclone", "check", str(nen), DRIVE, "--files-from", str(lst), "--one-way",
                        "--combined", "-"], capture_output=True, text=True)
    khop = {line[2:] for line in r.stdout.splitlines() if line.startswith("= ")}
    for p in rel:
        if p in khop:
            (nen / p).unlink()
    return len(khop & set(rel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", required=True, choices=["D1", "D2"])
    ap.add_argument("--nam", type=int, nargs="*")
    ap.add_argument("--day-len", action="store_true")
    a = ap.parse_args()
    mau = mau_tang(a.tang)
    if a.nam:
        mau = mau[mau.t0.dt.year.isin(a.nam)]
    tr, dung = bam(mau)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"quy_dao_nen_{a.tang}.csv"
    if p.exists():
        tr = pd.concat([doc_quy_dao(p), tr], ignore_index=True)
    tr = tr.drop_duplicates(KHOA, keep="last").sort_values(KHOA)
    tr.to_csv(p, index=False)
    co = tr[tr.lead_h.isin([24, 72, 120])].groupby(["basin", "model", "lead_h"]).lat.apply(lambda x: x.notna().mean())
    print(f"{len(dung)} file, {tr[['sid', 't0']].drop_duplicates().shape[0]} mẫu; tỉ lệ còn bám:\n{co.round(3).to_string()}")
    if a.day_len:
        print(f"đã chép, khớp MD5 và xoá bản máy {day_len(dung)}/{len(dung)} file", flush=True)


if __name__ == "__main__":
    main()
