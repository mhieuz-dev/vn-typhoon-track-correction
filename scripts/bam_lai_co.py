"""Bước 5c: bám lại tâm cho các ca vượt cận bất biến của tracker (bang_carq.py ghi co_tracker_<model>.csv: tâm đã chọn
cách best track d_A, CARQ cách best track delta, d_A + delta > 250 km, hoặc mất tâm hạn 0 mà CARQ lệch > 50 km). Chỉ tải
từ Drive đúng các file nền đó vào thư mục tạm, bám lại với đoán đầu là CARQ, so với quỹ đạo cũ rồi xoá file. Ghi
du_lieu/van_hanh/doi_quy_dao.csv (model, sid, t0, doi): ca nào quỹ đạo đổi thì chay_mang --dau-vao op loại mẫu đó, vì
môi trường các hạn sau đã tính quanh quỹ đạo cũ."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from stormtrack.ibtracs import BAN_CAU_NAM
from stormtrack.mo_rong import GFS_TU
from stormtrack.tracker import track

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"
DRIVE = "gdrive:PAPER_STORM/du_lieu"


def duong_dan(r):
    """Đường dẫn file nền trên Drive (tương đối DRIVE)."""
    if r.tang == "D0":
        return f"nen/{r.model}/{r.t0:%Y%m%d%H}.nc"
    nguon = r.model if r.t0 >= GFS_TU else "PANG_ERA5"
    return f"nen_mo_rong/{nguon}/{r.basin}/{r.t0:%Y%m%d%H}.nc"


def quy_dao_cu(r):
    if r.tang == "D0":
        tr = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    else:
        tr = pd.read_csv(ROOT / "ket_qua" / "mo_rong" / f"quy_dao_nen_{r.tang}.csv", parse_dates=["t0"],
                         keep_default_na=False, na_values=[""])
    return tr[(tr.model == r.model) & (tr.sid == r.sid) & (tr.t0 == r.t0)].sort_values("lead_h")


def main():
    co = pd.concat([pd.read_csv(p, parse_dates=["t0"], keep_default_na=False, na_values=[""])
                    for p in sorted(VH.glob("co_tracker_*.csv"))], ignore_index=True)
    op = pd.read_csv(VH / "op_t0.csv", parse_dates=["t0"], keep_default_na=False, na_values=[""])
    co = co.merge(op[["sid", "t0", "lat0_op", "lon0_op"]], on=["sid", "t0"])
    co["duong"] = [duong_dan(r) for r in co.itertuples()]
    tam = VH / "nen_tam"
    tam.mkdir(exist_ok=True)
    ds_file = tam / "danh_sach.txt"
    ds_file.write_text("\n".join(sorted(set(co.duong))) + "\n")
    subprocess.run(["rclone", "copy", DRIVE, str(tam), "--files-from", str(ds_file), "--transfers", "8"], check=True)
    rows = []
    for r in co.itertuples():
        f = tam / r.duong
        if not f.exists():
            rows.append((r.model, r.sid, r.t0, r.tang, "khong_file_drive"))
            continue
        with xr.open_dataset(f) as ds:
            msl = ds.msl.load()
        assert pd.Timestamp(msl.time.values[0]) == r.t0, f
        lat = -r.lat0_op if r.basin in BAN_CAU_NAM else r.lat0_op   # file nền tầng mở rộng đã lật gương
        moi = track(msl, lat, r.lon0_op)
        cu = quy_dao_cu(r)
        n = min(len(moi), len(cu))
        giong = (len(moi) == len(cu) and np.allclose(moi.lat.to_numpy()[:n], cu.lat.to_numpy()[:n], equal_nan=True)
                 and np.allclose(moi.lon.to_numpy()[:n] % 360, cu.lon.to_numpy()[:n] % 360, equal_nan=True))
        rows.append((r.model, r.sid, r.t0, r.tang, "giu_nguyen" if giong else "doi"))
    kq = pd.DataFrame(rows, columns=["model", "sid", "t0", "tang", "ket_qua"])
    kq.to_csv(VH / "doi_quy_dao.csv", index=False)
    print(kq.groupby(["tang", "model", "ket_qua"]).size().to_string())
    shutil.rmtree(tam)


if __name__ == "__main__":
    main()
