"""Kiểm của Sửa đổi 1 (plans/2026-11-03-gd2-chot-quy-trinh.md): tầng D2 (2018-2020) tính dòng dẫn, Venti2, đứt gió trên
lưới 1,5° của WeatherBench2 rồi nội suy về 0,5°, còn D0, D1 dùng GFS 0,5°. Trên các lần khởi tạo WP 2021-2022 (467 ca hạn 0
quanh best track của bước 3), so hai cặp: (a) chỉ đổi lưới: GFS 0,5° gộp trung bình 3x3 về ô 1,5° (tâm ở bội số 1,5°,
xấp xỉ nội suy bảo toàn của WB2) rồi nội suy về 0,5° như wb2.fetch_fields_wb2, so với GFS 0,5°; (b) đổi cả lưới lẫn nguồn:
ERA5 1,5° của WB2 so với GFS 0,5° (đúng cặp có trong dữ liệu train), chỉ 2021 vì kho ERA5 1,5° dừng ở 2021-12-31. Chỉ hạn 0 so được (WB2 không có Pangu khởi tạo GFS).
Ghi ket_qua/lai_15_05/dac_trung.csv và in bảng tóm tắt."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.flow import shear, steering, venti2
from stormtrack.gfs import fetch_fields
from stormtrack.wb2 import fetch_fields_wb2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua" / "lai_15_05"
ERA5_HET = pd.Timestamp("2021-12-31 18:00")   # kho ERA5 240x121 của WB2 dừng ở đây (kiểm 20/11/2026)
CAP = {"steer": ("steer_u", "steer_v"), "venti": ("venti_u", "venti_v"), "shear": ("shear_u", "shear_v")}


def gop_15(ds):
    """Trung bình 3x3 điểm 0,5° quanh mỗi điểm lưới 1,5° (bội số 1,5°), rồi nội suy song tuyến về lưới gốc (mép ngoại suy)."""
    m = ds.rolling(latitude=3, longitude=3, center=True).mean()
    def boi_15(x):   # điểm bội số 1,5 độ có đủ cửa sổ 3x3 (bỏ điểm ngay mép ô cắt)
        x = x[1:-1]
        return x[np.isclose(np.mod(x, 1.5), 0) | np.isclose(np.mod(x, 1.5), 1.5)]
    la, lo = boi_15(ds.latitude.values), boi_15(ds.longitude.values)
    # dải mép dưới 1 độ nằm ngoài lưới 1,5 độ: ngoại suy tuyến tính thay vì NaN (flow nhân trọng số 0 với NaN ra NaN)
    return m.sel(latitude=la, longitude=lo).interp(latitude=ds.latitude, longitude=ds.longitude,
                                                   kwargs={"fill_value": "extrapolate"})


def so_cap(u_a, v_a, u_b, v_b):
    """Độ lớn hiệu vectơ (m/s) và góc lệch hướng (độ, 0 đến 180) giữa hai vectơ."""
    goc = np.degrees(np.arctan2(v_a, u_a) - np.arctan2(v_b, u_b))
    return {"lech": np.hypot(u_a - u_b, v_a - v_b), "lech_huong": np.abs((goc + 180) % 360 - 180)}


def _dac_trung(ds, lat, lon):
    return [*steering(ds, lat, lon), *venti2(ds, lat, lon), *shear(ds, lat, lon)]


def viec(t0, ca):
    g05 = fetch_fields(t0, 0)
    nguon = {"G05": g05, "G15": gop_15(g05)}
    if t0 <= ERA5_HET:
        nguon["E15"] = fetch_fields_wb2(t0, 0)
    rows = []
    for r in ca.itertuples():
        for ten, ds in nguon.items():
            rows.append([r.sid, t0, ten, *_dac_trung(ds, r.lat, r.lon)])
    return rows


def tom_tat(d, cu):
    cot = [c for v in CAP.values() for c in v]
    w = d.pivot_table(index=["sid", "t0"], columns="nguon", values=cot)
    chk = cu.set_index(["sid", "t0"])[cot].reindex(w.index)
    print(f"tái tạo GFS 0,5° so với bước 3: lệch tuyệt đối lớn nhất {np.nanmax(np.abs(w.xs('G05', axis=1, level=1)[cot].to_numpy() - chk.to_numpy())):.2e} m/s")
    print(f"{len(w)} ca, {w.index.get_level_values('t0').nunique()} lần khởi tạo")
    out = []
    for so in ("G15", "E15"):
        for ten, (cu_, cv) in CAP.items():
            ww = w.dropna(subset=[(cu_, so), (cv, so)])
            a_u, a_v, b_u, b_v = (ww[(c, n)].to_numpy() for c, n in ((cu_, so), (cv, so), (cu_, "G05"), (cv, "G05")))
            s = so_cap(a_u, a_v, b_u, b_v)
            out.append({"so": f"{so} - G05", "dac_trung": ten, "n": len(ww), "toc_do_tv_G05": np.median(np.hypot(b_u, b_v)),
                        "lech_tv": np.median(s["lech"]), "lech_p90": np.quantile(s["lech"], 0.9),
                        "r_u": np.corrcoef(a_u, b_u)[0, 1], "r_v": np.corrcoef(a_v, b_v)[0, 1],
                        "huong_tb": np.mean(s["lech_huong"]), "huong_tv": np.median(s["lech_huong"])})
    print(pd.DataFrame(out).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cu = pd.read_csv(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv", parse_dates=["t0"])
    cu = cu[(cu.lead_h == 0) & cu.t0.dt.year.isin([2021, 2022]) & (cu.trang_thai == "ok")]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "dac_trung.csv"
    if not f.exists():
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            fut = [ex.submit(viec, t0, ca) for t0, ca in cu.groupby("t0")]
            for i, x in enumerate(as_completed(fut), 1):
                rows += x.result()
                if i % 50 == 0:
                    print(f"{i}/{len(fut)} lần khởi tạo", flush=True)
        cot = ["sid", "t0", "nguon", "steer_u", "steer_v", "venti_u", "venti_v", "shear_u", "shear_v"]
        pd.DataFrame(rows, columns=cot).to_csv(f, index=False)
    tom_tat(pd.read_csv(f, parse_dates=["t0"]), cu)


if __name__ == "__main__":
    main()
