"""Bước 5c: ghép CARQ (a-deck mở) với mọi lần khởi tạo của D0, D1, D2 và kiểm chất lượng. Ghi du_lieu/van_hanh/op_t0.csv
(sid, t0, vị trí/gió CARQ ở vĩ độ thật, ly_do) mà chay_mang --dau-vao op đọc. In: tỉ lệ ghép theo tầng, lưu vực, năm;
lý do loại; khoảng cách CARQ tới best track IBTrACS (LAT/LON, ở WP phần lớn là JMA) và tới USA_LAT/LON (JTWC); kiểm
hợp lý: tâm Pangu hạn 0 (trường GFS dời xoáy theo TCVitals) phải gần CARQ hơn best track; cờ tracker (mục dưới)."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.geo import great_circle_km
from stormtrack.ibtracs import BAN_CAU_NAM
from stormtrack.van_hanh import carq_t0, doc_atcf, ghep

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"
# Tracker (stormtrack/tracker.py) chọn ứng viên hợp lệ gần đoán đầu nhất; hai ứng viên hợp lệ cách nhau trên 500 km.
# Nếu d_A + delta <= 250 km (d_A: tâm đã chọn tới best track, delta: CARQ tới best track) thì đổi đoán đầu sang CARQ vẫn
# chọn đúng tâm cũ ở hạn 0, nên cả quỹ đạo không đổi. Ca vượt ngưỡng phải chạy lại tracker.
NGUONG_TRACKER_KM = 250.0


def doc_carq():
    parts = []
    for p in sorted((VH / "adeck").glob("*.dat.gz")):
        with gzip.open(p, "rt") as f:
            lines = f.read().splitlines()
        if lines and lines != [""]:
            parts.append(doc_atcf([ln for ln in lines if ln], atcf_id=p.name[:8]))
    return carq_t0(pd.concat(parts, ignore_index=True))


def vi_tri_usa(keys):
    ib = pd.read_csv(ROOT / "du_lieu" / "ibtracs" / "all.csv", skiprows=[1], dtype=str, keep_default_na=False,
                     na_values=[""], usecols=["SID", "ISO_TIME", "USA_LAT", "USA_LON"])
    ib = ib.rename(columns={"SID": "sid"}).assign(t0=lambda d: pd.to_datetime(d.ISO_TIME))
    for c in ["USA_LAT", "USA_LON"]:
        ib[c] = pd.to_numeric(ib[c], errors="coerce")
    return keys.merge(ib[["sid", "t0", "USA_LAT", "USA_LON"]].drop_duplicates(["sid", "t0"]), on=["sid", "t0"],
                      how="left")


def tam_han0():
    """Tâm hạn 0 của từng mô hình (vĩ độ đã lật gương ở tầng mở rộng như inits)."""
    d0 = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    parts = [d0[d0.lead_h == 0]]
    for t in ("D1", "D2"):
        d = pd.read_csv(ROOT / "ket_qua" / "mo_rong" / f"quy_dao_nen_{t}.csv", parse_dates=["t0"],
                        keep_default_na=False, na_values=[""])
        parts.append(d[d.lead_h == 0])
    return pd.concat(parts, ignore_index=True)[["model", "sid", "t0", "lat", "lon"]].drop_duplicates(
        ["model", "sid", "t0"])


def main():
    # mã lưu vực Bắc Đại Tây Dương "NA" mà để mặc định pandas sẽ đọc thành NaN
    keys = pd.read_csv(VH / "atcf_id.csv", parse_dates=["t0"], keep_default_na=False, na_values=[""])
    keys = keys.merge(pd.read_csv(VH / "adeck" / "log.csv")[["atcf_id", "trang_thai"]], on="atcf_id", how="left")
    g = ghep(keys, doc_carq())
    g.loc[(g.ly_do == "khong_carq_t0") & g.trang_thai.eq("khong_file"), "ly_do"] = "khong_file_adeck"
    nam = g.basin.isin(BAN_CAU_NAM).to_numpy()
    g = vi_tri_usa(g)
    g["d_usa_km"] = great_circle_km(g.USA_LAT, g.USA_LON, g.lat0_op, g.lon0_op)
    g["nam"] = g.t0.dt.year
    print("== tỉ lệ ghép CARQ (ok / tổng) theo tầng, lưu vực ==")
    print(g.assign(ok=g.ly_do == "ok").groupby(["tang", "basin"]).ok.agg(["sum", "size", "mean"]).round(3).to_string())
    print("\n== theo năm ==\n" + g.assign(ok=g.ly_do == "ok").groupby("nam").ok.agg(["sum", "size", "mean"]).round(3)
          .to_string())
    print("\n== lý do loại ==\n" + g.groupby(["tang", "ly_do"]).size().unstack(fill_value=0).to_string())
    ok = g[g.ly_do == "ok"]
    q = [0.5, 0.9, 0.99]
    print("\n== khoảng cách CARQ (km), phân vị 50/90/99 ==")
    for c in ["d_best_km", "d_usa_km"]:
        print(c, ok.groupby("basin")[c].quantile(q).unstack().round(1).to_string(), sep="\n")
    # kiểm hợp lý: so ở quy ước đã lật gương như quỹ đạo
    t0m = tam_han0()
    lat_op = np.where(nam, -g.lat0_op, g.lat0_op)
    g = g.assign(lat_op_g=lat_op)
    for model in ("PANG_v100", "GRAP_v100", "FOUR_v200"):
        m = g.merge(t0m[t0m.model == model], on=["sid", "t0"], how="left")
        d_a = great_circle_km(m.lat0, m.lon0, m.lat, m.lon)          # tâm hạn 0 tới best track
        d_op = great_circle_km(m.lat_op_g, m.lon0_op, m.lat, m.lon)  # tâm hạn 0 tới CARQ
        sel = (m.ly_do == "ok") & np.isfinite(d_a)
        if not sel.any():
            continue
        print(f"\n{model}: n {sel.sum()}, trung vị tâm hạn 0 tới best {np.median(d_a[sel]):.1f} km, "
              f"tới CARQ {np.median(d_op[sel]):.1f} km")
        co = (m.ly_do == "ok") & ((d_a + m.d_best_km > NGUONG_TRACKER_KM)
                                  | (~np.isfinite(d_a) & (m.d_best_km > 50) & m.model.notna()))
        print(f"  cờ tracker (d_A + delta > {NGUONG_TRACKER_KM:.0f} km, hoặc mất tâm hạn 0 mà CARQ lệch > 50 km): "
              f"{int(co.sum())}")
        m[co][["sid", "t0", "tang", "basin", "d_best_km"]].assign(model=model, d_a=d_a[co]).to_csv(
            VH / f"co_tracker_{model}.csv", index=False)
    lon = ok.sort_values("d_best_km", ascending=False).head(8)
    print("\n== 8 ca CARQ lệch best track nhiều nhất (xem tay) ==\n" + lon[
        ["sid", "t0", "tang", "basin", "atcf_id", "lat0", "lon0", "lat0_op", "lon0_op", "vmax_op", "d_best_km",
         "d_usa_km"]].round(2).to_string())
    cot = ["sid", "t0", "tang", "basin", "atcf_id", "lat0_op", "lon0_op", "vmax_op", "pmin_op", "lat_m12", "lon_m12",
           "lat_m24", "lon_m24", "d_best_km", "d_usa_km", "ly_do"]
    g[cot].to_csv(VH / "op_t0.csv", index=False)
    print(f"\nghi {VH / 'op_t0.csv'}: {len(g)} hàng, ok {int((g.ly_do == 'ok').sum())}")


if __name__ == "__main__":
    main()
