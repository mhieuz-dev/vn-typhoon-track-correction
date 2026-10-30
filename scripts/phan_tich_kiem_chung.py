"""Bảng kiểm chứng RQ3: dòng dẫn GFS so với dòng dẫn của chính Pangu tại vị trí dự báo của Pangu (Biển Đông
2021-2025), và mỗi dòng dẫn khớp hướng đi của bão trong Pangu và của bão thật đến đâu."""
from pathlib import Path

import pandas as pd

from stormtrack.errors import holm, paired_diff
from stormtrack.ibtracs import load_storms
from stormtrack.kiem_chung import bang_so_sanh, ghep, sai_huong
from stormtrack.lech_gio import motion
from stormtrack.nhat_ky import read_csv_t0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua"


def main():
    pangu = read_csv_t0(ROOT / "du_lieu" / "kiem_chung_pangu" / "dac_trung_pangu.csv")
    gfs = read_csv_t0(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv")
    m = ghep(pangu, gfs)
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    mv = motion(tracks[tracks.model == "PANG_v100"]).drop(columns="model")
    # chuyển động thật 12 h của bão từ best track, quy về cùng khoá (sid, t0, lead_h)
    st = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2026))
    keys = m[["sid", "t0", "lead_h"]].drop_duplicates()
    rows = []
    for lead in sorted(keys.lead_h.unique()):
        for h in (lead - 12, lead):
            k = keys[keys.lead_h == lead].assign(time=lambda x: x.t0 + pd.Timedelta(hours=h), lead=h)
            rows.append(k.merge(st[["sid", "time", "lat", "lon"]], on=["sid", "time"]))
    bt = pd.concat(rows).drop(columns="lead_h").rename(columns={"lead": "lead_h"}).assign(model="best")
    that = motion(bt[["model", "sid", "t0", "lead_h", "lat", "lon"]]).drop(columns="model")
    a = bang_so_sanh(m, mv)
    b = bang_so_sanh(m, that)[["lead_h", "n_mv", "mae_huong_mv_pangu", "mae_huong_mv_gfs"]].rename(
        columns={"n_mv": "n_that", "mae_huong_mv_pangu": "mae_huong_that_pangu", "mae_huong_mv_gfs": "mae_huong_that_gfs"})
    t = a.merge(b, on="lead_h")
    t.to_csv(OUT / "kiem_chung_gio_pangu.csv", index=False)
    print(t.round(2).to_string(index=False))
    # dòng dẫn Pangu trừ dòng dẫn GFS (độ, âm là dòng dẫn Pangu khớp hơn), kiểm định đổi dấu theo cơn bão;
    # một họ 6 kiểm định (2 đích x 3 hạn) hiệu chỉnh Holm
    kd = pd.concat([paired_diff(sai_huong(m, x), "pangu", "gfs").assign(dich=name)
                    for name, x in (("chuyen_dong_pangu", mv), ("chuyen_dong_that", that))], ignore_index=True)
    kd = kd.rename(columns={"mean_a": "mae_pangu", "mean_b": "mae_gfs", "diff_km": "hieu_do"})
    kd["p_holm"] = holm(kd.p)
    kd.to_csv(OUT / "kiem_chung_gio_pangu_kiem_dinh.csv", index=False)
    print(kd.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
