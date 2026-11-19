"""Tỉ lệ bộ bám tâm còn giữ được bão theo mô hình nền và hạn (theo rà soát thứ hai, 18/11/2026): mọi phép hiệu chỉnh
chỉ áp được khi mô hình nền còn có tâm, nên mẫu đồng nhất ngầm điều kiện theo việc bám thành công. Mẫu số là các điểm
kiểm tra (sid, t0, hạn) mà best track còn là xoáy thuận nhiệt đới ("tc"), chỉ trên các lần khởi tạo mô hình có chạy
(có hàng hạn 0); tử số là điểm có tâm hữu hạn. Test WP 2021-2025, cả tập khởi tạo và tập có CARQ. In và ghi
ket_qua/van_hanh/bam_mat.csv."""
from pathlib import Path

import pandas as pd

from stormtrack.cv import LEADS, SEASONS
from stormtrack.errors import chon_mau, match_errors
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import read_csv_t0

ROOT = Path(__file__).resolve().parents[1]
K = ["sid", "t0", "lead_h"]


def ty_le_bam(diem, tracks):
    """diem: (sid, t0, lead_h) cần chấm; tracks: quỹ đạo một mô hình. Trả bảng lead_h, n, bam (tỉ lệ có tâm)."""
    chay = tracks[tracks.lead_h == 0][["sid", "t0"]].drop_duplicates()
    d = diem.merge(chay, on=["sid", "t0"])
    co = tracks.dropna(subset=["lat", "lon"])[K].assign(co=True)
    d = d.merge(co, on=K, how="left")
    return d.groupby("lead_h").agg(n=("sid", "size"), bam=("co", lambda x: x.notna().mean())).reset_index()


def main():
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    it = init_times(storms)
    gia = pd.concat([it[["sid", "t0"]].assign(lead_h=L, lat=0.0, lon=0.0) for L in LEADS], ignore_index=True)
    diem = chon_mau(match_errors(gia.assign(model="BT"), storms), "tc")[K]
    op = read_csv_t0(ROOT / "du_lieu" / "van_hanh" / "op_t0.csv")
    co_carq = op[(op.tang == "D0") & (op.ly_do == "ok")][["sid", "t0"]]
    nen = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    rows = []
    for m, tr in nen.groupby("model"):
        for tap, d in {"tat_ca": diem, "co_carq": diem.merge(co_carq, on=["sid", "t0"])}.items():
            rows.append(ty_le_bam(d, tr).assign(model=m, tap=tap))
    kq = pd.concat(rows, ignore_index=True)
    kq.to_csv(ROOT / "ket_qua" / "van_hanh" / "bam_mat.csv", index=False)
    print(kq.pivot_table(index=["tap", "model"], columns="lead_h", values="bam").round(3).to_string())
    print(kq.pivot_table(index=["tap", "model"], columns="lead_h", values="n").to_string())


if __name__ == "__main__":
    main()
