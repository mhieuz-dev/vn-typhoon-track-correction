"""Bảng tham chiếu cho bài báo: sai số theo từng mùa bão của NET-anh-pp-D2, Pangu và CONS trên mẫu đồng nhất họ
van_hanh (bỏ một mùa, toàn WP), đặt cạnh sai số chính thức hằng năm của RSMC Tokyo (JMA).

Số JMA chép từ dòng "Annual Mean (Total)" của Bảng 4.1 trong "Annual Report on the Activities of the RSMC Tokyo -
Typhoon Center" các năm 2021 đến 2024 (jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/<năm>/Text/
Text<năm>.pdf, tải 20/11/2026; báo cáo 2025 chưa công bố). Đây chỉ là tham chiếu KHÔNG đồng nhất: JMA chấm dự báo
chính thức của mình theo best track JMA, trên mọi bão có tên của năm, với mẫu và thời điểm phát tin khác mẫu của bài.

Chạy: env -u PYTHONPATH .venv/bin/python -I scripts/bang_bai_bao.py  (ghi ket_qua/bai_bao/theo_mua.csv)
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RA = ROOT / "ket_qua" / "bai_bao"
MO_HINH = ("NET-anh-pp-D2", "PANG_v100", "CONS")
# km ở 24, 48, 72, 96, 120 giờ
JMA_CHINH_THUC = {2021: (87, 157, 225, 261, 264), 2022: (72, 124, 172, 195, 267),
                  2023: (61, 110, 165, 249, 356), 2024: (71, 106, 152, 245, 424)}


def theo_mua(e):
    """Sai số trung bình theo (mô hình, mùa, hạn); mùa lấy từ 4 ký tự đầu của SID IBTrACS."""
    e = e.assign(season=e.sid.str[:4].astype(int))
    return (e.groupby(["model", "season", "lead_h"]).err_km.agg(mean_km="mean", n="size").reset_index())


def _bang_van_hanh():
    p = ROOT / "scripts" / "bang_van_hanh.py"
    spec = importlib.util.spec_from_file_location("bang_van_hanh", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    bv = _bang_van_hanh()
    storms = bv.load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", bv.SEASONS)
    e = bv.gop_seed(bv.chon_mau(bv.match_errors(bv.doc("loso"), storms), "tc"))
    chinh = bv.homogeneous(e, [m for m in bv.CHINH if m in set(e.model)])
    s = theo_mua(chinh[chinh.model.isin(MO_HINH)])
    jma = pd.DataFrame([{"model": "JMA_chinh_thuc", "season": y, "lead_h": h, "mean_km": v, "n": pd.NA}
                        for y, vs in JMA_CHINH_THUC.items() for h, v in zip(bv.LEADS, vs)])
    s = pd.concat([s, jma], ignore_index=True)
    RA.mkdir(parents=True, exist_ok=True)
    s.to_csv(RA / "theo_mua.csv", index=False)
    print(s.pivot_table(index=["season", "model"], columns="lead_h", values="mean_km").round(1).to_string())
    print(s[s.model == "NET-anh-pp-D2"].pivot(index="season", columns="lead_h", values="n").to_string())


if __name__ == "__main__":
    main()
