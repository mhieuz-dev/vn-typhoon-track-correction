"""Bước 5: mạng hiệu chỉnh đề xuất (NET), các biến thể ablation và B6 TianXing-TC, kiểm định chéo theo mùa 2021-2025.
Ghi ket_qua/mang/quy_dao_<bien_the>_<thiet_ke>.csv và chon_<bien_the>_<thiet_ke>.csv. Bước 5b (--tang D0, D1, D2):
train trên tầng dữ liệu mở rộng, test vẫn là WP 2021-2025; ghi vào ket_qua/mo_rong/ với hậu tố _<tang>."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataclasses import replace

from stormtrack.cv import SEASONS, folds, folds_tang, them_mua
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mau_mang import dung_mau, noi_mau, them_luu_vuc
from stormtrack.mo_rong import bao_tang, mau_tang
from stormtrack.nhat_ky import read_csv_t0

ROOT = Path(__file__).resolve().parents[1]
WP = ROOT / "du_lieu" / "ibtracs" / "wp.csv"
OUT = ROOT / "ket_qua" / "mang"
TAT = {"NET": (), "NET-anh": ("anh",), "NET-o": ("o",), "NET-dan": ("dan",), "NET-tan": ("tan",),
       "NET-sst": ("sst",), "NET-mt": ("o", "dan"), "NET-qk": ("anh", "o", "dan", "tan", "sst"), "NET-s2": ()}
# NET-s2: NET chạy lại với seed khác (chọn 5, huấn luyện 5-9) làm sàn nhiễu huấn luyện cho các hiệu ablation vài km;
# GPU không tái lập từng bit (AdaptiveAvgPool2d lan ngược trên CUDA không tất định).
SEED_KHAC = {"NET-s2": dict(seeds=(5, 6, 7, 8, 9), seed_chon=5)}


def tai_mau():
    storms = load_storms(WP, SEASONS)
    inits = them_mua(init_times(storms), storms)
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"]).merge(
        inits[["sid", "t0"]], on=["sid", "t0"])
    env = read_csv_t0(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv")
    sst = read_csv_t0(ROOT / "du_lieu" / "sst" / "sst_t0.csv")
    return dung_mau(inits, tracks, env, storms, sst, ROOT / "du_lieu" / "himawari", ROOT / "du_lieu" / "moi_truong" / "o")


def _tang_moi(t):
    """Mẫu mạng của một tầng mở rộng (D1 hoặc D2); season là năm dương lịch của t0 để chia theo ngày."""
    mr = ROOT / "du_lieu" / "mo_rong"
    inits = mau_tang(t)
    tracks = pd.read_csv(ROOT / "ket_qua" / "mo_rong" / f"quy_dao_nen_{t}.csv", parse_dates=["t0"])
    env = read_csv_t0(mr / f"moi_truong_{t}" / "dac_trung.csv")
    sst = read_csv_t0(mr / f"sst_{t}.csv")
    m = dung_mau(inits, tracks, env, bao_tang(t), sst, mr / f"himawari_{t}", mr / f"moi_truong_{t}" / "o")
    k = m.khoa.merge(inits[["sid", "t0", "basin"]], on=["sid", "t0"], how="left")
    assert len(k) == len(m.khoa) and k.basin.notna().all()
    k["season"] = k.t0.dt.year
    kt = tracks[(tracks.model == "PANG_v100") & (tracks.lead_h == 0)].drop_duplicates(["sid", "t0"])
    era5 = k.merge(kt[["sid", "t0", "khoi_tao"]], on=["sid", "t0"], how="left").khoi_tao.eq("era5").to_numpy()
    return them_luu_vuc(replace(m, khoa=k), k.basin.to_numpy(), era5)


def tai_mau_tang(tang):
    """D0 là đúng mẫu bước 5 (WP 2021-2025) thêm cột lưu vực; D1 thêm lưu vực khác 2021-2025; D2 thêm 2018-2020."""
    d0 = tai_mau()
    d0 = them_luu_vuc(replace(d0, khoa=d0.khoa.assign(basin="WP")), np.full(len(d0.khoa), "WP"), np.zeros(len(d0.khoa), bool))
    them = {"D0": [], "D1": ["D1"], "D2": ["D1", "D2"]}[tang]
    mau = noi_mau([d0, *(_tang_moi(t) for t in them)])
    assert not mau.khoa.duplicated(["sid", "t0"]).any() and not (mau.khoa.t0.dt.year >= 2026).any()
    return mau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bien-the", required=True, choices=[*TAT, "TXTC", "TXTCr"])
    ap.add_argument("--thiet-ke", required=True, choices=["loso", "thoi_gian"])
    ap.add_argument("--tang", choices=["D0", "D1", "D2"], help="bước 5b: tầng dữ liệu train")
    a = ap.parse_args()
    out = ROOT / "ket_qua" / "mo_rong" if a.tang else OUT
    hau_to = f"_{a.tang}" if a.tang else ""
    import torch
    from stormtrack.thiet_bi import thiet_bi
    dev = thiet_bi()
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    mau = tai_mau_tang(a.tang) if a.tang else tai_mau()
    chia = folds_tang(mau.khoa, a.thiet_ke) if a.tang else folds(mau.khoa, a.thiet_ke)
    wp = (mau.khoa.basin == "WP").to_numpy() if a.tang else None
    print(f"{len(mau.khoa)} mẫu, đích theo hạn {mau.co_dich.sum(0).tolist()}, dựng {time.time() - t:.0f} s", flush=True)
    if a.bien_the.startswith("TXTC"):
        from stormtrack.b6_tianxing import chay_b6
        tr, chon = chay_b6(mau, a.thiet_ke, dev=dev, du=a.bien_the == "TXTCr", chia=chia, chi_danh_gia=wp)
    else:
        from stormtrack.huan_luyen import chay_mang
        tr, chon = chay_mang(mau, a.thiet_ke, tat=frozenset(TAT[a.bien_the]), ten=a.bien_the, dev=dev, chia=chia,
                             chi_danh_gia=wp, **SEED_KHAC.get(a.bien_the, {}))
    assert not (pd.DatetimeIndex(tr.t0).year >= 2026).any() and not tr.duplicated(["sid", "t0", "lead_h"]).any()
    assert len(tr) == int(np.isfinite(mau.pangu).all(axis=2)[np.any([te for _, _, te in chia], axis=0)].sum())
    tr.assign(thiet_ke=a.thiet_ke).to_csv(out / f"quy_dao_{a.bien_the}_{a.thiet_ke}{hau_to}.csv", index=False)
    chon.to_csv(out / f"chon_{a.bien_the}_{a.thiet_ke}{hau_to}.csv", index=False)
    print(chon.to_string(), f"\n{time.time() - t:.0f} s, VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
