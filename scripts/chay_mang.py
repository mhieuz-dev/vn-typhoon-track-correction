"""Bước 5: mạng hiệu chỉnh đề xuất (NET), các biến thể ablation và B6 TianXing-TC, kiểm định chéo theo mùa 2021-2025.
Ghi ket_qua/mang/quy_dao_<bien_the>_<thiet_ke>.csv và chon_<bien_the>_<thiet_ke>.csv."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import SEASONS, folds, them_mua
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mau_mang import dung_mau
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bien-the", required=True, choices=[*TAT, "TXTC", "TXTCr"])
    ap.add_argument("--thiet-ke", required=True, choices=["loso", "thoi_gian"])
    a = ap.parse_args()
    import torch
    from stormtrack.thiet_bi import thiet_bi
    dev = thiet_bi()
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    mau = tai_mau()
    print(f"{len(mau.khoa)} mẫu, đích theo hạn {mau.co_dich.sum(0).tolist()}, dựng {time.time() - t:.0f} s", flush=True)
    if a.bien_the.startswith("TXTC"):
        from stormtrack.b6_tianxing import chay_b6
        tr, chon = chay_b6(mau, a.thiet_ke, dev=dev, du=a.bien_the == "TXTCr")
    else:
        from stormtrack.huan_luyen import chay_mang
        tr, chon = chay_mang(mau, a.thiet_ke, tat=frozenset(TAT[a.bien_the]), ten=a.bien_the, dev=dev,
                             **SEED_KHAC.get(a.bien_the, {}))
    assert not (pd.DatetimeIndex(tr.t0).year >= 2026).any() and not tr.duplicated(["sid", "t0", "lead_h"]).any()
    assert len(tr) == int(np.isfinite(mau.pangu).all(axis=2)[np.any([te for _, _, te in folds(mau.khoa, a.thiet_ke)], axis=0)].sum())
    tr.assign(thiet_ke=a.thiet_ke).to_csv(OUT / f"quy_dao_{a.bien_the}_{a.thiet_ke}.csv", index=False)
    chon.to_csv(OUT / f"chon_{a.bien_the}_{a.thiet_ke}.csv", index=False)
    print(chon.to_string(), f"\n{time.time() - t:.0f} s, VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
