"""Bước 5c: dự báo ngoài fold bên trong train cho từng lần ngoài của một lần chạy NET đã xong (dùng đúng cấu hình và số
epoch trong chon_<tên>_<thiết kế>_<tầng>.csv), để ước lượng hệ số hiệu chuẩn sigma chỉ trên train. Ghi
trong_<tên>_<thiết kế>_<tầng>.csv cạnh file kết quả. Cần GPU: khoảng nửa thời gian lần chạy chính."""
import argparse
import importlib.util
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("chay_mang", Path(__file__).parent / "chay_mang.py")
CM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bien-the", required=True, choices=list(CM.TAT))
    ap.add_argument("--thiet-ke", required=True, choices=["loso", "thoi_gian"])
    ap.add_argument("--tang", required=True, choices=["D0", "D1", "D2"])
    ap.add_argument("--dau-vao", choices=["best", "op"], default="best")
    a = ap.parse_args()
    import torch
    from stormtrack.cv import folds_tang
    from stormtrack.huan_luyen import du_bao_trong
    from stormtrack.thiet_bi import thiet_bi
    op = a.dau_vao == "op"
    out = ROOT / "ket_qua" / ("van_hanh" if op else "mo_rong")
    ten = f"{a.bien_the}-op" if op else a.bien_the
    chon = pd.read_csv(out / f"chon_{ten}_{a.thiet_ke}_{a.tang}.csv", dtype={"fold": str})
    dev, t = thiet_bi(), time.time()
    mau = CM.tai_mau_tang(a.tang, op)
    wp = (mau.khoa.basin == "WP").to_numpy()
    seeds = {"seeds": CM.SEED_KHAC[a.bien_the]["seeds"]} if a.bien_the in CM.SEED_KHAC else {}
    parts = []
    for name, tr, _ in folds_tang(mau.khoa, a.thiet_ke):
        c = chon[chon.fold == str(name)].iloc[0]
        cau_hinh = {"an": int(c.an), "dropout": float(c.dropout)}
        assert int(c.n_train) == int(tr.sum()), "mẫu train khác lần chạy chính"
        parts.append(du_bao_trong(mau, tr, cau_hinh, int(c.n_epoch), frozenset(CM.TAT[a.bien_the]),
                                  chi_danh_gia=wp, dev=dev, ten=ten, **seeds).assign(fold=name))
        print(f"fold {name}: {len(parts[-1])} dự báo, {time.time() - t:.0f} s", flush=True)
    kq = pd.concat(parts, ignore_index=True)
    assert not (pd.DatetimeIndex(kq.t0).year >= 2026).any()
    kq.to_csv(out / f"trong_{ten}_{a.thiet_ke}_{a.tang}.csv", index=False)
    print(f"{len(kq)} dự báo ngoài fold bên trong, {time.time() - t:.0f} s, "
          f"VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
