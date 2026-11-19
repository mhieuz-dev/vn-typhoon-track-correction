import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stormtrack.mau_mang import COT_HAN, COT_TINH, MauMang


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "chay_mang.py"
    spec = importlib.util.spec_from_file_location("chay_mang", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mau(mua, basin, tag):
    n = len(mua)
    khoa = pd.DataFrame({"sid": [f"{tag}{i}" for i in range(n)],
                         "t0": pd.date_range("2018-07-01", periods=n, freq="12h"),
                         "season": mua, "basin": basin})
    z = lambda *s: np.zeros((n, *s), np.float32)
    return MauMang(khoa, z(3, 4, 4), z(3), z(6, 1, 2, 2), z(6), z(len(COT_TINH)), z(5, len(COT_HAN)), z(5, 2),
                   np.ones((n, 5), bool), z(5, 2))


def test_mau_pp_mask_phu_la_best_track_cua_ca_test(monkeypatch):
    cm = _load()
    # train (best track): D2 có 2018-2020 và lưu vực EP; test vận hành: WP 2021-2025, ít ca hơn (thiếu CARQ)
    m_tr = _mau([2018, 2019, 2021, 2021, 2022, 2023, 2024, 2025, 2022], ["WP"] * 8 + ["EP"], "B")
    m_te = _mau([2021, 2022, 2023, 2025], ["WP"] * 4, "O")
    monkeypatch.setattr(cm, "tai_mau_tang", lambda tang, van_hanh, nen: m_te if van_hanh else m_tr)
    mau, chia = cm.mau_pp("D2", "PANG_v100", None, "loso")
    assert len(mau.khoa) == 13 and all(len(c) == 4 for c in chia)
    for name, tr, te, phu in chia:
        y = int(name)
        assert not tr[9:].any() and not te[:9].any() and not phu[9:].any()
        assert (te[9:] == (m_te.khoa.season.to_numpy() == y)).all()
        assert (phu[:9] == ((m_tr.khoa.season.to_numpy() == y) & (m_tr.khoa.basin == "WP").to_numpy())).all()
        assert not (tr & phu).any()   # ca best track được dự báo không nằm trong train của fold
    # fold 2022: EP 2022 bị bỏ khỏi train (cùng ngày, chung khí quyển) và không vào mask phụ (chỉ chấm WP)
    _, tr, _, phu = chia[1]
    assert not tr[8] and not phu[8] and phu[4]


def test_co_chua_kiem_bat_ca_co_tracker_chua_bam_lai():
    cm = _load()
    t = pd.Timestamp("2021-07-21 12:00")
    co = pd.DataFrame({"sid": ["A", "B", "C"], "t0": [t] * 3, "tang": ["D0", "D0", "D1"]})
    dq = pd.DataFrame({"model": ["PANG_v100", "FOUR_v200"], "sid": ["A", "B"], "t0": [t, t],
                       "ket_qua": ["giu_nguyen", "doi"]})
    # B chỉ được kiểm cho FourCastNet, không cho Pangu; C thuộc tầng khác nên không tính ở D0
    assert cm._co_chua_kiem(co, dq, "PANG_v100", "D0").sid.tolist() == ["B"]
    assert cm._co_chua_kiem(co, dq, "PANG_v100", "D1").sid.tolist() == ["C"]
    assert cm._co_chua_kiem(co, dq.assign(model="PANG_v100"), "PANG_v100", "D0").empty


def test_bien_the_seed_khac_va_ablation_pp():
    cm = _load()
    assert cm.TAT["NET-anh-mt"] == ("anh", "o", "dan")
    for b in ("NET", "NET-anh", "NET-anh-mt", "NET-qk"):
        assert cm.TAT[f"{b}-s2"] == cm.TAT[b] and cm.TAT[f"{b}-s3"] == cm.TAT[b]
        assert cm.SEED_KHAC[f"{b}-s2"] == dict(seeds=(5, 6, 7, 8, 9), seed_chon=5)
        assert cm.SEED_KHAC[f"{b}-s3"] == dict(seeds=(10, 11, 12, 13, 14), seed_chon=10)
    assert "NET-anh" not in cm.SEED_KHAC   # bộ seed gốc giữ nguyên (0-4)


def test_bo_anh_chi_khi_tat_anh():
    cm = _load()
    m = _mau([2021, 2022], ["WP", "WP"], "B")
    assert cm._bo_anh(m, ("o",)).anh is m.anh
    nho = cm._bo_anh(m, ("anh", "o"))
    assert nho.anh.shape == (2, 3, 8, 8) and not nho.anh.any() and nho.o is m.o
