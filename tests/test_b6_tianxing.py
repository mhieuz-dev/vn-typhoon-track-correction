import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from stormtrack.b6_tianxing import (SHA256_GOC, chay_b6, chuan_lonlat, dau_vao_b6, giai_lonlat, mat_mat_b6,
                                    tao_mang_b6)
from stormtrack.mau_mang import chuan_hoa
from test_huan_luyen import _mau

NHO = dict(epochs=(1, 2), seeds=(0,), lrs=(1.5e-4, 1e-3))


def test_ma_nguon_trung_goc():
    p = Path(__file__).resolve().parents[1] / "src" / "stormtrack" / "tianxing" / "cyclone_model.py"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == SHA256_GOC


def test_forward_kich_thuoc_minh():
    m = _mau()
    mc = chuan_hoa(m, np.ones(30, bool))
    x = dau_vao_b6(m, mc, np.arange(4), torch.device("cpu"))
    assert x["images"].shape == (4, 1, 101, 101) and x["fields"].shape == (4, 6, 16, 21, 21)
    assert x["pred_lons"].shape == (4, 6) and torch.isfinite(x["pred_lons"]).all()
    net = tao_mang_b6(x["factors"].shape[1]).eval()
    assert net(**x).shape == (4, 5, 4)


def test_doi_chuan_hoa_hai_chieu():
    lat, lon = np.array([5.0, 19.0, 40.0]), np.array([105.0, 179.9, 200.0])
    a, b = chuan_lonlat(lon, lat)
    lo2, la2 = giai_lonlat(a, b)
    np.testing.assert_allclose(lo2, lon), np.testing.assert_allclose(la2, lat)


def test_mat_na_bo_han_khong_dich_va_cuong_do():
    out = torch.zeros(2, 5, 4)
    dich = torch.ones(2, 5, 2)
    co = torch.ones(2, 5, dtype=torch.bool)
    co[:, 1] = False
    a = mat_mat_b6(out, dich, co)
    out2 = out.clone()
    out2[:, 1, 2:] = 9.0       # hạn không có đích
    out2[:, :, :2] = 9.0       # kênh cường độ: không có nhãn trong mẫu của mình
    assert torch.equal(a, mat_mat_b6(out2, dich, co)) and a > 0


def test_chay_b6_mau_nho():
    m = _mau(n_mua=4)
    tr, chon = chay_b6(m, "thoi_gian", dev=torch.device("cpu"), **NHO)
    assert (tr.model == "TXTC").all() and not tr.duplicated(["sid", "t0", "lead_h"]).any()
    assert tr.lon.between(0, 360).all() and len(chon) == 1 and chon.n_epoch.iloc[0] in (1, 2) and chon.lr.iloc[0] in (1.5e-4, 1e-3)


def test_ban_du_cong_vi_tri_pangu():
    """TXTCr: đầu ra lon, lat = đầu ra mạng gốc + vị trí Pangu chuẩn hoá (hạn 24-120 h); kênh cường độ giữ nguyên."""
    m = _mau()
    mc = chuan_hoa(m, np.ones(30, bool))
    x = dau_vao_b6(m, mc, np.arange(4), torch.device("cpu"))
    torch.manual_seed(0)
    goc = tao_mang_b6(x["factors"].shape[1]).eval()
    du = tao_mang_b6(x["factors"].shape[1], du=True).eval()
    du.m.load_state_dict(goc.state_dict())
    p = torch.stack([x["pred_lons"], x["pred_lats"]], 2)[:, 1:]
    a, b = goc(**x), du(**x)
    assert torch.allclose(b[..., 2:], a[..., 2:] + p) and torch.equal(b[..., :2], a[..., :2])


def test_chay_b6_du_ten_txtcr():
    m = _mau(n_mua=4)
    tr, _ = chay_b6(m, "thoi_gian", dev=torch.device("cpu"), du=True, **NHO)
    assert (tr.model == "TXTCr").all()


def test_chay_b6_nhan_chia_va_chi_cham_mask():
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    chia = [("x", s != 2025, (s == 2025) & (np.arange(len(s)) % 2 == 0))]
    tr, chon = chay_b6(m, None, dev=torch.device("cpu"), du=True, chia=chia, chi_danh_gia=np.arange(len(s)) % 2 == 0, **NHO)
    assert set(tr.fold) == {"x"} and set(tr.sid) <= set(m.khoa.sid[chia[0][2]])


def test_chay_b6_luu_tam_va_chay_tiep(tmp_path, monkeypatch):
    """Lưu kết quả từng fold; chạy lại thì đọc fold đã xong, không train lại, ra đúng kết quả cũ."""
    import stormtrack.b6_tianxing as b6
    m = _mau(n_mua=4)
    tr1, chon1 = chay_b6(m, "loso", dev=torch.device("cpu"), du=True, tam=tmp_path, **NHO)
    assert len(list(tmp_path.glob("fold_*.csv"))) == len(chon1)

    def cam(*a, **k):
        raise AssertionError("không được train lại fold đã lưu")
    monkeypatch.setattr(b6, "_train", cam)
    tr2, chon2 = chay_b6(m, "loso", dev=torch.device("cpu"), du=True, tam=tmp_path, **NHO)
    assert np.allclose(tr1.lat, tr2.lat) and np.allclose(tr1.lon, tr2.lon) and (tr1.fold.astype(str) == tr2.fold.astype(str)).all()
    assert np.allclose(chon1.err_trong, chon2.err_trong)


def test_chay_b6_mask_phu_cung_mo_hinh():
    from stormtrack.huan_luyen import BT
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    te = s == 2025
    tr, _ = chay_b6(m, None, dev=torch.device("cpu"), du=True, chia=[("x", s != 2025, te, te.copy())], **NHO)
    a, b = tr[tr.model == "TXTCr"].reset_index(drop=True), tr[tr.model == "TXTCr" + BT].reset_index(drop=True)
    assert len(a) > 0 and len(a) == len(b) and np.allclose(a[["lat", "lon"]], b[["lat", "lon"]])
