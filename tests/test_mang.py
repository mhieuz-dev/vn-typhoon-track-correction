import numpy as np
import pytest
import torch

from stormtrack.mang import NHOM, MangHieuChinh, cot_cua_nhom, mat_mat_nll

COT_TINH = ("lat0", "u12", "steer0_u", "sst_r2", "lat0_thieu", "sst_r2_thieu")
COT_HAN = ("p_de", "f_de", "do_tan_pf", "steerL_u", "lechL_u", "p_de_thieu", "do_tan_pf_thieu")


def _vao(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(anh=torch.randn(n, 3, 128, 128, generator=g), o=torch.randn(n, 6, 16, 21, 21, generator=g),
                tinh=torch.randn(n, len(COT_TINH), generator=g), han=torch.randn(n, 5, len(COT_HAN), generator=g))


def _mang(**kw):
    torch.manual_seed(0)
    return MangHieuChinh(COT_TINH, COT_HAN, **kw).eval()


def test_cot_cua_nhom():
    assert cot_cua_nhom("dan", COT_TINH) == [2]
    assert cot_cua_nhom("dan", COT_HAN) == [3, 4]
    assert cot_cua_nhom("tan", COT_HAN) == [1, 2, 6]
    assert cot_cua_nhom("sst", COT_TINH) == [3, 5]
    assert set(NHOM) == {"anh", "o", "dan", "tan", "sst"}


def test_hinh_dang_dau_ra():
    assert _mang()(**_vao()).shape == (4, 5, 3)


def test_so_tham_so():
    n = sum(p.numel() for p in MangHieuChinh(COT_TINH, COT_HAN, an=64).parameters())
    assert n < 500_000


@pytest.mark.parametrize("nhom,khoa", [("anh", "anh"), ("o", "o"), ("dan", "han"), ("dan", "tinh"),
                                        ("tan", "han"), ("sst", "tinh")])
def test_tat_nhom_khong_phu_thuoc(nhom, khoa):
    m = _mang(tat=frozenset({nhom}))
    x = _vao()
    y = m(**x)
    x2 = dict(x)
    if khoa in ("anh", "o"):
        x2[khoa] = torch.randn_like(x[khoa])
    else:
        cot = cot_cua_nhom(nhom, COT_TINH if khoa == "tinh" else COT_HAN)
        x2[khoa] = x[khoa].clone()
        x2[khoa][..., cot] += 5.0
    assert torch.equal(y, m(**x2))
    # khi không tắt, chính thay đổi đó phải làm đổi đầu ra (test có khả năng phân biệt)
    assert not torch.allclose(_mang()(**x), _mang()(**x2))


def test_nll_bo_han_khong_dich():
    d = torch.zeros(2, 5, 3)
    dich = torch.ones(2, 5, 2)
    co = torch.tensor([[True, True, False, True, True]] * 2)
    a = mat_mat_nll(d, dich, co)
    d2 = d.clone()
    d2[:, 2, :2] = 50.0
    assert torch.equal(a, mat_mat_nll(d2, dich, co))


def test_nll_dung_cho_nho_hon():
    dich = torch.tensor([[[1.0, -0.5]] * 5])
    co = torch.ones(1, 5, dtype=torch.bool)
    dung = torch.cat([dich, torch.zeros(1, 5, 1)], dim=2)
    lech = dung.clone()
    lech[..., 0] += 1.0
    assert mat_mat_nll(dung, dich, co) < mat_mat_nll(lech, dich, co)


def test_qua_khop_lo_nho():
    torch.manual_seed(0)
    m = MangHieuChinh(COT_TINH, COT_HAN, an=32, dropout=0.0)
    x = _vao(n=40)
    dich = torch.randn(40, 5, 2)
    co = torch.ones(40, 5, dtype=torch.bool)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    m.train()
    dau = mat_mat_nll(m(**x), dich, co).item()
    for _ in range(300):
        opt.zero_grad()
        l = mat_mat_nll(m(**x), dich, co)
        l.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        assert ((m(**x)[..., :2] - dich) ** 2).mean() < 0.1 * (dich ** 2).mean()
