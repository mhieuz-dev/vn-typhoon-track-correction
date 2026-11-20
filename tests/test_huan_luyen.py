import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from stormtrack.geo import dich_km
from stormtrack.huan_luyen import chay_mang, chon_long, du_bao, huan_luyen
from stormtrack.mau_mang import COT_HAN, COT_TINH, MauMang, chuan_hoa

NHO = dict(luoi=[{"an": 16, "dropout": 0.1}, {"an": 16, "dropout": 0.3}], epoch_toi_da=4, moc=2)


def _mau(n_mua=6, seed=0, mua=(2021, 2022, 2023, 2024, 2025)):
    rng = np.random.default_rng(seed)
    n = n_mua * len(mua)
    khoa = pd.DataFrame({"sid": [f"S{i}" for i in range(n)],
                         "t0": pd.date_range("2021-07-01", periods=n, freq="12h"),
                         "season": np.repeat(mua, n_mua)})
    tinh = rng.normal(size=(n, len(COT_TINH))).astype(np.float32)
    han = rng.normal(size=(n, 5, len(COT_HAN))).astype(np.float32)
    dich = (han[..., :2] * 80 + 30).astype(np.float32)
    co = np.ones((n, 5), bool)
    co[0, 2] = False
    dich[0, 2] = np.nan
    pangu = np.stack([np.full((n, 5), 18.0), np.full((n, 5), 130.0)], axis=2).astype(np.float32)
    return MauMang(khoa, rng.normal(size=(n, 3, 128, 128)).astype(np.float32), np.zeros((n, 3), np.float32),
                   rng.normal(size=(n, 6, 16, 21, 21)).astype(np.float32), np.zeros((n, 6), np.float32),
                   tinh, han, dich, co, pangu)


def test_lap_lai_cung_seed():
    m = chuan_hoa(_mau(), np.ones(30, bool))
    idx = np.arange(30)
    a, _ = huan_luyen(m, idx, {"an": 16, "dropout": 0.1}, 2, seed=3, tat=frozenset(), dev=torch.device("cpu"))
    b, _ = huan_luyen(m, idx, {"an": 16, "dropout": 0.1}, 2, seed=3, tat=frozenset(), dev=torch.device("cpu"))
    pa, pb = du_bao([a], m, idx, "NET"), du_bao([b], m, idx, "NET")
    pd.testing.assert_frame_equal(pa, pb)


def test_chon_long_khong_nhin_test():
    m = _mau()
    tr = m.khoa.season.to_numpy() != 2025
    a = chon_long(m, tr, frozenset(), dev=torch.device("cpu"), **NHO)
    m2 = dataclasses.replace(m, dich=m.dich.copy(), anh=m.anh.copy())
    m2.dich[~tr] += 500
    m2.anh[~tr] *= 9
    b = chon_long(m2, tr, frozenset(), dev=torch.device("cpu"), **NHO)
    assert a["cau_hinh"] == b["cau_hinh"] and a["n_epoch"] == b["n_epoch"]
    pd.testing.assert_frame_equal(a["bang"], b["bang"])
    assert set(a["bang"].columns) >= {"an", "dropout", "epoch", "err_km"}


def test_du_bao_qua_180_va_chi_han_pangu_bam():
    m = _mau()
    m.pangu[:, :, 1] = 179.5
    m.pangu[1, 4] = np.nan
    mc = chuan_hoa(m, np.ones(30, bool))
    model, _ = huan_luyen(mc, np.arange(30), {"an": 16, "dropout": 0.1}, 1, seed=0, tat=frozenset(),
                          dev=torch.device("cpu"))
    p = du_bao([model], mc, np.arange(3), "NET")
    assert len(p) == 3 * 5 - 1 and not ((p.sid == "S1") & (p.lead_h == 120)).any()
    assert p.lon.between(0, 360).all() and set(p.columns) == {"model", "sid", "t0", "lead_h", "lat", "lon",
                                                               "sigma_km", "de_km", "dn_km"}
    r = p.iloc[0]
    la, lo = dich_km(18.0, 179.5, r.de_km, r.dn_km)
    assert r.lat == pytest.approx(la) and r.lon == pytest.approx(lo)


def test_chay_mang_mau_nho():
    m = _mau(n_mua=4)
    for design, n_fold in (("loso", 5), ("thoi_gian", 1)):
        tr, chon = chay_mang(m, design, seeds=(0, 1), dev=torch.device("cpu"), **NHO)
        assert tr.fold.nunique() == n_fold and len(chon) == n_fold
        assert not tr.duplicated(["sid", "t0", "lead_h"]).any() and (tr.model == "NET").all()
        if design == "thoi_gian":
            assert set(m.khoa.set_index("sid").season[tr.sid.unique()]) == {2024, 2025}


def test_tu_choi_2026():
    m = _mau(mua=(2021, 2022, 2023, 2024, 2026))
    with pytest.raises(ValueError):
        chay_mang(m, "loso", seeds=(0,), dev=torch.device("cpu"), **NHO)


def test_seed_chon_truyen_vao_chon_long(monkeypatch):
    """NET-s2 (sàn nhiễu huấn luyện): seed chọn cấu hình bên trong phải đổi theo seed_chon, không cố định 0."""
    import stormtrack.huan_luyen as H
    goc, thay = H.huan_luyen, []

    def ghi(mau, idx, ch, n_epoch, seed, tat, **kw):
        thay.append(seed)
        return goc(mau, idx, ch, n_epoch, seed, tat, **kw)

    monkeypatch.setattr(H, "huan_luyen", ghi)
    m = _mau(n_mua=3)
    H.chay_mang(m, "thoi_gian", seeds=(7,), seed_chon=5, luoi=[{"an": 8, "dropout": 0.1}], epoch_toi_da=2, moc=1)
    assert set(thay) == {5, 7}


def test_chon_long_chi_danh_gia_tren_mask(monkeypatch):
    """Bước 5b: chọn cấu hình bên trong chỉ chấm trên WP của mùa bỏ ra; mùa không có WP thì bỏ qua."""
    import stormtrack.huan_luyen as H
    goc, thay = H.huan_luyen, []

    def ghi(mau, idx, ch, n_epoch, seed, tat, idx_danh_gia=None, **kw):
        thay.append(np.asarray(idx_danh_gia))
        return goc(mau, idx, ch, n_epoch, seed, tat, idx_danh_gia=idx_danh_gia, **kw)

    monkeypatch.setattr(H, "huan_luyen", ghi)
    m = _mau(n_mua=4)
    wp = np.arange(len(m.khoa)) % 2 == 0
    wp[m.khoa.season.to_numpy() == 2022] = False
    H.chon_long(m, np.ones(len(wp), bool), frozenset(), luoi=[{"an": 8, "dropout": 0.1}], epoch_toi_da=2, moc=1,
                chi_danh_gia=wp)
    assert len(thay) == 4 and all(wp[i].all() for i in thay)


def test_chay_mang_nhan_chia_tu_ngoai():
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    chia = [("x", s != 2025, (s == 2025) & (np.arange(len(s)) < 70))]
    tr, chon = chay_mang(m, None, seeds=(0,), chia=chia, luoi=[{"an": 8, "dropout": 0.1}], epoch_toi_da=2, moc=1)
    assert set(tr.fold) == {"x"} and set(tr.sid) <= set(m.khoa.sid[chia[0][2]])


def test_du_bao_trong_ngoai_fold_chi_trong_train(monkeypatch):
    # dự báo ngoài fold bên trong train để ước lượng hệ số nón: mỗi mùa train lần lượt bị giữ ra, không chạm mùa test
    import stormtrack.huan_luyen as H
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    tr = s != 2025
    cham = np.ones(len(s), bool)
    cham[s == 2022] = False   # mùa không có mẫu được chấm thì bỏ qua
    goi = []
    goc = H.huan_luyen
    monkeypatch.setattr(H, "huan_luyen", lambda mau, idx, *a, **k: goi.append(set(mau.khoa.season.to_numpy()[idx]))
                        or goc(mau, idx, *a, **k))
    out = H.du_bao_trong(m, tr, {"an": 8, "dropout": 0.1}, 2, frozenset(), seeds=(0, 1), chi_danh_gia=cham,
                         dev=torch.device("cpu"))
    assert set(out.mua_trong) == {2021, 2023, 2024}
    assert all(2025 not in g for g in goi) and len(goi) == 3 * 2
    for mua_giu, g in zip([2021, 2021, 2023, 2023, 2024, 2024], goi):
        assert mua_giu not in g
    assert set(out.sid) <= set(m.khoa.sid[tr & cham]) and (out.sigma_km > 0).all()


def _dem_ban_chuan_hoa(monkeypatch):
    """Thay chuan_hoa bằng bản ghi lại số bản chuẩn hoá cũ còn sống mỗi lần tạo bản mới (mỗi bản cỡ 2,7 GB ở tầng pp)."""
    import gc
    import weakref
    import stormtrack.huan_luyen as H
    song, con_song = [], []

    def ghi(mau, tr):
        gc.collect()
        con_song.append(sum(r() is not None for r in song))
        mc = chuan_hoa(mau, tr)
        song.append(weakref.ref(mc))
        return mc
    monkeypatch.setattr(H, "chuan_hoa", ghi)
    return con_song


def test_chay_mang_giai_phong_ban_chuan_hoa_giua_fold(monkeypatch):
    # NET-anh-pp loso D2 bị OOM ở fold 2: bản chuẩn hoá của fold trước còn sống khi tạo bản mới
    con_song = _dem_ban_chuan_hoa(monkeypatch)
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    chia = [(y, s != y, s == y) for y in (2024, 2025)]
    chay_mang(m, None, seeds=(0,), chia=chia, luoi=[{"an": 8, "dropout": 0.1}], epoch_toi_da=1, moc=1,
              dev=torch.device("cpu"))
    assert len(con_song) > 2 and max(con_song) == 0


def test_du_bao_trong_giai_phong_ban_chuan_hoa_giua_mua(monkeypatch):
    import stormtrack.huan_luyen as H
    con_song = _dem_ban_chuan_hoa(monkeypatch)
    m = _mau(n_mua=3)
    H.du_bao_trong(m, m.khoa.season.to_numpy() != 2025, {"an": 8, "dropout": 0.1}, 1, frozenset(), seeds=(0,),
                   dev=torch.device("cpu"))
    assert len(con_song) == 4 and max(con_song) == 0


def test_chay_mang_mask_phu_cung_mo_hinh():
    # bước 5c sau rà soát: chấm cùng mô hình trên đầu vào best track (mask phụ) để đo giá bỏ best track không lẫn
    # nhiễu huấn luyện; mask phụ trùng mask test thì hai bộ dự báo phải giống hệt
    from stormtrack.huan_luyen import BT
    m = _mau(n_mua=3)
    s = m.khoa.season.to_numpy()
    te = s == 2025
    tr, _ = chay_mang(m, None, seeds=(0,), chia=[("x", s != 2025, te, te.copy())], luoi=[{"an": 8, "dropout": 0.1}],
                      epoch_toi_da=1, moc=1, ten="NET", dev=torch.device("cpu"))
    a, b = tr[tr.model == "NET"].reset_index(drop=True), tr[tr.model == "NET" + BT].reset_index(drop=True)
    assert len(a) > 0 and len(a) == len(b)
    assert np.allclose(a[["lat", "lon", "sigma_km"]], b[["lat", "lon", "sigma_km"]])
