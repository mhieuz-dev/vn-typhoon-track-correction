import numpy as np
import pandas as pd
import pytest

from stormtrack.dac_trung_vo_huong import bang_dac_trung
from stormtrack.mau_mang import COT_HAN, COT_TINH, chuan_hoa, dung_mau
from test_dac_trung_vo_huong import T0, _env, _inits, _storms, _tracks

LEADS = (24, 48, 72, 96, 120)


def _sst():
    return pd.DataFrame({"sid": ["S1"], "t0": [T0], "sst_r2": [29.0], "sst_r5": [28.5]})


def _files(tmp, nan_frac=(0.0, 0.0, 0.0), leads=LEADS):
    a, o = tmp / "anh", tmp / "o"
    a.mkdir(exist_ok=True), o.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    np.savez(a / f"S1_{T0:%Y%m%d%H}.npz", bt=(250 + rng.random((3, 256, 256)) * 30).astype(np.float16),
             khung=np.array(["a"] * 3), nan_frac=np.array(nan_frac))
    keys = {"lead_0": rng.random((16, 21, 21), dtype=np.float32)}
    keys |= {f"PANG_v100_lead_{L}": rng.random((16, 21, 21), dtype=np.float32) for L in leads}
    np.savez(o / f"S1_{T0:%Y%m%d%H}.npz", **keys)
    return a, o


def _mau(tmp, storms=None, tracks=None, **kw):
    tr = _tracks() if tracks is None else tracks
    a, o = _files(tmp, **kw)
    return dung_mau(_inits(), tr, _env(tr), _storms() if storms is None else storms, _sst(), a, o)


def test_khop_bang_dac_trung(tmp_path):
    m = _mau(tmp_path)
    tr = _tracks()
    for j, L in enumerate(LEADS):
        b = bang_dac_trung(_inits(), tr, _env(tr), _storms(), L).iloc[0]
        np.testing.assert_allclose(m.han[0, j], b[list(COT_HAN)].to_numpy(float), rtol=1e-5)
        np.testing.assert_allclose(m.dich[0, j], b[["de_km", "dn_km"]].to_numpy(float), rtol=1e-4, atol=1e-3)
    assert m.tinh[0, COT_TINH.index("sst_r2")] == pytest.approx(29.0)
    assert m.anh.shape == (1, 3, 128, 128) and m.o.shape == (1, 6, 16, 21, 21)


def test_co_dich_chi_khi_tc_va_pangu_bam(tmp_path):
    s = _storms()
    s.loc[s.time == T0 + pd.Timedelta(hours=48), "tc"] = False
    m = _mau(tmp_path, storms=s, tracks=_tracks(lost={("PANG_v100", 96)}))
    assert m.co_dich[0].tolist() == [True, False, True, False, True]
    assert np.isnan(m.pangu[0, 3]).all() and np.isfinite(m.pangu[0, 2]).all()


def test_anh_thieu_khi_nan_frac_lon(tmp_path):
    m = _mau(tmp_path, nan_frac=(0.06, 0.0, 0.05))
    assert m.anh_thieu[0].tolist() == [1.0, 0.0, 0.0]


def test_o_thieu_khi_khong_file(tmp_path):
    m = _mau(tmp_path, leads=(24, 48))
    assert m.o_thieu[0].tolist() == [0, 0, 0, 1, 1, 1]


def test_khong_ro_ri_tuong_lai(tmp_path):
    s2 = _storms()
    later = s2.time > T0
    s2.loc[later, "lat"] += 3
    s2.loc[later, "wind"] = 10.0
    a, b = _mau(tmp_path), _mau(tmp_path, storms=s2)
    for k in ("anh", "o", "tinh", "han", "pangu"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert not np.allclose(a.dich, b.dich)


def _hai_mau(tmp_path):
    m = _mau(tmp_path)
    k = m.khoa
    import dataclasses
    so = {f: np.concatenate([getattr(m, f), getattr(m, f) * 3 + 1]) for f in ("anh", "o", "tinh", "han", "dich")}
    giu = {f: np.concatenate([getattr(m, f)] * 2) for f in ("anh_thieu", "o_thieu", "co_dich", "pangu")}
    return dataclasses.replace(m, khoa=pd.concat([k, k.assign(sid="S2")], ignore_index=True), **so, **giu)


def test_chuan_hoa_chi_dung_train(tmp_path):
    m = _hai_mau(tmp_path)
    tr = np.array([True, False])
    a = chuan_hoa(m, tr)
    m2 = _hai_mau(tmp_path)
    m2.tinh[1] += 100
    m2.o[1] -= 50
    m2.anh[1] += 7
    m2.han[1] += 9
    b = chuan_hoa(m2, tr)
    for k in ("anh", "o", "tinh", "han"):
        np.testing.assert_allclose(getattr(a, k)[0], getattr(b, k)[0])
    assert a.tinh.shape[1] == 2 * len(COT_TINH) and np.isfinite(a.o).all() and np.isfinite(a.anh).all()
    assert a.cot_tinh[len(COT_TINH)] == "lat0_thieu"


def test_them_luu_vuc_onehot_era5_doy_va_co_thieu():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_huan_luyen import _mau as _mau_gia
    from stormtrack.mau_mang import LUU_VUC_COT, them_luu_vuc
    m = _mau_gia(n_mua=1)
    m.anh_thieu[1] = 1
    m.o_thieu[2, 3] = 1
    b = np.array(["WP", "SP", "NA", "SI", "EP"])
    e = np.array([False, True, False, False, True])
    g = them_luu_vuc(m, b, e)
    t = pd.DataFrame(g.tinh, columns=g.cot_tinh)
    assert [f"lv_{x}" for x in ("EP", "NA", "NI", "SI", "SP", "WP")] == list(LUU_VUC_COT)
    assert (t[list(LUU_VUC_COT)].sum(axis=1) == 1).all() and t.loc[1, "lv_SP"] == 1 and t.loc[0, "lv_WP"] == 1
    assert t.khoi_tao_era5.tolist() == [0, 1, 0, 0, 1]
    # bán cầu Nam: mùa lệch nửa năm, sin, cos ngày trong năm đổi dấu
    t0 = pd.DataFrame(m.tinh, columns=m.cot_tinh)
    assert t.loc[1, "doy_sin"] == -t0.loc[1, "doy_sin"] and t.loc[0, "doy_cos"] == t0.loc[0, "doy_cos"]
    assert t.loc[1, ["anh_thieu_0", "anh_thieu_1", "anh_thieu_2"]].tolist() == [1, 1, 1]
    h = g.han[:, :, list(g.cot_han).index("o_thieu_L")]
    assert h[2, 2] == 1 and h.sum() == 1      # o_thieu[:, 3] là hạn thứ 3 trong LEADS (chỉ số 2 của han)
    assert t.o_thieu_0.sum() == 0


def test_co_thieu_thuoc_nhom_ablation():
    from stormtrack.mang import cot_cua_nhom
    cot = ("lat0", "anh_thieu_0", "o_thieu_0", "o_thieu_L", "lv_WP", "khoi_tao_era5")
    assert cot_cua_nhom("anh", cot) == [1] and cot_cua_nhom("o", cot) == [2, 3]


def test_noi_mau_giu_thu_tu_va_tu_choi_cot_lech():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from dataclasses import replace
    from test_huan_luyen import _mau as _mau_gia
    from stormtrack.mau_mang import noi_mau
    a, b = _mau_gia(n_mua=1), _mau_gia(n_mua=2, seed=1)
    c = noi_mau([a, b])
    assert len(c.khoa) == len(a.khoa) + len(b.khoa) and c.khoa.index.equals(pd.RangeIndex(len(c.khoa)))
    np.testing.assert_array_equal(c.tinh[len(a.khoa):], b.tinh)
    assert c.o.shape[0] == c.tinh.shape[0] == c.co_dich.shape[0]
    with pytest.raises(ValueError):
        noi_mau([a, replace(b, cot_tinh=b.cot_tinh[::-1])])


def test_o_han0_doc_tu_thu_muc_rieng(tmp_path):
    # ô gió hạn 0 vận hành (quanh CARQ) nằm ở thư mục riêng; các hạn sau vẫn lấy từ file cũ
    tr = _tracks()
    a, o = _files(tmp_path)
    o0 = tmp_path / "o0"
    o0.mkdir()
    np.savez(o0 / f"S1_{T0:%Y%m%d%H}.npz", lead_0=np.full((16, 21, 21), 7.0, np.float32))
    m = dung_mau(_inits(), tr, _env(tr), _storms(), _sst(), a, o, thu_muc_o0=o0)
    goc = _mau(tmp_path)
    assert (m.o[0, 0] == 7.0).all() and m.o_thieu[0, 0] == 0
    np.testing.assert_array_equal(m.o[0, 1:], goc.o[0, 1:])
    m2 = dung_mau(_inits(), tr, _env(tr), _storms(), _sst(), a, o, thu_muc_o0=tmp_path / "khong_co")
    assert m2.o_thieu[0].tolist() == [1, 0, 0, 0, 0, 0]


def test_qua_khu_truyen_xuong_bang_dac_trung(tmp_path):
    tr = _tracks()
    a, o = _files(tmp_path)
    qk = pd.DataFrame({"sid": ["S1"], "t0": [T0], "gio0": [45.0], "u12": [1.0], "v12": [2.0], "u24": [3.0],
                       "v24": [4.0]})
    m = dung_mau(_inits(), tr, _env(tr), _storms(), _sst(), a, o, qua_khu=qk)
    assert m.tinh[0, COT_TINH.index("gio0")] == 45.0 and m.tinh[0, COT_TINH.index("v24")] == 4.0


def test_dich_anh_doi_tam_sang_carq():
    # ô 256x256 lưới 0,04 độ, hàng 0 ở phía bắc: tâm mới lệch bắc 0,08 độ, đông 0,12 độ thì ảnh trượt xuống 2 hàng,
    # sang trái 3 cột; dải mép không có ảnh lấy giá trị mép
    from stormtrack.mau_mang import dich_anh
    bt = np.arange(3 * 256 * 256, dtype=np.float32).reshape(3, 256, 256)
    out = dich_anh(bt, dlat=0.08, dlon=0.12)
    np.testing.assert_array_equal(out[:, 2:, :253], bt[:, :254, 3:])
    np.testing.assert_array_equal(out[:, 0, :253], bt[:, 0, 3:])
    np.testing.assert_array_equal(out[:, 5, 253:], np.repeat(bt[:, 3, 255:256], 3, axis=1))
    np.testing.assert_array_equal(dich_anh(bt, 0.0, 0.0), bt)


def test_dung_mau_doi_tam_anh_khi_co_lech(tmp_path):
    from stormtrack.mau_mang import dich_anh
    tr = _tracks()
    a, o = _files(tmp_path)
    lech = pd.DataFrame({"sid": ["S1"], "t0": [T0], "dlat": [0.4], "dlon": [-0.2]})
    m = dung_mau(_inits(), tr, _env(tr), _storms(), _sst(), a, o, lech_anh=lech)
    goc = np.load(a / f"S1_{T0:%Y%m%d%H}.npz")["bt"].astype(np.float32)
    ky_vong = dich_anh(goc, 0.4, -0.2).reshape(3, 128, 2, 128, 2).mean(axis=(2, 4))
    np.testing.assert_allclose(m.anh[0], ky_vong, rtol=1e-6)


def test_nen_graphcast_doc_o_va_vi_tri_cua_graphcast(tmp_path):
    tr = _tracks()
    a, o = _files(tmp_path)
    d = dict(np.load(o / f"S1_{T0:%Y%m%d%H}.npz"))
    d |= {f"GRAP_v100_lead_{L}": np.full((16, 21, 21), float(L), np.float32) for L in LEADS}
    np.savez(o / f"S1_{T0:%Y%m%d%H}.npz", **d)
    m = dung_mau(_inits(), tr, _env(tr), _storms(), _sst(), a, o, nen="GRAP_v100")
    assert (m.o[0, 3] == 72.0).all() and m.pangu[0, 2, 1] == pytest.approx(115.1)


def test_loc_mau_giu_dung_hang():
    from stormtrack.mau_mang import loc_mau, noi_mau
    import test_huan_luyen as th
    m = th._mau(n_mua=2)
    k = m.khoa.season.to_numpy() != 2021
    s = loc_mau(m, k)
    assert len(s.khoa) == k.sum() and s.khoa.index.tolist() == list(range(k.sum()))
    np.testing.assert_array_equal(s.tinh, m.tinh[k])
    np.testing.assert_array_equal(noi_mau([loc_mau(m, ~k), s]).dich[k.sum() * 0:(~k).sum()], m.dich[~k])
