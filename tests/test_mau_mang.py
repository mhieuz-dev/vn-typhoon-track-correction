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
