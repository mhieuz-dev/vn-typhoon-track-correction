import numpy as np
import pandas as pd
import pytest

from stormtrack.hieu_chuan import ban_kinh, do_phu, do_phu_ci, he_so_scale, nll


def _mau(n=20000, sigma=2.0, c=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(0, c * sigma, (2, n))
    return np.hypot(x, y), np.full(n, sigma)


def test_ban_kinh_gauss_2_chieu():
    assert ban_kinh(1.0, 0.5) == pytest.approx(1.1774, abs=1e-4)
    assert ban_kinh(2.0, 0.9) == pytest.approx(2 * np.sqrt(-2 * np.log(0.1)))


def test_do_phu_dung_khi_sigma_dung():
    r, s = _mau()
    for p in (0.5, 0.7, 0.9):
        assert do_phu(r, s, p) == pytest.approx(p, abs=0.01)


def test_he_so_scale_tim_lai_do_qua_tu_tin():
    r, s = _mau(c=1.5)
    c = he_so_scale(r, s)
    assert c == pytest.approx(1.5, rel=0.02)
    assert do_phu(r, s, 0.9) < 0.8 and do_phu(r, s, 0.9, c=c) == pytest.approx(0.9, abs=0.01)
    assert nll(r, c * s).mean() < nll(r, s).mean()


def test_do_phu_ci_bootstrap_theo_bao():
    r, s = _mau(n=4000)
    df = pd.DataFrame({"sid": np.repeat(np.arange(400), 10), "r_km": r, "sigma_km": s})
    m, lo, hi = do_phu_ci(df, 0.7, n_boot=300, seed=1)
    assert lo < m < hi and lo < 0.7 < hi and hi - lo < 0.06
