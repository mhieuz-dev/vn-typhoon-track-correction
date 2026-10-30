import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bang_mang import CAP_MANG, cap_so_sanh, hieu_chuan, them_ho  # noqa: E402


def _t(caps):
    return pd.DataFrame([{"a": a, "b": b, "lead_h": L, "p": 0.01 * (i + 1)}
                         for i, (a, b) in enumerate(caps) for L in (24, 48, 72, 96, 120)])


def test_ho_holm_mang_25_va_ablation_30():
    abl = ["NET-anh", "NET-o", "NET-dan", "NET-tan", "NET-sst", "NET-qk"]
    caps = cap_so_sanh(["PANG_v100", "CONS", "XGB", "TXTC", "TXTCr", "NET", *abl])
    t = them_ho(_t(caps))
    assert (t.ho == "mang").sum() == 25 and (t.ho == "ablation").sum() == 30
    assert set(t[t.ho == "mang"].b) == {"PANG_v100", "CONS", "XGB", "TXTC", "TXTCr"} and (t[t.ho == "mang"].a == "NET").all()
    assert (t[t.ho == "ablation"].b == "NET").all()
    # Holm trong họ: p nhỏ nhất của họ ablation nhân đúng 30
    g = t[t.ho == "ablation"]
    assert g.p_holm.min() == pytest.approx(min(1, g.p.min() * 30))


def test_cap_bo_phuong_phap_chua_chay():
    caps = cap_so_sanh(["PANG_v100", "CONS", "XGB", "NET", "NET-anh"])
    assert ("NET", "TXTC") not in caps and ("NET-anh", "NET") in caps and len(caps) == 4


def test_hieu_chuan_gauss_dung():
    rng = np.random.default_rng(0)
    s = rng.uniform(50, 200, 20000)
    r = np.hypot(rng.normal(0, s), rng.normal(0, s))
    h = hieu_chuan(pd.DataFrame({"lead_h": 72, "err_km": r, "sigma_km": s}))
    row = h.iloc[0]
    assert row.trong_1s == pytest.approx(0.393, abs=0.01) and row.trong_2s == pytest.approx(0.865, abs=0.01)
    assert row.spread_skill == pytest.approx(1.0, abs=0.02)
