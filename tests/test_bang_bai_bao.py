import importlib.util
from pathlib import Path

import pandas as pd


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "bang_bai_bao.py"
    spec = importlib.util.spec_from_file_location("bang_bai_bao", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_theo_mua_lay_mua_tu_sid_va_trung_binh_theo_mo_hinh():
    bb = _load()
    t = pd.Timestamp("2021-12-31 12:00")
    e = pd.DataFrame({"model": ["A", "B", "A", "B", "A"],
                      "sid": ["2021360N05140", "2021360N05140", "2022180N10130", "2022180N10130", "2022180N10130"],
                      "t0": [t, t, t, t, t], "lead_h": [24, 24, 24, 24, 48], "err_km": [10.0, 30.0, 20.0, 50.0, 7.0]})
    s = bb.theo_mua(e)
    # bão 2021 kéo qua giao thừa vẫn thuộc mùa 2021 (SID), không theo năm của t0
    a24 = s[(s.model == "A") & (s.lead_h == 24)].set_index("season")
    assert a24.loc[2021, "mean_km"] == 10.0 and a24.loc[2022, "mean_km"] == 20.0
    assert a24.loc[2022, "n"] == 1 and set(s.season) == {2021, 2022}


def test_bang_jma_du_nam_va_hang():
    bb = _load()
    assert sorted(bb.JMA_CHINH_THUC) == [2021, 2022, 2023, 2024]
    assert all(len(v) == 5 for v in bb.JMA_CHINH_THUC.values())
    assert bb.JMA_CHINH_THUC[2023] == (61, 110, 165, 249, 356)


def _load_ve():
    p = Path(__file__).resolve().parents[1] / "scripts" / "ve_hinh_bai_bao.py"
    spec = importlib.util.spec_from_file_location("ve_hinh_bai_bao", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_y_nghia_can_ca_hai_don_vi():
    vh = _load_ve()
    ps = pd.Series([0.01, 0.01, 0.20, 0.05])
    pn = pd.Series([0.02, 0.30, 0.01, 0.01])
    assert vh.co_y_nghia(ps, pn).tolist() == [True, False, False, False]
