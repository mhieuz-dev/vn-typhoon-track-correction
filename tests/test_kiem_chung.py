import numpy as np
import pandas as pd
import pytest

from stormtrack.kiem_chung import bang_so_sanh, ghep, goc_lech, sai_huong

T0 = pd.Timestamp("2024-09-04 00:00")


def _pair(pu, pv, gu, gv, lead=72, lat=20.0, lon=115.0):
    p = pd.DataFrame({"sid": ["S1"], "t0": [T0], "lead_h": [lead], "lat": [lat], "lon": [lon],
                      "steer_u": [pu], "steer_v": [pv], "trang_thai": ["ok"]})
    g = pd.DataFrame({"sid": ["S1"], "t0": [T0], "lead_h": [lead], "model": ["PANG_v100"], "lat": [lat], "lon": [lon],
                      "steer_u": [gu], "steer_v": [gv], "trang_thai": ["ok"]})
    return p, g


def test_goc_lech_signed_and_nan_when_slow():
    assert goc_lech(0.0, -5.0, 5.0, 0.0) == pytest.approx(90)    # đi nam, so với hướng đông: lệch phải
    assert np.isnan(goc_lech(0.2, 0.1, 5.0, 0.0))


def test_ghep_requires_same_position():
    # so sánh chỉ có nghĩa khi hai dòng dẫn tính ở đúng một vị trí dự báo của Pangu
    p, g = _pair(5, 0, 5, 0)
    assert len(ghep(p, g)) == 1
    with pytest.raises(ValueError):
        ghep(p, g.assign(lat=21.0))


def test_bang_so_sanh_identical_and_rotated():
    p, g = _pair(5, 0, 5, 0)
    p2, g2 = _pair(5, 0, 0, 5, lead=120)
    df = ghep(pd.concat([p, p2]), pd.concat([g, g2]))
    mv = pd.DataFrame({"sid": "S1", "t0": T0, "lead_h": [72, 120], "mv_u": [5.0, 5.0], "mv_v": [0.0, 0.0]})
    t = bang_so_sanh(df, mv).set_index("lead_h")
    assert t.loc[72, "lech_vec_tv"] == pytest.approx(0) and t.loc[72, "mae_huong_pg"] == pytest.approx(0)
    assert t.loc[120, "mae_huong_pg"] == pytest.approx(90)
    assert t.loc[120, "mae_huong_mv_pangu"] == pytest.approx(0) and t.loc[120, "mae_huong_mv_gfs"] == pytest.approx(90)


def test_sai_huong_paired_only():
    # so hai dòng dẫn phải trên đúng cùng các ca: ca dòng dẫn GFS quá yếu (không có hướng) bị bỏ ở cả hai
    p, g = _pair(5, 0, 0, 5)
    p2, g2 = _pair(5, 0, 0.3, 0.2, lead=120)
    df = ghep(pd.concat([p, p2]), pd.concat([g, g2]))
    mv = pd.DataFrame({"sid": "S1", "t0": T0, "lead_h": [72, 120], "mv_u": [5.0, 5.0], "mv_v": [0.0, 0.0]})
    e = sai_huong(df, mv)
    assert set(e.lead_h) == {72}
    assert e.set_index("model").err_km.to_dict() == {"pangu": pytest.approx(0), "gfs": pytest.approx(90)}


def test_bang_so_sanh_mv_mae_on_paired_cases():
    p, g = _pair(5, 0, 0, 5)
    p2, g2 = _pair(0, 5, 0.3, 0.2)
    df = ghep(pd.concat([p, p2.assign(sid="S2")]), pd.concat([g, g2.assign(sid="S2")]))
    mv = pd.DataFrame({"sid": ["S1", "S2"], "t0": T0, "lead_h": 72, "mv_u": [0.0, 0.0], "mv_v": [5.0, 5.0]})
    t = bang_so_sanh(df, mv).set_index("lead_h")
    # S2 không có hướng GFS nên bị bỏ ở cả hai; nếu giữ cho Pangu thì MAE Pangu là 45 thay vì 90
    assert t.loc[72, "n_mv"] == 1
    assert t.loc[72, "mae_huong_mv_pangu"] == pytest.approx(90) and t.loc[72, "mae_huong_mv_gfs"] == pytest.approx(0)
