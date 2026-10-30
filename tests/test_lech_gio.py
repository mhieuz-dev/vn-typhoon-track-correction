import numpy as np
import pandas as pd
import pytest

from stormtrack.lech_gio import lech_gio, motion

T0 = pd.Timestamp("2024-09-04 00:00")


def _tracks(lats, lons):
    return pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": 6 * np.arange(len(lats)),
                         "lat": lats, "lon": lons})


def test_motion_east_at_equator():
    m = motion(_tracks([0.0, 0.0, 0.0], [120.0, 120.5, 121.0])).set_index("lead_h")
    assert np.isnan(m.loc[0, "mv_u"])
    assert m.loc[12, "mv_u"] == pytest.approx(6371.0 * np.pi / 180 * 1000 / 43200, abs=1e-3)
    assert m.loc[12, "mv_v"] == pytest.approx(0, abs=1e-9)


def test_lech_gio_angle_positive_when_right_of_steering():
    # bão đi về nam trong khi dòng dẫn hướng đông: lệch phải 90 độ
    m = motion(_tracks([10.0, 9.5, 9.0], [130.0, 130.0, 130.0]))
    env = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [12], "steer_u": [5.0], "steer_v": [0.0]})
    r = lech_gio(m, env).set_index("lead_h").loc[12]
    assert r.goc_deg == pytest.approx(90, abs=1e-6)
    assert r.dv_u == pytest.approx(-5.0, abs=1e-6) and r.dv_v < 0


def test_nan_position_gives_nan():
    m = motion(_tracks([10.0, 10.0, np.nan], [130.0, 129.0, np.nan]))
    env = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [12], "steer_u": [5.0], "steer_v": [0.0]})
    r = lech_gio(m, env).set_index("lead_h").loc[12]
    assert np.isnan(r.mv_u) and np.isnan(r.dv_u) and np.isnan(r.goc_deg)


def test_angle_nan_when_storm_or_steering_nearly_still():
    # review 29/10: arctan2(0, 0) = 0 nên bão AI đứng yên (226/12.939 dòng thật) cho góc giả = -hướng dòng dẫn
    m = motion(_tracks([10.0, 10.0, 10.0], [130.0, 130.0, 130.0]))
    env = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [12], "steer_u": [3.0], "steer_v": [3.0]})
    assert np.isnan(lech_gio(m, env).set_index("lead_h").loc[12, "goc_deg"])


def test_motion_uses_12h_window_to_cut_grid_snapping_noise():
    # vị trí AI rơi đúng lưới 0,25 độ: sai số làm tròn ~0,5 m/s mỗi thành phần trên 6 h, ngang vận tốc bão chậm
    m = motion(_tracks([0.0, 0.0, 0.0], [120.0, 120.25, 121.0])).set_index("lead_h")
    assert np.isnan(m.loc[6, "mv_u"])
    assert m.loc[12, "mv_u"] == pytest.approx(6371.0 * np.pi / 180 * 1000 / 43200, abs=1e-3)
