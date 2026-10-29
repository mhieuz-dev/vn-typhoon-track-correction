import numpy as np
import pandas as pd
import pytest

from stormtrack.lech_gio import lech_gio, motion

T0 = pd.Timestamp("2024-09-04 00:00")


def _tracks(lats, lons):
    return pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": 6 * np.arange(len(lats)),
                         "lat": lats, "lon": lons})


def test_motion_east_at_equator():
    m = motion(_tracks([0.0, 0.0], [120.0, 121.0])).set_index("lead_h")
    assert np.isnan(m.loc[0, "mv_u"])
    assert m.loc[6, "mv_u"] == pytest.approx(6371.0 * np.pi / 180 * 1000 / 21600, abs=1e-3)
    assert m.loc[6, "mv_v"] == pytest.approx(0, abs=1e-9)


def test_lech_gio_angle_positive_when_right_of_steering():
    # bão đi về nam trong khi dòng dẫn hướng đông: lệch phải 90 độ
    m = motion(_tracks([10.0, 9.0], [130.0, 130.0]))
    env = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [6], "steer_u": [5.0], "steer_v": [0.0]})
    r = lech_gio(m, env).set_index("lead_h").loc[6]
    assert r.goc_deg == pytest.approx(90, abs=1e-6)
    assert r.dv_u == pytest.approx(-5.0, abs=1e-6) and r.dv_v < 0


def test_nan_position_gives_nan():
    m = motion(_tracks([10.0, np.nan], [130.0, np.nan]))
    env = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [6], "steer_u": [5.0], "steer_v": [0.0]})
    r = lech_gio(m, env).set_index("lead_h").loc[6]
    assert np.isnan(r.mv_u) and np.isnan(r.dv_u) and np.isnan(r.goc_deg)
