from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.ibtracs import init_times, load_storms
from stormtrack.regions import in_scs, near_vn

FIX = Path(__file__).parent / "fixtures" / "ibtracs_mini.csv"


def test_load_storms_filters_weak():
    s = load_storms(FIX, range(2024, 2025))
    assert set(s.sid) == {"2024245N15120", "2024250N20140"}
    assert s.wind.max() == 60


def test_init_times_only_00_12():
    t = init_times(load_storms(FIX, range(2024, 2025)))
    assert set(t.t0.dt.hour) <= {0, 12}
    assert len(t) == 3
    scs = t[t.sid == "2024245N15120"].sort_values("t0")
    assert (scs.lat0.tolist(), scs.lon0.tolist()) == ([15, 16], [118, 115])


def test_in_scs_box():
    assert in_scs(15, 110) and not in_scs(15, 130)
    np.testing.assert_array_equal(in_scs(np.array([5, 24]), np.array([110, 110])), [True, False])


def test_near_vn_box():
    assert near_vn(21, 107) and not near_vn(21, 115)


def test_load_storms_drops_spur_tracks():
    # IBTrACS có nhánh quỹ đạo thay thế (TRACK_TYPE chứa "spur"), không phải bão riêng
    assert "2024251N22150" not in set(load_storms(FIX, range(2024, 2025)).sid)


def test_load_storms_flags_tropical_stage():
    # điểm kiểm tra chỉ tính khi hệ thống còn là xoáy thuận nhiệt đới: bỏ NATURE ET/DS và cấp JMA 6
    s = load_storms(FIX, range(2024, 2025)).set_index(["sid", "time"])
    assert not s.loc[("2024250N20140", pd.Timestamp("2024-09-07 18:00")), "tc"]
    assert s.loc[("2024250N20140", pd.Timestamp("2024-09-07 12:00")), "tc"]
    assert s.drop(index="2024250N20140", level="sid").tc.all()
