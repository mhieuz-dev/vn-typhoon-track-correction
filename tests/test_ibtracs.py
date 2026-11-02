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


def _csv_nhieu_luu_vuc(tmp_path):
    hdr = "SID,SEASON,BASIN,NAME,ISO_TIME,NATURE,LAT,LON,TRACK_TYPE,USA_WIND,TOKYO_GRADE,TOKYO_WIND\n"
    unit = ",Year, , , , ,degrees_north,degrees_east, ,kts, ,kts\n"
    rows = ["2024240N15300,2024,NA,ALFA,2024-08-28 00:00:00,TS,15,-60,main,50, , ",
            "2024240N15300,2024,NA,ALFA,2024-08-28 12:00:00,TS,16,-62,main,55, , ",
            "2024050S15150,2024,SP,BETA,2024-02-19 00:00:00,TS,-15,150,main,45, , ",
            "2024245N15120,2024,WP,GAMMA,2024-09-01 00:00:00,TS,15,118,main,40,3,40"]
    p = tmp_path / "all.csv"
    p.write_text(hdr + unit + "\n".join(rows) + "\n")
    return p


def test_load_storms_doc_ma_NA_khong_thanh_nan(tmp_path):
    s = load_storms(_csv_nhieu_luu_vuc(tmp_path), [2024], basins=("NA", "SP", "WP"))
    assert s.groupby("basin").sid.nunique().to_dict() == {"NA": 1, "SP": 1, "WP": 1}
    assert (load_storms(_csv_nhieu_luu_vuc(tmp_path), [2024]).basin == "WP").all()


def test_lat_guong_chi_ban_cau_nam_va_hai_lan_nhu_cu(tmp_path):
    from stormtrack.ibtracs import lat_guong
    s = load_storms(_csv_nhieu_luu_vuc(tmp_path), [2024], basins=("NA", "SP", "WP"))
    g = lat_guong(s)
    assert g.loc[g.basin == "SP", "lat"].tolist() == [15.0] and g[g.basin == "SP"].nam.all()
    assert g.loc[g.basin != "SP", "lat"].tolist() == s.loc[s.basin != "SP", "lat"].tolist() and not g[g.basin != "SP"].nam.any()
    assert lat_guong(g.drop(columns="nam")).lat.tolist() == s.lat.tolist()


def test_wp_tu_all_csv_trung_wp_csv():
    root = Path(__file__).resolve().parents[1] / "du_lieu" / "ibtracs"
    if not (root / "all.csv").exists():
        import pytest
        pytest.skip("chưa tải all.csv")
    a = load_storms(root / "wp.csv", range(2021, 2026))
    b = load_storms(root / "all.csv", range(2021, 2026))
    assert set(a.sid) == set(b.sid) and len(a) == len(b)


def test_cap_jma_6_van_bi_loai_khi_cot_co_o_trong(tmp_path):
    """Hồi quy 03/11: đọc số làm TOKYO_GRADE thành float ("6.0" khác "6") nên điểm ngoại nhiệt đới thành tc."""
    p = _csv_nhieu_luu_vuc(tmp_path)
    p.write_text(p.read_text() + "2024245N15120,2024,WP,GAMMA,2024-09-02 00:00:00,TS,25,125,main,40,6,40\n")
    s = load_storms(p, [2024], basins=("NA", "SP", "WP")).set_index(["sid", "time"])
    assert not s.loc[("2024245N15120", pd.Timestamp("2024-09-02 00:00")), "tc"]
    assert s.loc[("2024245N15120", pd.Timestamp("2024-09-01 00:00")), "tc"]
