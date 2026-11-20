import pandas as pd
import pytest

from stormtrack.mo_rong import GFS_TU, LUU_VUC, mau_tang, viec
from stormtrack.mo_rong import ROOT

ALL = ROOT / "du_lieu" / "ibtracs" / "all.csv"
can_all = pytest.mark.skipif(not ALL.exists(), reason="chưa tải all.csv")


def test_viec_chon_nguon_theo_moc_gfs():
    m = pd.DataFrame({"basin": ["NA", "NA", "SP"], "t0": [GFS_TU - pd.Timedelta(hours=12), GFS_TU, GFS_TU],
                      "sid": ["a", "a", "b"]})
    assert sorted(viec(m)) == sorted([("PANG_ERA5", "NA", GFS_TU - pd.Timedelta(hours=12)), ("PANG_v100", "NA", GFS_TU),
                                      ("FOUR_v200", "NA", GFS_TU), ("PANG_v100", "SP", GFS_TU), ("FOUR_v200", "SP", GFS_TU)])


@can_all
def test_tang_dung_luu_vuc_nam_va_lat_guong():
    d1, d2 = mau_tang("D1"), mau_tang("D2")
    assert set(d1.basin) == set(LUU_VUC) - {"WP"} and d1.t0.dt.year.between(2021, 2025).all()
    assert set(d2.basin) == set(LUU_VUC) and d2.t0.dt.year.between(2018, 2020).all()
    for d in (d1, d2):
        assert (d.lat0 > 0).all(), "bán cầu Nam phải đã lật gương"
        assert not d.duplicated(["sid", "t0"]).any() and not (d.t0.dt.year >= 2026).any()
