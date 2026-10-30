import numpy as np
import pytest

from stormtrack.geo import _east_north_km, along_cross_km, dich_km, great_circle_km, trung_binh_vi_tri, wrap_lon


def test_one_degree_on_equator():
    assert great_circle_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.01)


def test_dateline_wrap():
    assert great_circle_km(10, 179.5, 10, -179.5) == pytest.approx(great_circle_km(10, 0, 10, 1))
    assert great_circle_km(10, 359.5, 10, 0.5) == pytest.approx(great_circle_km(10, 0, 10, 1))


def test_wrap_lon():
    np.testing.assert_allclose(wrap_lon(np.array([-179.5, 0, 360.25])), [180.5, 0, 0.25])


def test_cross_track_right_of_northward_motion():
    # bão thật đi bắc từ (15,110) tới (16,110); dự báo lệch đông 1 độ -> lệch phải
    along, cross = along_cross_km(15, 110, 16, 110, 16, 111)
    assert cross > 100 and abs(along) < 5


def test_along_track_fast():
    along, cross = along_cross_km(15, 110, 16, 110, 17, 110)
    assert along == pytest.approx(111.19, rel=0.01) and abs(cross) < 1


def test_dich_km_roundtrip():
    lat, lon = dich_km(20.0, 115.0, 300.0, -200.0)
    de, dn = _east_north_km(20.0, 115.0, lat, lon)
    assert float(de) == pytest.approx(300, abs=0.5) and float(dn) == pytest.approx(-200, abs=0.5)


def test_dich_km_dateline():
    lat, lon = dich_km(30.0, 179.5, 200.0, 0.0)
    assert float(lon) == pytest.approx(179.5 + 200 / (111.195 * np.cos(np.radians(30))), abs=1e-3)
    assert 181 < float(lon) < 182


def test_trung_binh_vi_tri_dateline():
    lat, lon = trung_binh_vi_tri([20.0, 20.0, np.nan], [179.0, -179.0, np.nan])
    assert lat == pytest.approx(20, abs=0.01) and lon == pytest.approx(180, abs=1e-6)
