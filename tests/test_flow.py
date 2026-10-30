import numpy as np
import pytest
import xarray as xr

from stormtrack.flow import WEIGHTS, patch, shear, steering, venti2
from stormtrack.geo import _east_north_km
from stormtrack.gfs import FIELDS, LEVELS, LEVELS_R

LAT = np.arange(60, -5.25, -0.5)
LON = np.arange(85, 195.25, 0.5)
GLAT, GLON = np.meshgrid(LAT, LON, indexing="ij")
C = (20.0, 130.0)


def _ds(u_lev, v_lev):
    """u_lev, v_lev: dict mực -> mảng 2D (hoặc số)."""
    shp = GLAT.shape
    u = np.stack([np.broadcast_to(u_lev.get(p, 0.0), shp) for p in LEVELS]).astype("float64")
    v = np.stack([np.broadcast_to(v_lev.get(p, 0.0), shp) for p in LEVELS]).astype("float64")
    r = np.full((len(LEVELS_R), *shp), 70.0)
    return xr.Dataset({"u": (("level", "latitude", "longitude"), u), "v": (("level", "latitude", "longitude"), v),
                       "r": (("level_r", "latitude", "longitude"), r)},
                      coords={"level": list(LEVELS), "level_r": list(LEVELS_R), "latitude": LAT, "longitude": LON})


def _vortex(vmax=30.0, rm_deg=1.0):
    """Xoáy thuận đối xứng (ngược chiều kim đồng hồ) quanh C, profile Vt = vmax (r/rm) exp(1 - r/rm)."""
    x, y = _east_north_km(C[0], C[1], GLAT, GLON)
    r = np.hypot(x, y) / 111.195
    vt = vmax * (r / rm_deg) * np.exp(1 - r / rm_deg)
    with np.errstate(invalid="ignore", divide="ignore"):
        ex, ey = np.where(r > 0, x / (r * 111.195), 0), np.where(r > 0, y / (r * 111.195), 0)
    return -vt * ey, vt * ex


def test_weights_follow_global_constraints():
    assert WEIGHTS == pytest.approx({850: 75 / 550, 700: 125 / 550, 600: 100 / 550, 500: 100 / 550,
                                     400: 100 / 550, 300: 50 / 550})


def test_steering_uniform_flow():
    ds = _ds({p: 5.0 for p in LEVELS}, {p: -3.0 for p in LEVELS})
    assert steering(ds, *C) == pytest.approx((5.0, -3.0), abs=1e-6)


def test_steering_ignores_symmetric_vortex():
    vu, vv = _vortex()
    ds = _ds({p: 5.0 + vu for p in LEVELS}, {p: -3.0 + vv for p in LEVELS})
    assert steering(ds, *C) == pytest.approx((5.0, -3.0), abs=0.2)


def test_steering_pressure_weights():
    ds = _ds({850: 1.0}, {})
    assert steering(ds, *C)[0] == pytest.approx(75 / 550, abs=1e-6)


def test_venti2_picks_wavenumber_one():
    vu, vv = _vortex()
    ds = _ds({p: 2.0 + vu for p in LEVELS}, {p: 1.0 + vv for p in LEVELS})
    assert venti2(ds, *C) == pytest.approx((2.0, 1.0), abs=0.2)
    pure = _ds({p: vu for p in LEVELS}, {p: vv for p in LEVELS})
    assert venti2(pure, *C) == pytest.approx((0.0, 0.0), abs=0.2)


def test_shear_200_minus_850():
    ds = _ds({200: 12.0, 850: 2.0}, {200: -4.0, 850: 1.0})
    assert shear(ds, *C) == pytest.approx((10.0, -5.0), abs=1e-6)


def test_nan_position_returns_nan():
    ds = _ds({p: 1.0 for p in LEVELS}, {})
    for f in (steering, venti2, shear):
        assert np.isnan(f(ds, np.nan, 130.0)).all()
    assert np.isnan(patch(ds, 20.0, np.nan)).all()


def test_patch_shape_and_order():
    ds = _ds({p: float(p) for p in LEVELS}, {p: -float(p) for p in LEVELS})
    a = patch(ds, *C)
    assert a.shape == (len(FIELDS), 21, 21) and a.dtype == np.float32
    assert a[FIELDS.index(("u", 500)), 10, 10] == 500 and a[FIELDS.index(("v", 200)), 0, 0] == -200
    assert a[FIELDS.index(("r", 700)), 10, 10] == 70


def test_near_box_edge_returns_nan_not_error():
    # vị trí dự báo có thể chạy lên 58N: vòng 5 độ ra ngoài ô cắt GFS (tới 60N) thì trả NaN, không lỗi chỉ số
    ds = _ds({p: 5.0 for p in LEVELS}, {p: -3.0 for p in LEVELS})
    assert np.isnan(venti2(ds, 58.0, 130.0)).all()
    # vành dòng dẫn bị cắt mất một phần cũng làm lệch trung bình, nên cũng phải NaN
    assert np.isnan(steering(ds, 58.0, 130.0)).all() and np.isnan(shear(ds, 58.0, 130.0)).all()
    assert np.isnan(venti2(ds, 20.0, 191.0)).all()


def test_lat_exactly_on_box_edge_ring_no_index_error():
    # minor 1: vòng 5 độ chạm đúng mép -5 thì nội suy đọc hàng 131 (ngoài mảng)
    ds = _ds({p: 5.0 for p in LEVELS}, {p: -3.0 for p in LEVELS})
    assert np.isnan(venti2(ds, 0.0, 130.0)).all()


def test_negative_longitude_equals_east_longitude():
    # minor 6: -178 là 182E, nằm trong ô 85-195
    ds = _ds({p: 5.0 for p in LEVELS}, {p: -3.0 for p in LEVELS})
    assert steering(ds, 20.0, -178.0) == pytest.approx(steering(ds, 20.0, 182.0))
    assert venti2(ds, 20.0, -178.0) == pytest.approx(venti2(ds, 20.0, 182.0))


def test_venti2_equals_radius_weighted_disc_mean():
    # minor 4 (kết luận khoa học, ghim lại): trung bình trọn vòng tròn triệt tiêu mọi sóng khác sóng 1, nên Venti2
    # không trừ vận tốc bão bằng đúng trung bình (u, v) trên đĩa có trọng số bán kính; không phải tín hiệu độc lập
    rng = np.random.default_rng(0)
    ds = _ds({p: rng.normal(size=GLAT.shape) for p in LEVELS}, {p: rng.normal(size=GLAT.shape) for p in LEVELS})
    from stormtrack.flow import disc_mean
    assert venti2(ds, *C) == pytest.approx(disc_mean(ds, *C), abs=1e-9)
