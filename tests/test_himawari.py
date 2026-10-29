import numpy as np
import pandas as pd
import pytest

from stormtrack.himawari import AREA, crop_bt, sat_for, segments_for_box, slot_urls, slots


def test_sat_switch_date():
    assert sat_for(pd.Timestamp("2022-12-12 23:50")) == "noaa-himawari8"
    assert sat_for(pd.Timestamp("2022-12-13 00:00")) == "noaa-himawari9"


def test_slot_url_format():
    u = slot_urls(pd.Timestamp("2024-09-04 00:00"), [4])
    assert u == ["https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/2024/09/04/0000/"
                 "HS_H09_20240904_0000_B13_FLDK_R20_S0410.DAT.bz2"]


def test_slot_never_after_t0():
    # ảnh phải quét xong trước t0: khung bắt đầu t0 - 10 phút, dự phòng t0 - 20 phút
    assert slots(pd.Timestamp("2024-09-04 00:00")) == [pd.Timestamp("2024-09-03 23:50"), pd.Timestamp("2024-09-03 23:40")]


@pytest.mark.parametrize("lat0,lon0", [(15.0, 115.0), (30.0, 140.0), (5.0, 160.0)])
def test_segments_cover_box(lat0, lon0):
    segs = segments_for_box(lat0, lon0)
    assert segs == list(range(segs[0], segs[-1] + 1))
    for dla, dlo in [(5.12, -5.12), (5.12, 5.12), (-5.12, -5.12), (-5.12, 5.12), (0, 0)]:
        col, row = AREA.get_array_indices_from_lonlat(lon0 + dlo, lat0 + dla)
        assert int(row) // 550 + 1 in segs


def test_crop_bt_synthetic():
    la = np.arange(40, -0.01, -0.02)
    lo = np.arange(100, 140.01, 0.02)
    lons, lats = np.meshgrid(lo, la)
    out = crop_bt(lats.astype("float32"), lons, lats, 20.0, 120.0)
    assert out.shape == (256, 256) and out.dtype == np.float16
    assert out[0, 0] == pytest.approx(20 + 5.12 - 0.02, abs=0.03) and out[-1, 0] == pytest.approx(20 - 5.12 + 0.02, abs=0.03)


def test_crop_bt_outside_source_is_nan():
    la = np.arange(40, -0.01, -0.02)
    lo = np.arange(100, 140.01, 0.02)
    lons, lats = np.meshgrid(lo, la)
    out = crop_bt(lats.astype("float32"), lons, lats, 20.0, 139.0)
    assert np.isnan(out[:, -1].astype(float)).all() and np.isfinite(out[:, 0].astype(float)).all()
