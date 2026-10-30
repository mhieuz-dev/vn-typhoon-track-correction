from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from stormtrack import gfs
from stormtrack.gfs import FIELDS, fetch_fields, gfs_urls, parse_idx

FIX = Path(__file__).parent / "fixtures" / "gfs_0p50_f024.idx"


def test_gfs_urls_both_layouts():
    u = gfs_urls(pd.Timestamp("2024-10-01 00:00"), 24)
    assert u[0] == "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20241001/00/atmos/gfs.t00z.pgrb2.0p50.f024"
    assert u[1] == "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20241001/00/gfs.t00z.pgrb2.0p50.f024"


def test_fields_cover_steering_levels_and_humidity():
    assert len(FIELDS) == 16 and ("u", 850) in FIELDS and ("v", 200) in FIELDS and ("r", 500) in FIELDS


def test_parse_idx_ranges():
    lines = FIX.read_text().splitlines()
    recs = parse_idx(FIX.read_text())
    k = next(i for i, l in enumerate(lines) if ":UGRD:850 mb:" in l)
    name, a, b = recs[k]
    assert name == "UGRD:850 mb" and a == int(lines[k].split(":")[1])
    assert b == int(lines[k + 1].split(":")[1]) - 1
    assert recs[-1][2] is None


def test_fetch_fields_missing_returns_none(monkeypatch):
    class R:
        status_code = 404
        text = ""
        content = b""

    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: R())
    assert fetch_fields(pd.Timestamp("2024-10-01 00:00"), 24) is None


def test_box_wraps_dateline():
    # bão gần 180 độ: lưới GFS 0-359,5 nên 85-195 liền mạch, cột 195 phải lấy đúng kinh độ 195
    lat = np.arange(90, -90.5, -0.5)
    lon = np.arange(0, 360, 0.5)
    arr = np.broadcast_to(lon, (lat.size, lon.size))
    out, la, lo = gfs._crop(arr, lat, lon, (-5, 60, 85, 195))
    assert out.shape == (131, 221) and la[0] == 60 and la[-1] == -5
    assert lo[-1] == 195 and out[0, -1] == 195.0 and out[0, list(lo).index(180.0)] == 180.0


@pytest.mark.network
def test_fetch_fields_real():
    ds = fetch_fields(pd.Timestamp("2024-10-01 00:00"), 24)
    assert ds.u.shape == (7, 131, 221) and ds.r.shape == (2, 131, 221)
    assert float(ds.latitude[0]) == 60 and float(ds.longitude[-1]) == 195
    assert 0 <= float(ds.r.min()) and float(ds.r.max()) <= 105


def test_merge_adjacent_records_into_one_request():
    # mỗi yêu cầu đi AWS mất ~250 ms; u và v cùng mực nằm liền nhau trong file nên gộp một khoảng
    recs = parse_idx(FIX.read_text())
    groups = gfs._ranges(recs, ["UGRD:850 mb", "VGRD:850 mb"])
    assert len(groups) == 1
    (a, b, parts), = groups
    assert [p[0] for p in parts] == ["UGRD:850 mb", "VGRD:850 mb"] and parts[0][1] == 0 and b > a


def test_server_error_is_retryable_not_missing(monkeypatch):
    # review 29/10: một 503 SlowDown của S3 đang thành "missing" vĩnh viễn; phải báo lỗi để t0 được làm lại
    class R:
        status_code = 503
        text = ""
        content = b""

    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: R())
    with pytest.raises(requests.RequestException):
        fetch_fields(pd.Timestamp("2024-10-01 00:00"), 24)
