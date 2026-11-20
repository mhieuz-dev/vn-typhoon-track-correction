import numpy as np
import pandas as pd
import pytest

from stormtrack.himawari import AREA, candidates, window, crop_bt, sat_for, segments_for_box, slot_urls, slots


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


def test_candidates_try_other_satellite_before_older_slot():
    # 10-11/2025 kho Himawari-9 trống nhưng Himawari-8 có (đo 30/10/2026): thử vệ tinh kia trước khung cũ hơn
    c = candidates(pd.Timestamp("2025-11-05 12:00"))
    assert c == [(pd.Timestamp("2025-11-05 11:50"), "noaa-himawari9"), (pd.Timestamp("2025-11-05 11:50"), "noaa-himawari8"),
                 (pd.Timestamp("2025-11-05 11:40"), "noaa-himawari9"), (pd.Timestamp("2025-11-05 11:40"), "noaa-himawari8")]


def test_slot_url_for_named_satellite():
    u = slot_urls(pd.Timestamp("2025-11-05 11:50"), [3], sat="noaa-himawari8")
    assert u == ["https://noaa-himawari8.s3.amazonaws.com/AHI-L1b-FLDK/2025/11/05/1150/"
                 "HS_H08_20251105_1150_B13_FLDK_R20_S0310.DAT.bz2"]


@pytest.mark.parametrize("lat0,lon0", [(21.0, 106.0), (42.7, 163.2), (25.0, 179.3), (15.0, 115.0)])
def test_window_contains_whole_box(lat0, lon0):
    # review dữ liệu 30/10: cột chỉ tính ở vĩ độ tâm làm 63 ô (bão gần Việt Nam, vĩ độ cao phía đông) trống 1-7 %
    r0, r1, c0, c1 = window(lat0, lon0)
    edge = np.linspace(-5.12, 5.12, 41)
    for a in edge:
        for b in (-5.12, 5.12):
            for la, lo in ((lat0 + a, lon0 + b), (lat0 + b, lon0 + a)):
                col, row = AREA.get_array_indices_from_lonlat(((lo + 180) % 360) - 180, la)
                assert r0 <= int(row) < r1 and c0 <= int(col) < c1


def _load_script():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts" / "tai_himawari.py"
    spec = importlib.util.spec_from_file_location("tai_himawari", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tiny_segment_counts_as_missing(tmp_path):
    # khung 2024-11-10 23:50 trên AWS chỉ 18-26 KB mỗi đoạn (bình thường 1-3 MB): quét hỏng, phải thử khung khác
    import bz2

    class R:
        status_code = 200
        content = bz2.compress(b"x" * 10)

    class S:
        def get(self, url, timeout=None):
            return R()

    assert _load_script()._download(pd.Timestamp("2024-11-10 23:50"), [3], tmp_path, S(), "noaa-himawari9") is None


def test_server_error_on_segment_is_retryable(tmp_path):
    import requests

    class R:
        status_code = 503
        content = b""

    class S:
        def get(self, url, timeout=None):
            return R()

    with pytest.raises(requests.RequestException):
        _load_script()._download(pd.Timestamp("2024-11-10 23:50"), [3], tmp_path, S(), "noaa-himawari9")


def test_himawari_job_returns_none_on_unexpected_error(monkeypatch, tmp_path):
    mod = _load_script()

    def boom(*a, **k):
        raise ValueError("bz2 hỏng")

    monkeypatch.setattr(mod, "_download", boom)
    t0 = pd.Timestamp("2024-09-04 00:00")
    assert mod.job(t0, [("S1", 18.0, 120.0)], tmp_path) == (t0, None)


def test_window_none_when_storm_off_disk():
    # minor 2: bão nằm hẳn ngoài đĩa thì không có điểm nào, min([]) làm sập cả t0
    assert window(20.0, 300.0) is None


def test_khung_label_always_has_satellite():
    # minor 8: log cũ ghi khung 12 ký tự (không có vệ tinh), log mới 13 ký tự
    from stormtrack.himawari import khung_label
    assert khung_label(pd.Timestamp("2024-09-03 23:50"), "noaa-himawari9") == "2024090323509"
    assert khung_label("202109031750") == "2021090317508"


def test_per_storm_fallback_when_union_segment_missing(monkeypatch, tmp_path):
    # minor 10: tải chung các đoạn cho mọi bão; thiếu một đoạn chỉ bão cần đoạn đó mất khung
    mod = _load_script()
    monkeypatch.setattr(mod, "segments_for_box", lambda la, lo: [3, 4] if la < 20 else [4, 5])
    monkeypatch.setattr(mod, "_download", lambda t, segs, tmp, s, sat: None if 5 in segs else ["f"])
    monkeypatch.setattr(mod, "_crops", lambda paths, storms: {sid: np.zeros((256, 256), "float16") for sid, _, _ in storms})
    t0 = pd.Timestamp("2024-09-04 00:00")
    _, res = mod.job(t0, [("A", 15.0, 120.0), ("B", 25.0, 120.0)], tmp_path)
    assert res["A"][1] == ["2024090317509", "2024090320509", "2024090323509"] and res["B"][1] == [""] * 3


def test_url_mot_file_ca_dia_truoc_2020():
    """Kho AWS 2018-2019 lưu cả đĩa B13 thành một file S0101 thay vì 10 đoạn S0110..S1010 (kiểm 03/11/2026)."""
    from stormtrack.himawari import slot_url_mot_file
    t = pd.Timestamp("2018-01-02 23:50")
    assert slot_url_mot_file(t, "noaa-himawari8") == ("https://noaa-himawari8.s3.amazonaws.com/AHI-L1b-FLDK/2018/01/02/2350/"
                                                      "HS_H08_20180102_2350_B13_FLDK_R20_S0101.DAT.bz2")
