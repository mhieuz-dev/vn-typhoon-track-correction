import pandas as pd

from stormtrack.nhat_ky import append_csv, done_t0


def test_done_t0_reads_back_midnight_and_noon(tmp_path):
    # pandas ghi t0 00 giờ thành "2021-02-19" còn 12 giờ có giờ; đọc lại lẫn định dạng làm mất hết t0 đã xong
    p = tmp_path / "log.csv"
    append_csv(p, pd.DataFrame({"t0": [pd.Timestamp("2021-02-19 00:00")], "n": [1]}))
    append_csv(p, pd.DataFrame({"t0": [pd.Timestamp("2021-02-19 12:00")], "n": [1]}))
    assert done_t0(p) == {pd.Timestamp("2021-02-19 00:00"), pd.Timestamp("2021-02-19 12:00")}
    assert pd.Timestamp("2021-02-19 00:00") in done_t0(p)


def test_done_t0_missing_file_is_empty(tmp_path):
    assert done_t0(tmp_path / "khong_co.csv") == set()
