"""Ghi và đọc log/kết quả CSV theo từng t0 để chạy lại được, với định dạng thời gian cố định."""
from pathlib import Path

import pandas as pd

DATE_FMT = "%Y-%m-%d %H:%M:%S"


def append_csv(path, df):
    """Nối df vào CSV; luôn ghi đủ giờ (pandas tự bỏ giờ khi mọi dòng là 00:00, làm lẫn định dạng khi đọc lại)."""
    path = Path(path)
    df.to_csv(path, mode="a", header=not path.exists(), index=False, date_format=DATE_FMT)


def read_csv_t0(path):
    """Đọc CSV có cột t0, chấp nhận cả dòng cũ chỉ ghi ngày."""
    d = pd.read_csv(path)
    d["t0"] = pd.to_datetime(d.t0, format="mixed")
    return d


def done_t0(path):
    path = Path(path)
    return set(read_csv_t0(path).t0) if path.exists() else set()


def repair(data_path, log_path):
    """Sửa file dữ liệu sau khi tiến trình bị tắt giữa chừng: chỉ giữ dòng có t0 đã vào log (dữ liệu ghi trước log),
    bỏ dòng trùng và dòng cụt."""
    data_path = Path(data_path)
    if not data_path.exists():
        return
    d = pd.read_csv(data_path, engine="python", on_bad_lines="skip")
    d["t0"] = pd.to_datetime(d.t0, format="mixed", errors="coerce")
    d = d[d.t0.isin(done_t0(log_path))].drop_duplicates(keep="last")
    d.to_csv(data_path, index=False, date_format=DATE_FMT)
