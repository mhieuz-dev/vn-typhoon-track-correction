"""Đọc best track IBTrACS và lấy các mốc khởi tạo dự báo."""
import pandas as pd

COLS = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON", "TRACK_TYPE", "USA_WIND",
        "TOKYO_GRADE", "TOKYO_WIND"]


def load_storms(csv_path, years, min_wind=34):
    """Mọi điểm best track của các bão WP có gió (USA hoặc JMA) đạt min_wind kt ít nhất một lần.
    Bỏ nhánh quỹ đạo thay thế (TRACK_TYPE chứa "spur"). Cột tc: điểm còn là xoáy thuận nhiệt đới
    (NATURE không phải ET/DS và cấp JMA khác 6); năm 2026 NATURE còn "NR" nên chỉ cấp JMA quyết định."""
    d = pd.read_csv(csv_path, skiprows=[1], usecols=COLS, low_memory=False)
    d = d[(d.BASIN == "WP") & d.SEASON.isin(list(years)) & ~d.TRACK_TYPE.str.contains("spur", na=False)].copy()
    for c in ["LAT", "LON", "USA_WIND", "TOKYO_WIND"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["wind"] = d[["USA_WIND", "TOKYO_WIND"]].max(axis=1)
    strong = d.groupby("SID").wind.transform("max") >= min_wind
    d = d[strong]
    return pd.DataFrame({
        "sid": d.SID, "season": d.SEASON, "name": d.NAME,
        "time": pd.to_datetime(d.ISO_TIME), "lat": d.LAT, "lon": d.LON, "wind": d.wind,
        "tc": ~d.NATURE.str.strip().isin(["ET", "DS"]) & (d.TOKYO_GRADE.astype(str).str.strip() != "6"),
    }).reset_index(drop=True)


def init_times(storms, min_wind=34):
    """Mốc 00/12 UTC mà bão đang đạt min_wind kt; tâm lúc đó là vị trí best track."""
    s = storms[storms.time.dt.hour.isin([0, 12]) & (storms.time.dt.minute == 0) & (storms.wind >= min_wind)]
    return s.rename(columns={"time": "t0", "lat": "lat0", "lon": "lon0"})[
        ["sid", "name", "t0", "lat0", "lon0"]].reset_index(drop=True)
