"""Đọc best track IBTrACS và lấy các mốc khởi tạo dự báo."""
import pandas as pd

COLS = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON", "TRACK_TYPE", "USA_WIND",
        "TOKYO_GRADE", "TOKYO_WIND"]


BAN_CAU_NAM = ("SI", "SP")


def load_storms(csv_path, years, min_wind=34, basins=("WP",)):
    """Mọi điểm best track của các bão thuộc basins (mặc định WP) có gió (USA hoặc JMA) đạt min_wind kt ít nhất một lần.
    Bỏ nhánh quỹ đạo thay thế (TRACK_TYPE chứa "spur"). Cột tc: điểm còn là xoáy thuận nhiệt đới
    (NATURE không phải ET/DS và cấp JMA khác 6); năm 2026 NATURE còn "NR" nên chỉ cấp JMA quyết định."""
    # mã lưu vực Bắc Đại Tây Dương là "NA": để mặc định pandas đọc thành NaN và lặng lẽ bỏ cả lưu vực
    d = pd.read_csv(csv_path, skiprows=[1], usecols=COLS, dtype=str, keep_default_na=False)
    d["SEASON"] = d.SEASON.astype(int)
    d = d[d.BASIN.isin(list(basins)) & d.SEASON.isin(list(years)) & ~d.TRACK_TYPE.str.contains("spur", na=False)].copy()
    for c in ["LAT", "LON", "USA_WIND", "TOKYO_WIND"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["wind"] = d[["USA_WIND", "TOKYO_WIND"]].max(axis=1)
    strong = d.groupby("SID").wind.transform("max") >= min_wind
    d = d[strong]
    return pd.DataFrame({
        "sid": d.SID, "season": d.SEASON, "basin": d.BASIN, "name": d.NAME,
        "time": pd.to_datetime(d.ISO_TIME), "lat": d.LAT, "lon": d.LON, "wind": d.wind,
        "tc": ~d.NATURE.str.strip().isin(["ET", "DS"]) & (d.TOKYO_GRADE.astype(str).str.strip() != "6"),
    }).reset_index(drop=True)


def lat_guong(storms):
    """Bán cầu Nam lật gương sang quy ước bán cầu Bắc (lat đổi dấu) để mọi đặc trưng và đích dẫn xuất cùng chiều quay;
    cột nam đánh dấu mẫu đã lật. Gọi lại trên bản đã lật (bỏ cột nam) thì trả về như cũ."""
    nam = storms.basin.isin(BAN_CAU_NAM).to_numpy()
    out = storms.assign(nam=nam)
    out.loc[nam, "lat"] = -out.loc[nam, "lat"]
    return out


def init_times(storms, min_wind=34):
    """Mốc 00/12 UTC mà bão đang đạt min_wind kt; tâm lúc đó là vị trí best track."""
    s = storms[storms.time.dt.hour.isin([0, 12]) & (storms.time.dt.minute == 0) & (storms.wind >= min_wind)]
    return s.rename(columns={"time": "t0", "lat": "lat0", "lon": "lon0"})[
        ["sid", "name", "t0", "lat0", "lon0"]].reset_index(drop=True)
