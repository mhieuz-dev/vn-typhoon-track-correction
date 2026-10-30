"""Tái lập CLIPER5 Tây Bắc Thái Bình Dương của Aberson và Sampson (2003): khớp trên 1970-1995, dự báo 1996-1998,
so sai số trung bình với Bảng 3 của bài gốc."""
from pathlib import Path

import pandas as pd

from stormtrack.cliper import bien_cliper, du_bao_cliper, khop_cliper
from stormtrack.geo import great_circle_km
from stormtrack.ibtracs import load_storms

ROOT = Path(__file__).resolve().parents[1]
# Bảng 3 của Aberson và Sampson 2003, CLIPER mới, 1996-1998 (km)
BANG3 = {24: 188.9, 48: 427.0, 72: 651.9, 96: 860.9, 120: 1046.3}


def chay(storms, min_wind):
    model = khop_cliper(storms, range(1970, 1996), min_wind=min_wind)
    for h in (24, 120):
        for comp in ("e", "n"):
            print(f"{h} h {comp}: {len(model[(h, comp)][0])} số hạng, 5 đầu {model[(h, comp)][0][:5]}")
    test = storms[storms.season.isin(range(1996, 1999))]
    t = test[test.time.dt.hour.isin([0, 6, 12, 18]) & (test.time.dt.minute == 0) & test.tc & (test.wind >= min_wind)]
    fc = du_bao_cliper(model, bien_cliper(test, t.rename(columns={"time": "t0"})))
    fc["time"] = fc.t0 + pd.to_timedelta(fc.lead_h, unit="h")
    m = fc.merge(test[["sid", "time", "lat", "lon"]], on=["sid", "time"], suffixes=("", "_obs"))
    m["err"] = great_circle_km(m.lat, m.lon, m.lat_obs, m.lon_obs)
    r = m.groupby("lead_h").err.agg(["mean", "size"]).assign(bai_goc=pd.Series(BANG3))
    r["lech_pct"] = 100 * (r["mean"] / r.bai_goc - 1)
    print(r.round(1).to_string())


def main():
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(1970, 1999))
    # bài gốc phát triển và kiểm trên mọi mốc xoáy thuận nhiệt đới, kể cả áp thấp (số ca Bảng 3: 2.946 ở 24 h)
    print("== mọi mốc xoáy thuận nhiệt đới (cách bài gốc) ==")
    chay(storms, 0)
    # mẫu kiểm ở đây chỉ gồm mốc từ 34 kt nên KHÔNG so trực tiếp được với Bảng 3 (mọi mốc); chỉ để tham khảo
    print("== chỉ mốc gió từ 34 kt (mẫu kiểm khác Bảng 3, không so trực tiếp) ==")
    chay(storms, 34)


if __name__ == "__main__":
    main()
