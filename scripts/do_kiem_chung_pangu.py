"""Ước tính dung lượng tải gió u, v của chính mô hình AI cho bước kiểm chứng RQ3 (chỉ đo, không tải).

Kho NOAA đổi cách lưu ngày 2025-05-27 (đo 30/10/2026): trước đó mỗi khối là 1 bước x 13 mực toàn cầu
(khoảng 37 MB), từ đó là 1 bước x 1 mực (khoảng 1,8 MB), nên chỉ tải đúng các mực cần.
"""
from pathlib import Path

import fsspec
import h5py
import pandas as pd

from stormtrack.fetch import forecast_url
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.regions import in_scs

ROOT = Path(__file__).resolve().parents[1]
LEADS = (24, 72, 120)
LEVELS = (850, 700, 600, 500, 400, 300, 200)


def chunk_mb(t0, model="PANG_v100"):
    """MB nén phải tải để có u, v ở LEVELS và LEADS (cộng các khối khác nhau chứa chúng)."""
    with fsspec.open(forecast_url(model, t0), block_size=2**20).open() as f, h5py.File(f, "r") as h:
        lev = list(h["level"][:])
        # ước tính dựa trên bố cục (time 6 giờ từ f000, level, lat, lon toàn cầu); sai bố cục thì dừng, không đoán
        hours = (h["time"][:] - h["time"][0]) / (h["time"][1] - h["time"][0]) * 6
        for v in ("u", "v"):
            assert h[v].shape[0] >= max(LEADS) // 6 + 1 and h[v].shape[1:] == (len(lev), 721, 1440), h[v].shape
        assert list(hours[:max(LEADS) // 6 + 1]) == list(range(0, max(LEADS) + 1, 6)), hours[:5]
        assert set(LEVELS) <= set(lev), lev
        seen, tot = set(), 0
        for v in ("u", "v"):
            for lead in LEADS:
                for p in LEVELS:
                    info = h[v].id.get_chunk_info_by_coord((lead // 6, lev.index(p), 0, 0))
                    if (v, info.byte_offset) not in seen:
                        seen.add((v, info.byte_offset))
                        tot += info.size
        return tot / 2**20


def main():
    inits = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2021, 2026)))
    scs = inits[in_scs(inits.lat0, inits.lon0)]
    files = {pd.to_datetime(p.stem, format="%Y%m%d%H") for p in (ROOT / "du_lieu" / "nen" / "PANG_v100").glob("*.nc")}
    scs = scs[scs.t0.isin(files)]
    t0s = [pd.Timestamp(t) for t in sorted(scs.t0.unique())]
    split = pd.Timestamp("2025-05-27")
    for name, part in (("trước 2025-05-27 (khối 13 mực)", [t for t in t0s if t < split]),
                       ("từ 2025-05-27 (khối 1 mực)", [t for t in t0s if t >= split])):
        samples = [part[i] for i in sorted({0, len(part) // 2, len(part) - 1})]
        mb = [chunk_mb(t) for t in samples]
        per = sum(mb) / len(mb)
        tot = per * len(part) / 1024
        print(f"{name}: {len(part)} t0, mẫu {[f'{t:%Y-%m-%d %H}' for t in samples]} MB {[round(x) for x in mb]}, "
              f"tổng {tot:.1f} GB ({tot * 1024 / 9 / 3600:.1f} giờ ở 9 MB/s, {tot * 1024 / 31 / 3600:.1f} giờ ở 31 MB/s)")
    print(f"cặp (sid, t0) Biển Đông 2021-2025 có file Pangu: {len(scs)}, số t0: {len(t0s)}, số bão: {scs.sid.nunique()}")
    new_all = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", range(2025, 2027)))
    new_all = new_all[new_all.t0 >= split]
    print(f"toàn lưu vực từ 2025-05-27 tới 2026: {new_all.t0.nunique()} t0, {new_all.sid.nunique()} bão")


if __name__ == "__main__":
    main()
