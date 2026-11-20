"""Bước 5c: tải a-deck ATCF mở (hurricanes.ral.ucar.edu/repository/data/adecks_open/<năm>/a<lưu vực><số><năm>.dat)
cho mọi bão của D0, D1, D2. Đọc theo luồng, chỉ giữ dòng CARQ (vị trí vận hành tại t0) và vài dự báo vận hành để so
sánh, nén gzip: cả bộ dưới 50 MB dù file gốc vài GB. Ghi du_lieu/van_hanh/atcf_id.csv (sid, t0, atcf_id của mọi lần
khởi tạo) và du_lieu/van_hanh/adeck/<atcf_id>.dat.gz, log.csv. Chạy lại được."""
import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from stormtrack.cv import SEASONS
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mo_rong import mau_tang
from stormtrack.nhat_ky import append_csv
from stormtrack.van_hanh import atcf_id_tai_t0

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"
GOC = "https://hurricanes.ral.ucar.edu/repository/data/adecks_open"
# CARQ và các dự báo vận hành có trong kho mở (không có dự báo chính thức JTWC, không có ECMWF); giữ cả tên bản nội suy
# phòng khi năm nào có
TECH = {"CARQ", "AVNO", "AVNX", "AVNI", "UKM", "UKMI", "CMC", "CMCI", "NVGM", "NVGI", "AEMN", "AEMI", "CEMN", "NEMN"}


def khoa_moi_tang():
    """(sid, t0, basin, lat0, lon0) của D0 (WP 2021-2025), D1, D2; lat0 tầng mở rộng đã lật gương."""
    d0 = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)).assign(basin="WP", tang="D0")
    parts = [d0] + [mau_tang(t).assign(tang=t) for t in ("D1", "D2")]
    return pd.concat([p[["sid", "t0", "basin", "lat0", "lon0", "tang"]] for p in parts], ignore_index=True)


def urls(atcf_id):
    """Thư mục năm; mùa chưa đóng (ví dụ bão bán cầu Nam cuối 2025 mang mã mùa 2026) nằm ở thư mục gốc."""
    ten = f"a{atcf_id[:2].lower()}{atcf_id[2:]}.dat"
    return [f"{GOC}/{atcf_id[-4:]}/{ten}", f"{GOC}/{ten}"]


def tai(atcf_id, dich):
    """Trả (atcf_id, trạng thái, số dòng giữ)."""
    try:
        for u in urls(atcf_id):
            r = requests.get(u, stream=True, timeout=120)
            if r.status_code != 404:
                break
        if r.status_code == 404:
            return atcf_id, "khong_file", 0
        r.raise_for_status()
        # máy chủ không khai báo bảng mã nên iter_lines trả bytes; a-deck là ASCII
        dong = (b.decode("latin-1") for b in r.iter_lines())
        giu = [ln for ln in dong if ln and ln.count(",") >= 9 and ln.split(",")[4].strip() in TECH]
        tam = dich.with_suffix(".tam")
        with gzip.open(tam, "wt") as f:
            f.write("\n".join(giu) + "\n")
        tam.rename(dich)
        return atcf_id, "ok", len(giu)
    except Exception as e:   # lỗi mạng: không ghi log, lần sau làm lại
        print(f"{atcf_id}: {type(e).__name__}: {e}", flush=True)
        return atcf_id, None, 0


def main():
    out = VH / "adeck"
    out.mkdir(parents=True, exist_ok=True)
    keys = khoa_moi_tang()
    ib = pd.read_csv(ROOT / "du_lieu" / "ibtracs" / "all.csv", skiprows=[1], dtype=str, keep_default_na=False,
                     na_values=[""], usecols=["SID", "ISO_TIME", "USA_ATCF_ID"])
    m = atcf_id_tai_t0(ib, keys)
    m.to_csv(VH / "atcf_id.csv", index=False)
    print(f"{len(m)} lần khởi tạo, {m.atcf_id.isna().sum()} không có mã ATCF, "
          f"{m.atcf_id.nunique()} mã", flush=True)
    log = out / "log.csv"
    xong = set(pd.read_csv(log).atcf_id) if log.exists() else set()
    # WP trước: D0 (WP 2021-2025) chứa mọi mẫu test nên cần sớm nhất
    ids = sorted(set(m.atcf_id.dropna()) - xong, key=lambda i: (not i.startswith("WP"), i))
    with ThreadPoolExecutor(12) as ex:   # máy chủ giới hạn từng kết nối (đo 46-128 KB/s), nhiều luồng mới nhanh
        futs = [ex.submit(tai, i, out / f"{i}.dat.gz") for i in ids]
        for k, f in enumerate(as_completed(futs), 1):
            i, st, n = f.result()
            if st is not None:
                append_csv(log, pd.DataFrame({"atcf_id": [i], "trang_thai": [st], "n_dong": [n]}))
            if k % 50 == 0:
                print(f"{k}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
