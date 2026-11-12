"""Bước 5c: đặc trưng môi trường và ô gió hạn 0 tính lại quanh vị trí CARQ (đầu vào vận hành) thay cho best track,
bằng đúng code bước 3 (tai_moi_truong.job, leads=(0,), nhãn "op"). D0 (WP 2021-2025) lấy trường GFS như bước 3; D1, D2
lấy trường theo lưu vực như tai_moi_truong_mo_rong (GFS từ 2021, ERA5 WeatherBench2 trước đó, bán cầu Nam lật gương).
Ghi du_lieu/van_hanh/moi_truong_<tang>/{dac_trung.csv, log.csv, o/}; thư mục riêng nên không đụng ô các hạn khác.
Cần du_lieu/van_hanh/op_t0.csv (scripts/bang_carq.py). Chạy lại được (log theo lưu vực và t0)."""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from stormtrack.cv import SEASONS
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mo_rong import mau_tang
from stormtrack.nhat_ky import append_csv, read_csv_t0
from stormtrack.van_hanh import ap_op

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"


def _nap(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TMT, TMR = _nap("tai_moi_truong"), _nap("tai_moi_truong_mo_rong")
RONG = pd.DataFrame(columns=["model", "sid", "t0", "lead_h", "lat", "lon"])


def inits_op(tang):
    """Lần khởi tạo của tầng với lat0, lon0 là CARQ (đã lật gương bán cầu Nam); D0 gắn basin WP."""
    if tang == "D0":
        it = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)).assign(basin="WP")
    else:
        it = mau_tang(tang)
    op, loai = ap_op(it, read_csv_t0(VH / "op_t0.csv"))
    print(f"{tang}: {len(op)}/{len(it)} lần khởi tạo có CARQ, loại {loai.ly_do.value_counts().to_dict()}", flush=True)
    return op


def viec(tang, b, t0, inits, o_dir):
    if tang == "D0":
        t0, df = TMT.job(t0, inits, RONG, o_dir, leads=(0,), nhan0="op")
    else:
        t0, df = TMT.job(t0, inits, RONG, o_dir, lay=TMR.lay_truong(b), box_nen=TMR.o_nen_da_lat(b), leads=(0,),
                         nhan0="op")
    return b, t0, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", required=True, choices=["D0", "D1", "D2"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N việc đầu (đo thời gian, băng thông)")
    a = ap.parse_args()
    out_dir = VH / f"moi_truong_{a.tang}"
    o_dir = out_dir / "o"
    o_dir.mkdir(parents=True, exist_ok=True)
    log, out = out_dir / "log.csv", out_dir / "dac_trung.csv"
    inits = inits_op(a.tang)
    assert not (inits.t0.dt.year >= 2026).any()
    done = set()
    if log.exists():
        d = pd.read_csv(log, parse_dates=["t0"], keep_default_na=False, na_values=[""])
        done = set(zip(d.basin, d.t0))
    todo = [(b, t) for (b, t), _ in inits.groupby(["basin", "t0"]) if (b, t) not in done]
    if a.gioi_han:
        todo = todo[:a.gioi_han]
    print(f"{a.tang}: {len(todo)} việc (lưu vực, t0)", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(viec, a.tang, b, pd.Timestamp(t), inits[(inits.basin == b) & (inits.t0 == t)], o_dir)
                for b, t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            b, t0, df = f.result()
            if df is None:
                continue
            # ghi từng việc xong ngay để chạy lại được khi đứt mạng
            append_csv(out, df.assign(basin=b))
            append_csv(log, pd.DataFrame({"basin": [b], "t0": [t0], "n": [len(df)]}))
            if k % 100 == 0:
                print(f"{k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
