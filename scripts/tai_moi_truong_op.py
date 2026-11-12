"""Bước 5c: đặc trưng môi trường và ô gió hạn 0 tính lại quanh vị trí CARQ (đầu vào vận hành) thay cho best track,
bằng đúng code bước 3 (tai_moi_truong.job, leads=(0,), nhãn "op"). D0 (WP 2021-2025) lấy trường GFS như bước 3; D1, D2
lấy trường theo lưu vực như tai_moi_truong_mo_rong (GFS từ 2021, ERA5 WeatherBench2 trước đó, bán cầu Nam lật gương).
Ghi du_lieu/van_hanh/moi_truong_<tang>/{dac_trung.csv, log.csv, o/}; thư mục riêng nên không đụng ô các hạn khác.
Cần du_lieu/van_hanh/op_t0.csv (scripts/bang_carq.py). Chạy lại được (log theo lưu vực và t0).

Mạng chậm nên mỗi việc là một t0 gom mọi tầng và lưu vực: bản ghi GRIB GFS là lưới toàn cầu, tải một lần (PhienNho nhớ
theo url và khoảng byte) rồi cắt cho từng lưu vực; D0 và D1 dùng chung các t0 2021-2025."""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from stormtrack.cv import SEASONS
from stormtrack.fetch import BAN_CAU_NAM
from stormtrack.gfs import fetch_fields, guong_truong
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mo_rong import GFS_TU, mau_tang
from stormtrack.nhat_ky import append_csv, read_csv_t0
from stormtrack.van_hanh import ap_op
from stormtrack.wb2 import fetch_fields_wb2

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "du_lieu" / "van_hanh"


def _nap(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TMT, TMR = _nap("tai_moi_truong"), _nap("tai_moi_truong_mo_rong")
RONG = pd.DataFrame(columns=["model", "sid", "t0", "lead_h", "lat", "lon"])


class PhienNho(requests.Session):
    """Session nhớ phản hồi GET theo (url, khoảng byte) trong một việc, để các lưu vực cùng t0 tải một lần."""

    def __init__(self):
        super().__init__()
        self._nho = {}

    def get(self, url, **kw):
        k = (url, (kw.get("headers") or {}).get("Range"))
        if k not in self._nho:
            self._nho[k] = super().get(url, **kw)
        return self._nho[k]


def lay(tang, b, phien):
    """Như tai_moi_truong_mo_rong.lay_truong (D0 là ô mặc định bước 3) nhưng dùng chung phien."""
    def f(t0, lead):
        if tang == "D0":
            return fetch_fields(t0, lead, session=phien)
        if t0 < GFS_TU:
            ds = fetch_fields_wb2(t0, lead, box=TMR.o_truong(b))
        else:
            ds = fetch_fields(t0, lead, box=TMR.o_truong(b), session=phien)
        return guong_truong(ds) if ds is not None and b in BAN_CAU_NAM else ds
    return f


def inits_op(tang):
    """Lần khởi tạo của tầng với lat0, lon0 là CARQ (đã lật gương bán cầu Nam); D0 gắn basin WP."""
    if tang == "D0":
        it = init_times(load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)).assign(basin="WP")
    else:
        it = mau_tang(tang)
    op, loai = ap_op(it, read_csv_t0(VH / "op_t0.csv"))
    print(f"{tang}: {len(op)}/{len(it)} lần khởi tạo có CARQ, loại {loai.ly_do.value_counts().to_dict()}", flush=True)
    return op


def viec_t0(t0, nhom, o_dirs):
    """nhom: [(tầng, lưu vực, inits)] cùng t0. Trả [(tầng, lưu vực, t0, df hoặc None)]."""
    phien = PhienNho()
    out = []
    for tang, b, it in nhom:
        box = TMT.BOX_NEN if tang == "D0" else TMR.o_nen_da_lat(b)
        _, df = TMT.job(t0, it, RONG, o_dirs[tang], lay=lay(tang, b, phien), box_nen=box, leads=(0,), nhan0="op")
        out.append((tang, b, t0, df))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", required=True, nargs="+", choices=["D0", "D1", "D2"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ chạy N t0 đầu (đo thời gian, băng thông)")
    a = ap.parse_args()
    o_dirs, logs, outs, todo = {}, {}, {}, []
    for tang in a.tang:
        d = VH / f"moi_truong_{tang}"
        o_dirs[tang], logs[tang], outs[tang] = d / "o", d / "log.csv", d / "dac_trung.csv"
        o_dirs[tang].mkdir(parents=True, exist_ok=True)
        inits = inits_op(tang)
        assert not (inits.t0.dt.year >= 2026).any()
        done = set()
        if logs[tang].exists():
            x = pd.read_csv(logs[tang], parse_dates=["t0"], keep_default_na=False, na_values=[""])
            done = set(zip(x.basin, x.t0))
        todo += [(pd.Timestamp(t), tang, b, g) for (b, t), g in inits.groupby(["basin", "t0"]) if (b, t) not in done]
    theo_t0 = {}
    for t, tang, b, g in todo:
        theo_t0.setdefault(t, []).append((tang, b, g))
    ds_t0 = sorted(theo_t0)[:a.gioi_han] if a.gioi_han else sorted(theo_t0)
    print(f"{len(todo)} việc (tầng, lưu vực, t0) gom thành {len(theo_t0)} t0, chạy {len(ds_t0)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(viec_t0, t, theo_t0[t], o_dirs) for t in ds_t0]
        for k, f in enumerate(as_completed(futs), 1):
            for tang, b, t0, df in f.result():
                if df is None:
                    continue
                # ghi từng việc xong ngay để chạy lại được khi đứt mạng
                append_csv(outs[tang], df.assign(basin=b))
                append_csv(logs[tang], pd.DataFrame({"basin": [b], "t0": [t0], "n": [len(df)]}))
            if k % 50 == 0:
                print(f"{k}/{len(ds_t0)} t0", flush=True)


if __name__ == "__main__":
    main()
