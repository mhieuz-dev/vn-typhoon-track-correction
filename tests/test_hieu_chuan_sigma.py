import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "hieu_chuan_sigma.py"
    spec = importlib.util.spec_from_file_location("hieu_chuan_sigma", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_he_so_tach_phan_khoi_tao_gfs():
    hc = _load()
    # bên trong D2: 2018-2020 khởi tạo ERA5 sai số nhỏ, 2021 trở đi khởi tạo GFS sai số lớn gấp ba
    t0 = pd.to_datetime(["2019-08-01"] * 4 + ["2022-08-01"] * 4)
    gi = pd.DataFrame({"t0": t0, "r_km": [10, 20, 30, 40, 30, 60, 90, 120.0], "sigma_km": [20.0] * 8})
    d = hc._he_so(gi)
    gfs = gi[gi.t0.dt.year >= 2021]
    assert np.isclose(d["r_khi_hau_0.5"], np.quantile(gi.r_km, 0.5))
    assert np.isclose(d["r_khi_hau_gfs_0.9"], np.quantile(gfs.r_km, 0.9))
    assert np.isclose(d["c"], np.sqrt(np.mean(gi.r_km ** 2 / 400) / 2))
    assert np.isclose(d["c_gfs"], np.sqrt(np.mean(gfs.r_km ** 2 / 400) / 2))
    assert d["c_gfs"] > d["c"] and d["r_khi_hau_gfs_0.5"] > d["r_khi_hau_0.5"]
