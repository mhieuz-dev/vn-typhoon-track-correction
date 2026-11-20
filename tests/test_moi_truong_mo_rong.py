import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.fetch import BOX_LUU_VUC


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "tai_moi_truong_mo_rong.py"
    spec = importlib.util.spec_from_file_location("tmt_mr", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_o_truong_phu_o_nen_sau_khi_lat():
    mod = _load()
    for b in BOX_LUU_VUC:
        la0, la1, lo0, lo1 = mod.o_truong(b)
        n0, n1, m0, m1 = mod.o_nen_da_lat(b)
        if b in ("SI", "SP"):
            la0, la1 = -la1, -la0   # ô trường sau khi lật gương
        assert la0 < n0 and n1 < la1 and lo0 < m0 and m1 < lo1, b
        assert n0 >= -5, f"{b}: ô nền đã lật phải nằm ở bán cầu Bắc"


def test_lay_truong_lat_guong_ban_cau_nam_va_chon_nguon(monkeypatch):
    mod = _load()
    goi = []

    def gia(nguon):
        def f(t0, lead, box):
            goi.append((nguon, box))
            lat = np.arange(box[1], box[0] - 0.25, -0.5)
            import xarray as xr
            return xr.Dataset({"u": (("latitude",), np.zeros(lat.size)), "v": (("latitude",), np.where(lat < 0, 1.0, 0.0))},
                              coords={"latitude": lat})
        return f
    monkeypatch.setattr(mod, "fetch_fields", gia("gfs"))
    monkeypatch.setattr(mod, "fetch_fields_wb2", gia("wb2"))
    ds = mod.lay_truong("SP")(pd.Timestamp("2024-02-01"), 24)
    assert goi[-1] == ("gfs", mod.o_truong("SP")) and ds.latitude.values[0] > 0 and (ds.v.sel(latitude=slice(60, 1)) == -1).all()
    mod.lay_truong("WP")(pd.Timestamp("2019-08-01"), 0)
    assert goi[-1][0] == "wb2"
