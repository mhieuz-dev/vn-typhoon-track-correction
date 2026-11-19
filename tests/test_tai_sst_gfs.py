import importlib.util
from pathlib import Path

import numpy as np


def _load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "tai_sst_gfs.py"
    spec = importlib.util.spec_from_file_location("tai_sst_gfs", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_truong_sst_chi_o_bien_doi_do_c_va_lat_tang():
    m = _load()
    # lưới GFS 0,5 độ bắt đầu 90N, lon 0: hàng 0 là 90N
    tmp = np.full((361, 720), 300.15)
    land = np.zeros((361, 720))
    land[:, 260:] = 1          # kinh độ từ 130E trở đi là đất
    tmp[:, 260:] = 400.0       # đất nóng bất thường: không được lọt vào trung bình
    da = m.truong_sst(tmp, land)
    assert da.lat.values[0] == -90 and da.lat.values[-1] == 90 and da.lon.values[1] == 0.5
    assert np.isnan(da.sel(lat=15, lon=135.0).item()) and np.isclose(da.sel(lat=15, lon=125.0).item(), 27.0)
    # tâm 15N 129,5E: nửa đĩa là đất, trung bình chỉ lấy biển
    assert np.isclose(m.sst_quanh(da, 15.0, 129.5, 200), 27.0)


def test_file_sst_van_hanh_theo_nguon(monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    p = Path(__file__).resolve().parents[1] / "scripts" / "chay_mang.py"
    spec = importlib.util.spec_from_file_location("chay_mang", p)
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    assert cm.file_sst_op("D0").name == "sst_D0.csv"
    monkeypatch.setattr(cm, "SST_OP", "_gfs")
    assert cm.file_sst_op("D0").name == "sst_D0_gfs.csv"
