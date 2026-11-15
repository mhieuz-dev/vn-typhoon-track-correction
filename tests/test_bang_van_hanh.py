import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bang_van_hanh import HO, tap_do_nhay  # noqa: E402


def test_tap_do_nhay_bo_ca_duoi_34kt_va_thieu_u24():
    t = pd.Timestamp("2022-08-01")
    op = pd.DataFrame({"sid": list("ABCD"), "t0": [t] * 4, "tang": ["D0", "D0", "D0", "D1"],
                       "vmax_op": [50.0, 30.0, np.nan, 20.0], "lat_m24": [15.0, 14.0, np.nan, 10.0]})
    e = pd.DataFrame({"sid": list("ABCAB"), "t0": [t] * 5, "lead_h": [24, 24, 24, 48, 48], "model": "M"})
    s = tap_do_nhay(e, op)
    # vmax thiếu không được coi là từ 34 kt; D thuộc D1 (không phải ca test) bị bỏ qua
    assert s["carq_tu_34kt"].sid.tolist() == ["A", "A"]
    assert s["du_u24"].sid.tolist() == ["A", "B", "A", "B"]


def test_ho_sau_ra_soat_la_mo_hinh_tru_chinh_no_tren_best_track():
    assert HO["sau_ra_soat"] == [("NET-anh-pp-D2", "NET-anh-pp-bt-D2"), ("TXTCr-pp-D2", "TXTCr-pp-bt-D2")]
