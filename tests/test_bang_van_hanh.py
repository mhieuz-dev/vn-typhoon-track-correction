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


def test_gop_seed_lay_trung_binh_sai_so_khi_du_ba_bo():
    from bang_van_hanh import gop_seed
    t = pd.Timestamp("2022-08-01")
    rows = []
    for m, err in (("NET-anh-pp-D2", 10.0), ("NET-anh-s2-pp-D2", 20.0), ("NET-anh-s3-pp-D2", 60.0)):
        rows += [{"model": m, "sid": "A", "t0": t, "lead_h": 24, "err_km": err, "in_scs": True}]
    # ca B chỉ có hai bộ seed: không đưa vào bản gộp
    rows += [{"model": m, "sid": "B", "t0": t, "lead_h": 24, "err_km": 5.0, "in_scs": False}
             for m in ("NET-anh-pp-D2", "NET-anh-s2-pp-D2")]
    rows += [{"model": "PANG_v100", "sid": "A", "t0": t, "lead_h": 24, "err_km": 50.0, "in_scs": True}]
    e = gop_seed(pd.DataFrame(rows))
    g = e[e.model == "NET-anh-pp-D2x3"]
    assert g.sid.tolist() == ["A"] and g.err_km.tolist() == [30.0] and g.in_scs.tolist() == [True]
    assert len(e) == 7   # các dòng gốc giữ nguyên, thêm đúng một dòng gộp


def test_ho_ablation_pp_dang_ky_truoc():
    assert HO["ablation_pp"] == [("NET-pp-D2x3", "NET-anh-pp-D2x3"), ("NET-anh-mt-pp-D2x3", "NET-anh-pp-D2x3"),
                                 ("NET-qk-pp-D2x3", "NET-anh-pp-D2x3")]
