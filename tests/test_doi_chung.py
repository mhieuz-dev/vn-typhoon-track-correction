import numpy as np
import pandas as pd
import pytest

from stormtrack.doi_chung import consensus, lech_tb, sai_lech_km, tru_lech
from stormtrack.geo import trung_binh_vi_tri

T0 = pd.Timestamp("2024-09-04 00:00")


def _tr(model, lead, lat, lon, sid="S1"):
    return {"model": model, "sid": sid, "t0": T0, "lead_h": lead, "lat": lat, "lon": lon}


def test_consensus_mean_and_min_members():
    tr = pd.DataFrame([_tr("PANG_v100", 72, 20, 115), _tr("GRAP_v100", 72, 22, 117), _tr("FOUR_v200", 72, np.nan, np.nan),
                       _tr("PANG_v100", 72, 20, 115, "S2"), _tr("GRAP_v100", 72, np.nan, np.nan, "S2")])
    c = consensus(tr)
    assert c.sid.tolist() == ["S1"] and c.model.tolist() == ["CONS"] and c.n_tv.tolist() == [2]
    la, lo = trung_binh_vi_tri([20, 22], [115, 117])
    assert c.lat.iloc[0] == pytest.approx(la) and c.lon.iloc[0] == pytest.approx(lo)


def test_consensus_only_key_leads():
    tr = pd.DataFrame([_tr(m, L, 20, 115) for m in ("PANG_v100", "GRAP_v100") for L in (6, 12, 24)])
    assert consensus(tr).lead_h.tolist() == [24]


def _err(n, vung, de, lead=72):
    return pd.DataFrame({"sid": [f"{vung}{i}" for i in range(n)], "lead_h": lead, "vung": vung,
                         "de_km": de, "dn_km": 0.0})


def test_lech_tb_by_lead_region_and_fallback():
    b = lech_tb(pd.concat([_err(6, "scs", 100.0), _err(3, "khac", -50.0)])).set_index(["lead_h", "vung"])
    assert b.loc[(72, "scs"), "de_km"] == pytest.approx(100) and b.loc[(72, "scs"), "nguon"] == "vung"
    assert b.loc[(72, "khac"), "nguon"] == "ca_han"
    assert b.loc[(72, "khac"), "de_km"] == pytest.approx((6 * 100 - 3 * 50) / 9)
    assert b.loc[(72, "scs"), "n_bao"] == 6


def test_tru_lech_moves_pangu():
    tr = pd.DataFrame([_tr("PANG_v100", 72, 20.0, 115.0)])
    inits = pd.DataFrame({"sid": ["S1"], "t0": [T0], "lat0": [15.0], "lon0": [112.0]})   # trong Biển Đông
    bang = pd.DataFrame({"lead_h": [72, 72], "vung": ["scs", "khac"], "de_km": [100.0, 0.0], "dn_km": [0.0, 0.0]})
    out = tru_lech(tr, inits, bang)
    assert out.model.tolist() == ["BIAS"]
    assert out.lon.iloc[0] == pytest.approx(115 + 100 / (111.195 * np.cos(np.radians(20))), abs=1e-3)
    assert out.lat.iloc[0] == pytest.approx(20)


def test_sai_lech_km_sign_and_tc_only():
    tr = pd.DataFrame([_tr("PANG_v100", 24, 20.0, 115.0), _tr("PANG_v100", 48, 21.0, 114.0)])
    storms = pd.DataFrame({"sid": "S1", "time": [T0 + pd.Timedelta(hours=24), T0 + pd.Timedelta(hours=48)],
                           "lat": [21.0, 23.0], "lon": [115.0, 113.0], "tc": [True, False], "wind": 50})
    e = sai_lech_km(tr, storms)
    assert e.lead_h.tolist() == [24]
    assert e.dn_km.iloc[0] == pytest.approx(111.2, abs=0.1) and e.de_km.iloc[0] == pytest.approx(0, abs=1e-6)
