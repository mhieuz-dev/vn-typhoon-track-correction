import numpy as np
import pandas as pd
import pytest

from stormtrack import xgb_hieu_chinh as xh
from stormtrack.cv import SEASONS
from stormtrack.dac_trung_vo_huong import COT_DAC_TRUNG
from stormtrack.geo import dich_km, great_circle_km

NHO = [{"max_depth": 2, "n_estimators": 30, "min_child_weight": 5},
       {"max_depth": 3, "n_estimators": 30, "min_child_weight": 5}]


def _bang(n=40, bias=80.0, seed=0, lead=72):
    rng = np.random.default_rng(seed)
    rows = []
    for s in SEASONS:
        d = pd.DataFrame(rng.normal(size=(n, len(COT_DAC_TRUNG))), columns=list(COT_DAC_TRUNG))
        d["lat0"], d["lon0"] = 15.0, 130.0
        d["p_de"], d["p_dn"] = rng.uniform(-800, 0, n), rng.uniform(0, 800, n)
        d["de_km"], d["dn_km"] = bias + rng.normal(scale=5, size=n), rng.normal(scale=5, size=n)
        d.insert(0, "season", s)
        d.insert(0, "lead_h", lead)
        d.insert(0, "t0", pd.Timestamp(f"{s}-08-01") + pd.to_timedelta(np.arange(n) * 12, unit="h"))
        d.insert(0, "sid", [f"S{s}_{i % 8}" for i in range(n)])
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def _errors(tracks, bang):
    m = tracks.merge(bang, on=["sid", "t0", "lead_h"])
    pla, plo = dich_km(m.lat0, m.lon0, m.p_de, m.p_dn)
    tla, tlo = dich_km(pla, plo, m.de_km, m.dn_km)
    return m.assign(e_xgb=great_circle_km(m.lat, m.lon, tla, tlo), e_pg=great_circle_km(pla, plo, tla, tlo))


def test_grid_is_fixed():
    assert len(xh.LUOI) == 12
    assert {g["max_depth"] for g in xh.LUOI} == {2, 3, 4} and {g["n_estimators"] for g in xh.LUOI} == {100, 300}
    assert {g["min_child_weight"] for g in xh.LUOI} == {5, 20}


def test_learns_constant_bias(monkeypatch):
    monkeypatch.setattr(xh, "LUOI", NHO)
    b = _bang()
    tr, sel = xh.chay_xgb(b, "loso")
    assert set(tr.model) == {"XGB"} and len(tr) == len(b) and set(sel.fold) == {str(s) for s in SEASONS}
    e = _errors(tr, b)
    for fold, g in e.groupby("fold"):
        assert g.e_xgb.mean() < 0.3 * g.e_pg.mean(), fold


def test_outer_folds_disjoint(monkeypatch):
    calls = []
    real = xh._chon_va_du_bao

    def rec(train, test):
        calls.append((set(train.season), set(test.season)))
        return real(train, test)

    monkeypatch.setattr(xh, "LUOI", NHO[:1])
    monkeypatch.setattr(xh, "_chon_va_du_bao", rec)
    xh.chay_xgb(_bang(n=20), "loso")
    assert sorted(min(te) for _, te in calls) == list(SEASONS)
    assert all(not (tr & te) and len(te) == 1 for tr, te in calls)


def test_inner_cv_never_sees_outer_test(monkeypatch):
    seen = []
    real = xh._khop

    def rec(train, params):
        seen.append(frozenset(train.season))
        assert train[["de_km", "dn_km"]].notna().all().all()
        return real(train, params)

    monkeypatch.setattr(xh, "LUOI", NHO)
    monkeypatch.setattr(xh, "_khop", rec)
    b = _bang(n=20)
    b.loc[b.index[:5], "de_km"] = np.nan          # dòng không có mục tiêu ở mùa train
    train, test = b[b.season != 2023], b[b.season == 2023].copy()
    test.loc[test.index[:3], ["de_km", "dn_km"]] = np.nan
    pred, info = xh._chon_va_du_bao(train, test)
    assert all(2023 not in s for s in seen)
    assert set(seen) == {frozenset({2021, 2022, 2024, 2025}) - {h} for h in (2021, 2022, 2024, 2025)} | {
        frozenset({2021, 2022, 2024, 2025})}
    assert len(pred) == len(test) and np.isfinite(pred.lat).all()   # dòng thiếu mục tiêu vẫn được dự báo
    assert info["params"] in NHO and info["n_train"] == train.de_km.notna().sum()


def test_same_params_both_components():
    import json
    models = xh._khop(_bang(n=10).dropna(), NHO[1])
    for m in models:
        cfg = json.loads(m.save_config())["learner"]
        tp = cfg["gradient_booster"]["tree_train_param"]
        assert int(tp["max_depth"]) == 3 and float(tp["min_child_weight"]) == 5
        assert m.num_boosted_rounds() == 30
