import numpy as np
import pandas as pd
import pytest

from stormtrack.cv import LEADS, SEASONS, folds, them_mua


def _df(rows):
    return pd.DataFrame(rows, columns=["sid", "t0", "season"]).assign(t0=lambda d: pd.to_datetime(d.t0))


def test_constants():
    assert SEASONS == (2021, 2022, 2023, 2024, 2025) and LEADS == (24, 48, 72, 96, 120)


def test_them_mua_by_sid_not_t0_year():
    storms = pd.DataFrame({"sid": ["A", "A"], "season": [2021, 2021]})
    d = them_mua(pd.DataFrame({"sid": ["A"], "t0": pd.to_datetime(["2022-01-02"])}), storms)
    assert d.season.tolist() == [2021]


def test_folds_loso_disjoint_by_season():
    d = _df([("A", "2022-01-02", 2021), ("B", "2022-08-01", 2022), ("C", "2023-08-01", 2023),
             ("D", "2024-08-01", 2024), ("E", "2025-08-01", 2025)])
    f = folds(d, "loso")
    assert [n for n, _, _ in f] == ["2021", "2022", "2023", "2024", "2025"]
    for name, tr, te in f:
        assert not (tr & te).any() and (tr | te).all()
        assert set(d.season[te]) == {int(name)}
    tr22 = dict((n, tr) for n, tr, _ in f)["2022"]
    assert "A" in set(d.sid[tr22])


def test_folds_thoi_gian():
    d = _df([(s, f"{y}-08-01", y) for s, y in zip("ABCDE", SEASONS)])
    [(name, tr, te)] = folds(d, "thoi_gian")
    assert name == "2024-2025"
    assert set(d.season[tr]) == {2021, 2022, 2023} and set(d.season[te]) == {2024, 2025}


def test_folds_rejects_2026_and_bad_design():
    d = _df([("A", "2026-08-01", 2026), ("B", "2025-08-01", 2025)])
    with pytest.raises(ValueError):
        folds(d, "loso")
    with pytest.raises(ValueError):
        folds(_df([("B", "2025-08-01", 2025)]), "ngau_nhien")
