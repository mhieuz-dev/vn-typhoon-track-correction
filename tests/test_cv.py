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


def _khoa_tang():
    rows = [(f"{b}{y}", y, b) for y in (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025) for b in ("WP", "NA", "SP")]
    return pd.DataFrame(rows, columns=["sid", "season", "basin"])


def test_folds_tang_test_chi_wp_va_bo_ca_nam_test_khoi_train():
    from stormtrack.cv import folds_tang
    k = _khoa_tang()
    f = folds_tang(k, "loso")
    assert [n for n, _, _ in f] == [str(y) for y in SEASONS]
    for n, tr, te in f:
        y = int(n)
        assert set(k[te].basin) == {"WP"} and set(k[te].season) == {y}
        assert not (k[tr].season == y).any() and set(k[tr].basin) == {"WP", "NA", "SP"}
    (n, tr, te), = folds_tang(k, "thoi_gian")
    assert k[tr].season.max() == 2023 and 2018 in set(k[tr].season)
    assert set(k[te].season) == {2024, 2025} and set(k[te].basin) == {"WP"}


def test_folds_tang_khop_folds_khi_chi_co_wp_2021_2025():
    from stormtrack.cv import folds_tang
    k = _khoa_tang()
    k = k[(k.basin == "WP") & (k.season >= 2021)].reset_index(drop=True)
    for d in ("loso", "thoi_gian"):
        for (a, tra, tea), (b, trb, teb) in zip(folds(k, d), folds_tang(k, d)):
            assert a == b and (tra == trb).all() and (tea == teb).all()


def test_folds_tang_tu_choi_2026():
    from stormtrack.cv import folds_tang
    k = pd.concat([_khoa_tang(), pd.DataFrame({"sid": ["x"], "season": [2026], "basin": ["NA"]})])
    with pytest.raises(ValueError):
        folds_tang(k, "loso")
