import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cd = _load("chay_doi_chung")
bd = _load("bang_doi_chung")


def _setup():
    rows, tracks, storms = [], [], []
    for y in range(2021, 2026):
        for k in range(6):
            sid, t0 = f"S{y}{k}", pd.Timestamp(f"{y}-08-01") + pd.Timedelta(days=k)
            rows.append((sid, t0, 20.0, 130.0, y))
            tracks.append(("PANG_v100", sid, t0, 72, 20.0, 130.0))
            # lệch thật khác nhau theo mùa: mùa y lệch bắc (y - 2020) x 10 km
            storms.append((sid, y, t0 + pd.Timedelta(hours=72), 20.0 + (y - 2020) * 10 / 111.195, 130.0, 50.0, True))
    inits = pd.DataFrame(rows, columns=["sid", "t0", "lat0", "lon0", "season"])
    tr = pd.DataFrame(tracks, columns=["model", "sid", "t0", "lead_h", "lat", "lon"])
    st = pd.DataFrame(storms, columns=["sid", "season", "time", "lat", "lon", "wind", "tc"])
    return inits, tr, st


def test_b3_tables_use_only_training_seasons():
    inits, tr, st = _setup()
    out, bangs = cd.b3(tr, inits, st, "loso")
    for y in range(2021, 2026):
        b = bangs[(bangs.fold == str(y)) & (bangs.lead_h == 72)]
        expect = np.mean([(s - 2020) * 10 for s in range(2021, 2026) if s != y])
        assert b.dn_km.to_numpy() == pytest.approx([expect, expect], abs=0.05)
    assert set(out.fold) == {str(y) for y in range(2021, 2026)} and len(out) == len(tr)


def test_gan_fold_keeps_only_test_season_rows():
    inits, tr, _ = _setup()
    g = cd.gan_fold(tr, inits, "thoi_gian")
    assert set(g.fold) == {"2024-2025"} and set(g.t0.dt.year) == {2024, 2025} and len(g) == 12


def test_holm_families_separate():
    t = pd.DataFrame({"a": ["CONS", "XGB", "GRAP_v100", "XGB_G"], "p": [0.01, 0.02, 0.01, 0.04]})
    h = bd.them_holm(t)
    assert h.ho.tolist() == ["doi_chung", "doi_chung", "phu", "phu"]
    assert h.p_holm.tolist() == pytest.approx([0.02, 0.02, 0.02, 0.04])
