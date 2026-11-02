import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bang_mo_rong import cap_ho, them_holm  # noqa: E402

DU = ["PANG_v100", "CONS", "BIAS", "CLIP", "XGB-D2", "TXTCr-D0", "TXTCr-D2", "NET-D0", "NET-D1", "NET-D2", "NET-s2-D2",
      "NET-anh-D2", "NET-mt-D2", "NET-qk-D2"]


def test_ho_chinh_20_duong_cong_15_ablation_15():
    caps = cap_ho(DU)
    t = pd.DataFrame([{"a": a, "b": b, "ho": h, "lead_h": L, "p": 0.001 * (i + 1)}
                      for i, (a, b, h) in enumerate(caps) for L in (24, 48, 72, 96, 120)])
    assert t.ho.value_counts().to_dict() == {"chinh": 20, "duong_cong": 15, "ablation": 15}
    assert not {"BIAS", "CLIP", "NET-s2-D2"} & set(t.a) | set(t.b) & {"BIAS", "CLIP", "NET-s2-D2"}
    g = them_holm(t)
    a = g[g.ho == "ablation"]
    assert a.p_holm.min() == pytest.approx(a.p.min() * 15)


def test_bo_cap_thieu_phuong_phap():
    assert ("NET-D1", "NET-D0", "duong_cong") not in cap_ho(["NET-D0", "NET-D2", "PANG_v100"])
