import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bang_bam_mat import ty_le_bam  # noqa: E402


def test_ty_le_bam_chi_tinh_lan_khoi_tao_mo_hinh_co_chay():
    t = pd.Timestamp("2022-08-01")
    # điểm kiểm tra: bão A còn là xoáy ở 24 và 48 h; bão B ở 24 h
    diem = pd.DataFrame({"sid": ["A", "A", "B"], "t0": [t] * 3, "lead_h": [24, 48, 24]})
    tr = pd.DataFrame({"model": ["M", "M", "M"], "sid": ["A", "A", "A"], "t0": [t] * 3, "lead_h": [0, 24, 48],
                       "lat": [10.0, 11.0, np.nan], "lon": [130.0, 129.0, np.nan]})
    k = ty_le_bam(diem, tr)
    # B không có hàng nào của M (mô hình không chạy cho B) nên không vào mẫu số; A mất dấu ở 48 h
    assert k.set_index("lead_h").loc[24, ["n", "bam"]].tolist() == [1, 1.0]
    assert k.set_index("lead_h").loc[48, ["n", "bam"]].tolist() == [1, 0.0]
