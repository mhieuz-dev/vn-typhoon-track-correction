import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bam_tam_mo_rong as B  # noqa: E402


def test_doc_quy_dao_giu_ma_luu_vuc_NA(tmp_path):
    """Hồi quy 03/11: pd.read_csv mặc định đọc mã lưu vực "NA" thành NaN, lần ghi nối sau sẽ xoá mất lưu vực."""
    p = tmp_path / "q.csv"
    pd.DataFrame({"model": ["PANG_v100"] * 2, "sid": ["a", "b"], "t0": ["2021-08-01 00:00"] * 2, "lead_h": [0, 0],
                  "lat": [15.0, None], "lon": [300.0, None], "basin": ["NA", "EP"]}).to_csv(p, index=False)
    d = B.doc_quy_dao(p)
    assert d.basin.tolist() == ["NA", "EP"] and d.lat.isna().tolist() == [False, True]
    assert pd.api.types.is_datetime64_any_dtype(d.t0)
