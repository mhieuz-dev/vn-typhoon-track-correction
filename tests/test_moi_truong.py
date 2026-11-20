import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _load(name):
    p = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T0 = pd.Timestamp("2024-09-04 00:00")
INITS = pd.DataFrame({"sid": ["S1"], "name": ["YAGI"], "t0": [T0], "lat0": [18.0], "lon0": [120.0]})
TRACKS = pd.DataFrame({"model": ["PANG_v100", "PANG_v100", "GRAP_v100", "GRAP_v100"], "sid": "S1", "t0": T0,
                       "lead_h": [0, 24, 0, 24], "lat": [18.1, 19.5, 18.1, np.nan], "lon": [120.2, 116.0, 120.2, np.nan]})


def test_positions_lead0_uses_best_track():
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 0)
    assert len(p) == 1 and p.iloc[0].vi_tri == "best_t0"
    assert (p.iloc[0].lat, p.iloc[0].lon) == (18.0, 120.0)


def test_positions_lead_uses_model_forecast_not_best_track():
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 24).set_index("model")
    assert (p.loc["PANG_v100", "lat"], p.loc["PANG_v100", "lon"]) == (19.5, 116.0)
    assert p.loc["PANG_v100", "vi_tri"] == "PANG_v100"


def test_positions_lost_track_stays_nan():
    # GraphCast mất dấu ở 24 h: giữ NaN, không mượn vị trí mô hình khác
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 24).set_index("model")
    assert np.isnan(p.loc["GRAP_v100", "lat"]) and np.isnan(p.loc["GRAP_v100", "lon"])


def test_job_returns_none_on_unexpected_error(monkeypatch, tmp_path):
    # review 29/10: lỗi giải mã hay kiểm giá trị làm sập cả lượt chạy và bỏ kết quả của các t0 khác
    mod = _load("tai_moi_truong")

    def boom(*a, **k):
        raise ValueError("lưới lạ")

    monkeypatch.setattr(mod, "fetch_fields", boom)
    assert mod.job(T0, INITS, TRACKS, tmp_path) == (T0, None)


def test_positions_mark_storm_leaving_crop_box():
    # review 29/10: 24 % ca "mất dấu" là bão ra khỏi khung cắt 0-50N, 95-180E của dữ liệu nền, không phải mô hình mất bão
    mod = _load("tai_moi_truong")
    tr = pd.DataFrame({"model": "PANG_v100", "sid": "S1", "t0": T0, "lead_h": [0, 6, 12, 18, 24],
                       "lat": [44.0, 46.5, 48.75, np.nan, np.nan], "lon": [150.0, 152.0, 154.0, np.nan, np.nan]})
    tr2 = tr.assign(model="GRAP_v100", lat=[18.0, 18.5, np.nan, np.nan, np.nan], lon=[130.0, 130.0, np.nan, np.nan, np.nan])
    p = mod.positions(INITS, pd.concat([tr, tr2]), 24).set_index("model")
    assert p.loc["PANG_v100", "ly_do"] == "ra_khoi_khung" and p.loc["GRAP_v100", "ly_do"] == "mat_dau"


def test_positions_row_for_model_without_file():
    # minor 7: mô hình không có file ở t0 thì không có dòng nào; phải có dòng "khong_file" để phép ghép không lặng lẽ bỏ
    p = _load("tai_moi_truong").positions(INITS, TRACKS, 24).set_index("model")
    assert p.loc["FOUR_v200", "ly_do"] == "khong_file" and np.isnan(p.loc["FOUR_v200", "lat"])


def _fake_ds():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import test_flow
    return test_flow._ds({p: 5.0 for p in test_flow.LEVELS}, {p: -3.0 for p in test_flow.LEVELS})


def test_job_statuses(monkeypatch, tmp_path):
    # minor 13: các nhánh missing / mat_dau / ok của job() chưa có test
    mod = _load("tai_moi_truong")
    monkeypatch.setattr(mod, "LEADS", (0, 24))
    monkeypatch.setattr(mod, "fetch_fields", lambda t0, lead: _fake_ds() if lead == 0 else None)
    _, df = mod.job(T0, INITS, TRACKS, tmp_path)
    s = df.set_index(["lead_h", "model"]).trang_thai
    assert s[(0, "best")] == "ok" and s[(24, "PANG_v100")] == "missing" and s[(24, "GRAP_v100")] == "missing"
    monkeypatch.setattr(mod, "fetch_fields", lambda t0, lead: _fake_ds())
    _, df = mod.job(T0, INITS, TRACKS, tmp_path)
    s = df.set_index(["lead_h", "model"]).trang_thai
    assert s[(24, "PANG_v100")] == "ok" and s[(24, "GRAP_v100")] == "mat_dau" and s[(24, "FOUR_v200")] == "khong_file"


def test_job_chi_han0_nhan_op(tmp_path):
    # bước 5c: tính lại riêng hạn 0 quanh vị trí CARQ, nhãn "op", chỉ tải trường hạn 0
    mod = _load("tai_moi_truong")
    goi = []
    lay = lambda t0, lead: goi.append(lead) or _fake_ds()
    _, df = mod.job(T0, INITS, TRACKS, tmp_path, lay=lay, leads=(0,), nhan0="op")
    assert goi == [0] and df.model.tolist() == ["op"] and df.vi_tri.tolist() == ["op_t0"]
    assert df.trang_thai.tolist() == ["ok"]
    d = np.load(tmp_path / f"S1_{T0:%Y%m%d%H}.npz")
    assert d.files == ["lead_0"]


def test_phien_nho_tai_mot_lan_moi_khoang_byte(monkeypatch):
    import requests
    mod = _load("tai_moi_truong_op")
    goi = []
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: goi.append((url, kw)) or f"resp{len(goi)}")
    p = mod.PhienNho()
    a = p.get("u", headers={"Range": "bytes=0-9"}, timeout=1)
    b = p.get("u", headers={"Range": "bytes=0-9"}, timeout=1)
    c = p.get("u", headers={"Range": "bytes=10-19"})
    d = p.get("u.idx", timeout=1)
    assert a == b == "resp1" and c == "resp2" and d == "resp3" and len(goi) == 3
