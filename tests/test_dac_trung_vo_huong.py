import numpy as np
import pandas as pd
import pytest

from stormtrack.dac_trung_vo_huong import COT_DAC_TRUNG, bang_dac_trung

T0 = pd.Timestamp("2024-09-04 00:00")
H = pd.Timedelta(hours=1)


def _storms(v_ms=5.0):
    # bão đi bắc v_ms m/s từ t0 - 24 h tới t0 + 120 h, vị trí 6 giờ một
    rows = []
    for k in range(-4, 21):
        rows.append(("S1", 2024, T0 + 6 * k * H, 15.0 + v_ms * 6 * 3.6 * k / 111.195, 115.0, 60.0, True))
    return pd.DataFrame(rows, columns=["sid", "season", "time", "lat", "lon", "wind", "tc"])


def _tracks(models=("PANG_v100", "GRAP_v100", "FOUR_v200"), lost=()):
    rows = []
    for i, m in enumerate(models):
        for L in range(0, 121, 6):
            lat, lon = 15.0 + 0.2 * L / 6, 115.0 + 0.1 * i
            if (m, L) in lost:
                lat = lon = np.nan
            rows.append((L, lat, lon, 990.0 - L / 10, m, "S1", T0))
    return pd.DataFrame(rows, columns=["lead_h", "lat", "lon", "pmin_hpa", "model", "sid", "t0"])


def _env(tracks):
    p = tracks[tracks.lead_h.isin([0, 24, 48, 72, 96, 120])]
    e = p.assign(vi_tri=p.model)[["sid", "t0", "lead_h", "model", "vi_tri", "lat", "lon"]]
    best = pd.DataFrame({"sid": ["S1"], "t0": [T0], "lead_h": [0], "model": ["best"], "vi_tri": ["best_t0"],
                         "lat": [15.0], "lon": [115.0]})
    e = pd.concat([best, e[e.lead_h > 0]], ignore_index=True)
    for c in ("steer_u", "steer_v", "venti_u", "venti_v", "shear_u", "shear_v"):
        e[c] = 1.0
    return e.assign(trang_thai="ok")


def _inits():
    return pd.DataFrame({"sid": ["S1"], "name": ["X"], "t0": [T0], "lat0": [15.0], "lon0": [115.0]})


def _bang(storms=None, tracks=None, lead=72):
    tr = _tracks() if tracks is None else tracks
    return bang_dac_trung(_inits(), tr, _env(tr), _storms() if storms is None else storms, lead)


def test_columns_order_and_keys():
    b = _bang()
    assert list(b.columns) == ["sid", "t0", "lead_h", "season", *COT_DAC_TRUNG, "de_km", "dn_km"]
    assert b.season.tolist() == [2024] and b.lead_h.tolist() == [72]


def test_no_future_best_track_leak():
    s = _storms()
    s2 = s.copy()
    later = s2.time > T0
    s2.loc[later, "lat"] += 5
    a, b = _bang(s), _bang(s2)
    pd.testing.assert_frame_equal(a[list(COT_DAC_TRUNG)], b[list(COT_DAC_TRUNG)])
    assert not np.isclose(a.dn_km.iloc[0], b.dn_km.iloc[0])


def test_missing_graphcast_is_nan():
    b = _bang(tracks=_tracks(models=("PANG_v100", "FOUR_v200")))
    assert len(b) == 1 and np.isnan(b.g_de.iloc[0]) and np.isnan(b.g_dn.iloc[0]) and np.isfinite(b.f_de.iloc[0])


def test_pangu_lost_drops_row():
    assert _bang(tracks=_tracks(lost={("PANG_v100", 72)})).empty


def test_past_motion():
    b = _bang()
    assert b.v12.iloc[0] == pytest.approx(5, abs=0.01) and b.u12.iloc[0] == pytest.approx(0, abs=0.01)
    s = _storms()
    b2 = _bang(storms=s[s.time >= T0 - 12 * H])
    assert np.isnan(b2.u24.iloc[0]) and np.isfinite(b2.u12.iloc[0])


def test_pangu_and_spread_values():
    b = _bang().iloc[0]
    assert b.p_dn == pytest.approx(0.2 * 12 * 111.195, rel=1e-3) and b.p_de == pytest.approx(0, abs=1e-6)
    assert b.p_pmin0 == pytest.approx(990) and b.p_pminL == pytest.approx(990 - 7.2)
    assert b.f_de == pytest.approx(0.2 * 111.195 * np.cos(np.radians(15 + 2.4)), rel=1e-2)
    assert b.do_tan > 0 and b.steer0_u == 1.0 and b.steerL_v == 1.0


def test_spread_without_graphcast():
    # 2021 không có GraphCast: đặc trưng độ phân tán chính phải cùng nghĩa ở mọi mùa, chỉ từ Pangu và FourCastNet
    tr = _tracks()
    full, no_g = _bang().iloc[0], _bang(tracks=tr[tr.model != "GRAP_v100"]).iloc[0]
    assert full.do_tan_pf == pytest.approx(no_g.do_tan_pf) and full.do_tan != pytest.approx(no_g.do_tan)


def test_no_leak_other_fields_after_t0():
    s = _storms()
    s2 = s.copy()
    later = s2.time > T0
    s2.loc[later, "lon"] += 7
    s2.loc[later, "wind"] = 10.0
    pd.testing.assert_frame_equal(_bang(s)[list(COT_DAC_TRUNG)], _bang(s2)[list(COT_DAC_TRUNG)])


def test_qua_khu_thay_the_duoc_bang_nguon_van_hanh():
    # đầu vào vận hành: gio0 và chuyển động quá khứ lấy từ CARQ chứ không từ best track
    tr = _tracks()
    qk = pd.DataFrame({"sid": ["S1"], "t0": [T0], "gio0": [45.0], "u12": [1.0], "v12": [2.0], "u24": [3.0],
                       "v24": [4.0]})
    b = bang_dac_trung(_inits(), tr, _env(tr), _storms(), 72, qua_khu=qk).iloc[0]
    assert (b.gio0, b.u12, b.v12, b.u24, b.v24) == (45.0, 1.0, 2.0, 3.0, 4.0)
    mac_dinh = _bang().iloc[0]
    assert b.de_km == pytest.approx(mac_dinh.de_km) and b.p_dn == pytest.approx(mac_dinh.p_dn)


def test_nen_graphcast_doi_moc_dich_va_cac_mo_hinh_khac():
    # NET sửa GraphCast: đích, p_*, môi trường hạn L tính theo GraphCast; ô "g" là Pangu trừ nền, ô "f" là FourCastNet
    tr = _tracks()
    g = bang_dac_trung(_inits(), tr, _env(tr), _storms(), 72, nen="GRAP_v100").iloc[0]
    p = _bang().iloc[0]
    k = 111.195 * np.cos(np.radians(15 + 2.4))
    assert g.de_km == pytest.approx(p.de_km - 0.1 * k, abs=0.5)
    assert g.p_de == pytest.approx(p.p_de + 0.1 * 111.195 * np.cos(np.radians(15)), abs=0.5)
    assert g.g_de == pytest.approx(-0.1 * k, abs=0.5) and g.f_de == pytest.approx(0.1 * k, abs=0.5)
    pf = bang_dac_trung(_inits(), tr, _env(tr), _storms(), 72, nen="FOUR_v200").iloc[0]
    assert pf.f_de == pytest.approx(-0.2 * k, abs=0.5) and pf.g_de == pytest.approx(-0.1 * k, abs=0.5)
