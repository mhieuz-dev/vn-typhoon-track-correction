import numpy as np
import pandas as pd
import pytest

from stormtrack.dac_trung_vo_huong import _qua_khu
from stormtrack.van_hanh import aids, atcf_id_tai_t0, carq_t0, dau_vao_op, doc_atcf, ghep, qua_khu_op

T0 = pd.Timestamp("2024-08-22 00:00")
H = pd.Timedelta(hours=1)


def _dong(dtg, tech, tau, lat, lon, vmax=30, mslp=1005, rad=34, basin="WP", cy=11, ty="XX"):
    return (f"{basin}, {cy:02d}, {dtg:%Y%m%d%H}, 01, {tech}, {tau:3d}, {lat}, {lon}, {vmax:3d}, {mslp:4d}, {ty},"
            f"  {rad}, NEQ,    0,    0,    0,    0, 1011,  135,  40,   0,   0,   W,   0,   X, 305,  10,  ELEVEN, S")


def test_doc_atcf_vi_do_kinh_do_va_bo_trung_rad():
    lines = [
        _dong(T0, "CARQ", 0, "170N", "1428E", rad=34),
        _dong(T0, "CARQ", 0, "170N", "1428E", rad=50),   # dòng bán kính 50 kt trùng khoá, phải bỏ
        _dong(T0, "CARQ", -12, "123S", "1799W"),
        _dong(T0, "AVNX", 24, "185N", "0805W", vmax=0, mslp=0),
    ]
    d = doc_atcf(lines)
    assert len(d) == 3
    r = d.set_index(["tech", "tau"])
    assert r.loc[("CARQ", 0), "lat"] == pytest.approx(17.0)
    assert r.loc[("CARQ", 0), "lon"] == pytest.approx(142.8)
    assert r.loc[("CARQ", -12), "lat"] == pytest.approx(-12.3)
    assert r.loc[("CARQ", -12), "lon"] == pytest.approx(180.1)
    assert r.loc[("AVNX", 24), "lon"] == pytest.approx(279.5)
    assert np.isnan(r.loc[("AVNX", 24), "vmax"]) and np.isnan(r.loc[("AVNX", 24), "mslp"])
    assert (d.atcf_id == "WP112024").all() and (d.dtg == T0).all()


def test_doc_atcf_uu_tien_ban_ghi_chuan_va_bo_999():
    # WP022021 2021-04-16 00Z: dòng TCVitals phụ kiểu "XX" đứng trước, gió và áp -999; bản ghi chuẩn (TY) sau đó 75 kt
    lines = [
        _dong(T0, "CARQ", 0, "088N", "1346E", vmax=-999, mslp=-999, ty="XX"),
        _dong(T0, "CARQ", 0, "88N", "1346E", vmax=75, mslp=978, ty="TY"),
        _dong(T0, "CARQ", 0, "89N", "1350E", vmax=80, mslp=975, ty="TY"),       # bản chuẩn sửa lại sau: giữ bản đầu
        _dong(T0, "CARQ", -12, "085N", "1352E", vmax=-999, mslp=-999, ty="XX"),  # chỉ có XX thì vẫn dùng, -999 là thiếu
    ]
    r = doc_atcf(lines).set_index("tau")
    assert (r.loc[0, "lat"], r.loc[0, "lon"], r.loc[0, "vmax"], r.loc[0, "mslp"]) == pytest.approx((8.8, 134.6, 75, 978))
    assert r.loc[-12, "lat"] == pytest.approx(8.5)
    assert np.isnan(r.loc[-12, "vmax"]) and np.isnan(r.loc[-12, "mslp"])
    hong = doc_atcf([_dong(T0, "UKM", 48, "286S", "658E", vmax=47, mslp=99)])   # dòng hỏng thật trong SH132023
    assert hong.vmax.iloc[0] == 47 and np.isnan(hong.mslp.iloc[0])


def test_doc_atcf_ma_tu_ten_file_thang_nam():
    # bão bán cầu Nam: mã ATCF lấy theo tên file chứ không theo năm của dtg
    d = doc_atcf([_dong(pd.Timestamp("2024-12-30 00:00"), "CARQ", 0, "150S", "1200E", basin="SH", cy=5)],
                 atcf_id="SH052025")
    assert d.atcf_id.iloc[0] == "SH052025"


def test_carq_t0_qua_khu_va_du_phong_chu_ky_truoc():
    lines = [
        _dong(T0 - 24 * H, "CARQ", 0, "150N", "1450E", vmax=25),
        _dong(T0 - 12 * H, "CARQ", 0, "160N", "1440E", vmax=30),
        _dong(T0, "CARQ", 0, "170N", "1430E", vmax=35, mslp=1000),
        _dong(T0, "CARQ", -12, "161N", "1441E"),   # có tau -12 tại t0 thì ưu tiên
    ]
    c = carq_t0(doc_atcf(lines)).set_index(["atcf_id", "t0"])
    r = c.loc[("WP112024", T0)]
    assert (r.lat, r.lon, r.vmax, r.pmin) == pytest.approx((17.0, 143.0, 35, 1000))
    assert (r.lat_m12, r.lon_m12) == pytest.approx((16.1, 144.1))
    assert (r.lat_m24, r.lon_m24) == pytest.approx((15.0, 145.0))   # dự phòng: tau 0 của chu kỳ t0 - 24 h
    assert np.isnan(c.loc[("WP112024", T0 - 24 * H)].lat_m12)


def _ib(rows):
    return pd.DataFrame(rows, columns=["SID", "ISO_TIME", "USA_ATCF_ID"])


def test_atcf_id_tai_t0_theo_hang_va_du_phong():
    ib = _ib([
        ("S1", "2024-08-21 12:00:00", " "),
        ("S1", "2024-08-22 00:00:00", "EP092024"),
        ("S1", "2024-08-23 00:00:00", "CP012024"),   # đổi lưu vực: theo đúng hàng t0
        ("S1", "2024-08-23 12:00:00", "CP012024"),
        ("S2", "2024-08-22 00:00:00", " "),
        ("S2", "2024-08-22 06:00:00", "WP112024"),
        ("S3", "2024-08-22 00:00:00", " "),
    ])
    keys = pd.DataFrame({"sid": ["S1", "S1", "S2", "S3"],
                         "t0": [T0, T0 + 24 * H, T0, T0]})
    out = atcf_id_tai_t0(ib, keys)
    assert out.atcf_id.tolist()[:3] == ["EP092024", "CP012024", "WP112024"]
    assert pd.isna(out.atcf_id.iloc[3])


def _carq(lat=17.0, lon=143.0):
    return pd.DataFrame({"atcf_id": ["WP112024"], "t0": [T0], "lat": [lat], "lon": [lon], "vmax": [35.0],
                         "pmin": [1000.0], "lat_m12": [16.0], "lon_m12": [144.0], "lat_m24": [15.0],
                         "lon_m24": [145.0]})


def test_ghep_ly_do_loai():
    inits = pd.DataFrame({"sid": ["A", "B", "C", "D"], "t0": [T0, T0, T0, T0 + 12 * H],
                          "lat0": [17.1, 17.0, 17.0, 17.0], "lon0": [143.0, 143.0, 143.0, 143.0],
                          "atcf_id": ["WP112024", None, "WP112024", "WP112024"]})
    inits.loc[2, "lat0"] = 21.0   # cách CARQ khoảng 445 km: nghi ghép nhầm mã
    g = ghep(inits, _carq()).set_index("sid")
    assert g.loc["A", "ly_do"] == "ok"
    assert g.loc["A", "d_best_km"] == pytest.approx(11.1, abs=0.2)
    assert g.loc["B", "ly_do"] == "khong_atcf_id"
    assert g.loc["C", "ly_do"] == "nghi_sai_id"
    assert g.loc["D", "ly_do"] == "khong_carq_t0"


def test_ghep_ban_cau_nam_so_sanh_bang_vi_do_that():
    # inits tầng mở rộng đã lật gương: lat0 15 của bão SI là 15S thật
    inits = pd.DataFrame({"sid": ["A"], "t0": [T0], "lat0": [15.0], "lon0": [60.0], "basin": ["SI"],
                          "atcf_id": ["SH052025"]})
    c = _carq(lat=-15.0, lon=60.0).assign(atcf_id="SH052025")
    g = ghep(inits, c)
    assert g.ly_do.iloc[0] == "ok" and g.d_best_km.iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_dau_vao_op_thay_vi_tri_va_lat_guong():
    inits = pd.DataFrame({"sid": ["A", "B", "C"], "t0": [T0] * 3, "lat0": [17.1, 15.0, 17.0],
                          "lon0": [143.0, 60.0, 143.0], "basin": ["WP", "SI", "WP"],
                          "atcf_id": ["WP112024", "SH052025", None]})
    c = pd.concat([_carq(), _carq(lat=-15.2, lon=60.1).assign(atcf_id="SH052025",
                                                              lat_m12=-14.0, lat_m24=-13.0)])
    op, loai = dau_vao_op(ghep(inits, c))
    op = op.set_index("sid")
    assert op.loc["A", "lat0"] == pytest.approx(17.0) and op.loc["A", "lat0_bt"] == pytest.approx(17.1)
    assert op.loc["B", "lat0"] == pytest.approx(15.2) and op.loc["B", "lat_m12"] == pytest.approx(14.0)
    assert loai.sid.tolist() == ["C"] and loai.ly_do.tolist() == ["khong_atcf_id"]


def test_qua_khu_op_trung_qua_khu_best_khi_carq_bang_best():
    storms = pd.DataFrame({"sid": ["A"] * 3, "time": [T0 - 24 * H, T0 - 12 * H, T0],
                           "lat": [15.0, 16.0, 17.0], "lon": [145.0, 144.0, 143.0], "wind": [25.0, 30.0, 35.0]})
    keys = pd.DataFrame({"sid": ["A"], "t0": [T0]})
    op = pd.DataFrame({"sid": ["A"], "t0": [T0], "lat0": [17.0], "lon0": [143.0], "vmax_op": [35.0],
                       "lat_m12": [16.0], "lon_m12": [144.0], "lat_m24": [15.0], "lon_m24": [145.0]})
    a = _qua_khu(storms, keys).iloc[0]
    b = qua_khu_op(op, keys).iloc[0]
    for c in ["gio0", "u12", "v12", "u24", "v24"]:
        assert b[c] == pytest.approx(a[c])


def test_aids_ra_dang_quy_dao():
    lines = [_dong(T0, "AVNX", L, "170N", "1430E") for L in (0, 24, 48, 36)] + [_dong(T0, "UKM", 24, "171N", "1431E")]
    d = doc_atcf(lines)
    out = aids(d, techs=("AVNX",), ma_sid={"WP112024": "S1"}, leads=(24, 48))
    assert out.columns.tolist() == ["model", "sid", "t0", "lead_h", "lat", "lon"]
    assert sorted(out.lead_h) == [24, 48] and (out.model == "AVNX").all() and (out.sid == "S1").all()


def test_ap_op_tu_bang_ghep_luu_san():
    # bảng op_t0.csv lưu theo (sid, t0) ở vĩ độ thật; mẫu không có trong bảng bị loại với lý do riêng
    from stormtrack.van_hanh import ap_op
    inits = pd.DataFrame({"sid": ["A", "B", "Z"], "t0": [T0] * 3, "lat0": [17.1, 15.0, 10.0],
                          "lon0": [143.0, 60.0, 130.0], "basin": ["WP", "SI", "WP"]})
    bang = pd.DataFrame({"sid": ["A", "B"], "t0": [T0] * 2, "lat0_op": [17.0, -15.2], "lon0_op": [143.0, 60.1],
                         "vmax_op": [35.0, 40.0], "pmin_op": [1000.0, 995.0], "lat_m12": [16.0, -14.0],
                         "lon_m12": [144.0, 60.0], "lat_m24": [15.0, -13.0], "lon_m24": [145.0, 60.0],
                         "ly_do": ["ok", "ok"]})
    op, loai = ap_op(inits, bang)
    op = op.set_index("sid")
    assert op.loc["A", "lat0"] == pytest.approx(17.0) and op.loc["B", "lat0"] == pytest.approx(15.2)
    assert op.loc["B", "lat_m24"] == pytest.approx(13.0)
    assert loai.sid.tolist() == ["Z"] and loai.ly_do.tolist() == ["khong_trong_bang_op"]
