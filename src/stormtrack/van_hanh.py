"""Đầu vào vận hành tại t0 từ a-deck ATCF mở (hurricanes.ral.ucar.edu/repository/data/adecks_open): dòng CARQ (nguồn
NCEP TCVitals) là vị trí, gió cực đại, khí áp và vị trí 12, 24 giờ trước mà trung tâm dự báo biết lúc phát tin, thay cho
best track chỉ hoàn thiện sau mùa bão. Các dòng dự báo khác (AVNX, UKM...) là dự báo vận hành để so sánh."""
import numpy as np
import pandas as pd

from stormtrack.dac_trung_vo_huong import MS
from stormtrack.geo import _east_north_km, great_circle_km
from stormtrack.ibtracs import BAN_CAU_NAM

KHOA = ["atcf_id", "dtg", "tech", "tau"]
NGHI_SAI_KM = 300.0   # CARQ cách best track quá xa thì nghi ghép nhầm mã, loại và xem tay


def _toa_do(s, am):
    s = s.str.strip()
    v = pd.to_numeric(s.str[:-1], errors="coerce") / 10
    return v, s.str[-1] == am


def doc_atcf(lines, atcf_id=None):
    """Các dòng a-deck thành bảng atcf_id, dtg, tech, tau, lat (độ, Nam âm), lon (0-360), vmax (kt), mslp (hPa).
    Một (tech, dtg, tau) có nhiều dòng: bán kính gió 34/50/64 kt, và với CARQ còn có luồng TCVitals phụ (kiểu bão "XX",
    luôn đứng trước, đôi khi gió, áp -999 và vị trí lệch tới 94 km). Quy tắc: ưu tiên dòng có kiểu bão khác "XX", trong
    cùng loại giữ dòng đầu (bản phát sớm nhất); chỉ có dòng XX thì dùng dòng XX đầu. vmax ngoài 1-250 kt, mslp ngoài
    850-1100 hPa là thiếu.
    atcf_id lấy theo tên file khi có (bão bán cầu Nam vắt qua năm mới), không thì ghép từ lưu vực, số hiệu, năm dtg."""
    rows = [(ln.split(",") + [""])[:11] for ln in lines if ln.count(",") >= 9]
    d = pd.DataFrame(rows, columns=["basin", "cy", "dtg", "x", "tech", "tau", "lat", "lon", "vmax", "mslp", "ty"])
    d = d.apply(lambda c: c.str.strip())
    d["dtg"] = pd.to_datetime(d.dtg, format="%Y%m%d%H")
    d["tau"] = d.tau.astype(int)
    lat, nam = _toa_do(d.lat, "S")
    lon, tay = _toa_do(d.lon, "W")
    d["lat"] = np.where(nam, -lat, lat)
    d["lon"] = np.where(tay, 360 - lon, lon)
    for c, (lo, hi) in {"vmax": (1, 250), "mslp": (850, 1100)}.items():   # ngoài khoảng vật lý (-999, dòng hỏng) là thiếu
        v = pd.to_numeric(d[c], errors="coerce")
        d[c] = v.where(v.between(lo, hi))
    assert d.lat.dropna().between(-90, 90).all() and d.lon.dropna().between(0, 360).all()
    d["atcf_id"] = atcf_id if atcf_id else d.basin + d.cy.str.zfill(2) + d.dtg.dt.year.astype(str)
    d = d.assign(_xx=d.ty == "XX").sort_values("_xx", kind="stable").drop_duplicates(KHOA).sort_index()
    return d[[*KHOA, "lat", "lon", "vmax", "mslp"]].reset_index(drop=True)


def carq_t0(adeck):
    """Một hàng mỗi (atcf_id, t0): CARQ tau 0 (lat, lon, vmax, pmin) và vị trí tau -12, -24. Thiếu dòng tau âm thì lấy
    tau 0 của chu kỳ t0 - 12 h, t0 - 24 h (cũng là thông tin đã biết tại t0)."""
    c = adeck[adeck.tech == "CARQ"]
    out = c[c.tau == 0][["atcf_id", "dtg", "lat", "lon", "vmax", "mslp"]].rename(
        columns={"dtg": "t0", "mslp": "pmin"})
    for h in (12, 24):
        cot = [f"lat_m{h}", f"lon_m{h}"]
        am = c[c.tau == -h][["atcf_id", "dtg", "lat", "lon"]].rename(
            columns={"dtg": "t0", "lat": cot[0], "lon": cot[1]})
        truoc = c[c.tau == 0][["atcf_id", "dtg", "lat", "lon"]].rename(columns={"lat": "la", "lon": "lo"})
        truoc = truoc.assign(t0=truoc.dtg + pd.Timedelta(hours=h)).drop(columns="dtg")
        out = out.merge(am, on=["atcf_id", "t0"], how="left").merge(truoc, on=["atcf_id", "t0"], how="left")
        thieu = out[cot[0]].isna()
        out.loc[thieu, cot[0]], out.loc[thieu, cot[1]] = out.loc[thieu, "la"], out.loc[thieu, "lo"]
        out = out.drop(columns=["la", "lo"])
    return out.reset_index(drop=True)


def atcf_id_tai_t0(ib, keys):
    """Mã ATCF của từng (sid, t0) theo đúng hàng IBTrACS tại t0 (bão đổi lưu vực thì đổi mã, ví dụ EP sang CP); hàng t0
    trống (IBTrACS ghi một dấu cách) thì lấy mã xuất hiện nhiều nhất của sid; sid không có mã nào thì NaN."""
    m = ib[["SID", "ISO_TIME", "USA_ATCF_ID"]].copy()
    m["atcf_id"] = m.USA_ATCF_ID.astype(str).str.strip().replace("", np.nan)
    m["t0"] = pd.to_datetime(m.ISO_TIME)
    hay = m.dropna(subset=["atcf_id"]).groupby("SID").atcf_id.agg(lambda s: s.value_counts().index[0])
    out = keys.merge(m[["SID", "t0", "atcf_id"]].rename(columns={"SID": "sid"}), on=["sid", "t0"], how="left")
    out["atcf_id"] = out.atcf_id.fillna(out.sid.map(hay))
    return out


def _lat_that(inits):
    nam = inits.basin.isin(BAN_CAU_NAM).to_numpy() if "basin" in inits else np.zeros(len(inits), bool)
    return np.where(nam, -inits.lat0, inits.lat0), nam


def ghep(inits, carq):
    """Gắn CARQ vào từng lần khởi tạo (cần cột atcf_id). lat0 của inits có thể đã lật gương (tầng mở rộng, cột basin):
    so khoảng cách bằng vĩ độ thật. Cột ly_do: ok, khong_atcf_id, khong_carq_t0, nghi_sai_id (cách best track trên
    NGHI_SAI_KM)."""
    c = carq.rename(columns={"lat": "lat0_op", "lon": "lon0_op", "vmax": "vmax_op", "pmin": "pmin_op"})
    out = inits.merge(c, on=["atcf_id", "t0"], how="left")
    lat_bt, _ = _lat_that(out)
    out["d_best_km"] = great_circle_km(lat_bt, out.lon0, out.lat0_op, out.lon0_op)
    out["ly_do"] = np.select([out.atcf_id.isna(), out.lat0_op.isna(), out.d_best_km > NGHI_SAI_KM],
                             ["khong_atcf_id", "khong_carq_t0", "nghi_sai_id"], "ok")
    return out


def dau_vao_op(g):
    """Bảng ghep thành inits vận hành: lat0, lon0 là CARQ (lật gương bán cầu Nam như lat_guong, cả vị trí quá khứ),
    giữ lat0_bt, lon0_bt (best track, chỉ dùng để dời ô ảnh cũ). Trả (inits_op, các hàng bị loại kèm ly_do)."""
    loai = g[g.ly_do != "ok"][["sid", "t0", "ly_do"]].reset_index(drop=True)
    op = g[g.ly_do == "ok"].copy()
    _, nam = _lat_that(op)
    dau = np.where(nam, -1.0, 1.0)
    op = op.rename(columns={"lat0": "lat0_bt", "lon0": "lon0_bt"})
    op["lat0"], op["lon0"] = dau * op.lat0_op, op.lon0_op
    for c in ["lat_m12", "lat_m24"]:
        op[c] = dau * op[c]
    return op.reset_index(drop=True), loai


def qua_khu_op(op, keys):
    """Cùng cột với dac_trung_vo_huong._qua_khu (gio0 và chuyển động 12 h, 24 h, m/s) nhưng từ CARQ đã lật gương."""
    out = keys.merge(op[["sid", "t0", "vmax_op", "lat0", "lon0", "lat_m12", "lon_m12", "lat_m24", "lon_m24"]],
                     on=["sid", "t0"], how="left")
    out["gio0"] = out.vmax_op
    for name, (la, lo), (lb, lb2) in (("12", ("lat_m12", "lon_m12"), ("lat0", "lon0")),
                                       ("24", ("lat_m24", "lon_m24"), ("lat_m12", "lon_m12"))):
        x, y = _east_north_km(out[la], out[lo], out[lb], out[lb2])
        out[f"u{name}"], out[f"v{name}"] = np.asarray(x) * MS, np.asarray(y) * MS
    return out[["sid", "t0", "gio0", "u12", "v12", "u24", "v24"]]


def aids(adeck, techs, ma_sid, leads):
    """Dự báo vận hành (tech trong techs) thành bảng quỹ đạo model, sid, t0, lead_h, lat, lon ở các hạn leads;
    ma_sid: atcf_id sang sid IBTrACS."""
    d = adeck[adeck.tech.isin(techs) & adeck.tau.isin(leads)].copy()
    d["sid"] = d.atcf_id.map(ma_sid)
    d = d.dropna(subset=["sid", "lat", "lon"])
    out = d.rename(columns={"tech": "model", "dtg": "t0", "tau": "lead_h"})
    return out[["model", "sid", "t0", "lead_h", "lat", "lon"]].reset_index(drop=True)


COT_OP = ["lat0_op", "lon0_op", "vmax_op", "pmin_op", "lat_m12", "lon_m12", "lat_m24", "lon_m24", "ly_do"]


def ap_op(inits, bang):
    """inits (tầng nào cũng được, lat0 có thể đã lật gương) nối với bảng ghep đã lưu (du_lieu/van_hanh/op_t0.csv,
    vĩ độ thật) theo (sid, t0) rồi qua dau_vao_op. Mẫu không có trong bảng: ly_do khong_trong_bang_op."""
    g = inits.merge(bang[["sid", "t0", *COT_OP]], on=["sid", "t0"], how="left")
    g["ly_do"] = g.ly_do.fillna("khong_trong_bang_op")
    return dau_vao_op(g)
