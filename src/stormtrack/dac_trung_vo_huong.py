"""Bảng đặc trưng vô hướng cho đối chứng B5 (XGBoost hiệu chỉnh Pangu): mọi đại lượng biết được tại t0."""
import numpy as np
import pandas as pd

from stormtrack.cv import them_mua
from stormtrack.doi_chung import sai_lech_km
from stormtrack.fetch import MODELS
from stormtrack.geo import _east_north_km, great_circle_km, trung_binh_vi_tri, wrap_lon
from stormtrack.lech_gio import lech_gio, motion

PANGU = "PANG_v100"
MOI_TRUONG = ("steer_u", "steer_v", "venti_u", "venti_v", "shear_u", "shear_v")
COT_DAC_TRUNG = (
    "lat0", "lon0", "gio0", "doy_sin", "doy_cos", "u12", "v12", "u24", "v24",
    "p_de", "p_dn", "p_mv_u", "p_mv_v", "p_pmin0", "p_pminL",
    "g_de", "g_dn", "f_de", "f_dn", "do_tan", "do_tan_pf",
    *(f"{c.split('_')[0]}0_{c.split('_')[1]}" for c in MOI_TRUONG),
    *(f"{c.split('_')[0]}L_{c.split('_')[1]}" for c in MOI_TRUONG),
    "lechL_u", "lechL_v",
)
MS = 1000 / (12 * 3600)
# Bước 5c, NET sửa mô hình nền khác Pangu: hai ô "g", "f" là hai mô hình còn lại trừ nền; độ tản "pf" là nền với ô "f"
# (mô hình có ở mọi mùa của tầng: GraphCast không có 2021, D1 không có GraphCast).
KHAC = {PANGU: ("GRAP_v100", "FOUR_v200"), "GRAP_v100": (PANGU, "FOUR_v200"), "FOUR_v200": ("GRAP_v100", PANGU)}


def _qua_khu(storms, keys):
    """gio0 tại t0 và chuyển động best track 12 h (t0 - 12 h tới t0) và (t0 - 24 h tới t0 - 12 h), m/s."""
    pos = storms[["sid", "time", "lat", "lon"]]
    out = keys.merge(storms[["sid", "time", "wind"]].rename(columns={"time": "t0", "wind": "gio0"}),
                     on=["sid", "t0"], how="left")
    for h in (0, 12, 24):
        p = pos.rename(columns={"time": "t0", "lat": f"la{h}", "lon": f"lo{h}"})
        out = out.merge(p.assign(t0=p.t0 + pd.Timedelta(hours=h)), on=["sid", "t0"], how="left")
    for name, a, b in (("12", 12, 0), ("24", 24, 12)):
        x, y = _east_north_km(out[f"la{a}"], out[f"lo{a}"], out[f"la{b}"], out[f"lo{b}"])
        out[f"u{name}"], out[f"v{name}"] = np.asarray(x) * MS, np.asarray(y) * MS
    return out[["sid", "t0", "gio0", "u12", "v12", "u24", "v24"]]


def _do_tan(tr_L):
    """Khoảng cách trung bình (km) của các mô hình còn bám tới trung bình cầu của chúng; NaN khi dưới 2 mô hình."""
    rows = []
    for (sid, t0), g in tr_L.dropna(subset=["lat", "lon"]).groupby(["sid", "t0"]):
        if len(g) >= 2:
            la, lo = trung_binh_vi_tri(g.lat, g.lon)
            rows.append((sid, t0, float(great_circle_km(g.lat, g.lon, la, lo).mean())))
    out = pd.DataFrame(rows, columns=["sid", "t0", "do_tan"])
    # bảng rỗng (không ca nào đủ 2 mô hình) vẫn phải ghép được theo t0
    return out.astype({"t0": tr_L.t0.dtype})


def _moi_truong(env, model, lead, suffix):
    e = env[(env.model == model) & (env.lead_h == lead)]
    return e[["sid", "t0", *MOI_TRUONG]].rename(
        columns={c: f"{c.split('_')[0]}{suffix}_{c.split('_')[1]}" for c in MOI_TRUONG})


def bang_dac_trung(inits, tracks, env, storms, lead_h, qua_khu=None, nen=PANGU):
    """Một dòng mỗi (sid, t0) mà Pangu còn bám ở lead_h: khoá, season, COT_DAC_TRUNG, mục tiêu de_km, dn_km (vị trí
    thật trừ Pangu, km đông/bắc; NaN khi không có điểm best track "tc" ở t0 + lead_h). qua_khu: bảng sid, t0, gio0,
    u12, v12, u24, v24 tính sẵn (đầu vào vận hành từ CARQ); None thì lấy từ best track như cũ. nen: mô hình được sửa
    (mặc định Pangu; tên cột p_* giữ nguyên nhưng là của nền)."""
    pg = tracks[tracks.model == nen]
    pL = pg[(pg.lead_h == lead_h)].dropna(subset=["lat", "lon"])
    b = them_mua(inits[["sid", "t0", "lat0", "lon0"]], storms).merge(pL[["sid", "t0", "lat", "lon", "pmin_hpa"]],
                                                                     on=["sid", "t0"])
    b = b.rename(columns={"pmin_hpa": "p_pminL"}).assign(lead_h=lead_h, lon0=lambda d: wrap_lon(d.lon0))
    doy = b.t0.dt.day_of_year.to_numpy(float)
    b["doy_sin"], b["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    qk = _qua_khu(storms, b[["sid", "t0"]]) if qua_khu is None else qua_khu
    b = b.merge(qk[["sid", "t0", "gio0", "u12", "v12", "u24", "v24"]], on=["sid", "t0"], how="left")
    x, y = _east_north_km(b.lat0, b.lon0, b.lat, b.lon)
    b["p_de"], b["p_dn"] = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mv = motion(pg)
    b = b.merge(mv[mv.lead_h == lead_h][["sid", "t0", "mv_u", "mv_v"]].rename(
        columns={"mv_u": "p_mv_u", "mv_v": "p_mv_v"}), on=["sid", "t0"], how="left")
    b = b.merge(pg[pg.lead_h == 0][["sid", "t0", "pmin_hpa"]].rename(columns={"pmin_hpa": "p_pmin0"}),
                on=["sid", "t0"], how="left")
    trL = tracks[tracks.model.isin(MODELS) & (tracks.lead_h == lead_h)]
    for model, p in zip(KHAC[nen], ("g", "f")):
        o = trL[trL.model == model][["sid", "t0", "lat", "lon"]].rename(columns={"lat": "la_o", "lon": "lo_o"})
        b = b.merge(o, on=["sid", "t0"], how="left")
        x, y = _east_north_km(b.lat, b.lon, b.la_o, b.lo_o)
        b[f"{p}_de"], b[f"{p}_dn"] = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        b = b.drop(columns=["la_o", "lo_o"])
    b = b.merge(_do_tan(trL), on=["sid", "t0"], how="left")
    # GraphCast không có năm 2021, nên độ phân tán dùng cho mô hình chính chỉ lấy Pangu và FourCastNet để cùng nghĩa
    # ở mọi mùa
    pf = _do_tan(trL[trL.model.isin([nen, KHAC[nen][1]])]).rename(columns={"do_tan": "do_tan_pf"})
    b = b.merge(pf, on=["sid", "t0"], how="left")
    b = b.merge(_moi_truong(env, "best", 0, "0"), on=["sid", "t0"], how="left")
    b = b.merge(_moi_truong(env, nen, lead_h, "L"), on=["sid", "t0"], how="left")
    lg = lech_gio(mv[(mv.model == nen) & (mv.lead_h == lead_h)], env)
    b = b.merge(lg[["sid", "t0", "dv_u", "dv_v"]].rename(columns={"dv_u": "lechL_u", "dv_v": "lechL_v"}),
                on=["sid", "t0"], how="left")
    tgt = sai_lech_km(pL.assign(model=nen), storms)[["sid", "t0", "de_km", "dn_km"]]
    b = b.merge(tgt, on=["sid", "t0"], how="left")
    return b[["sid", "t0", "lead_h", "season", *COT_DAC_TRUNG, "de_km", "dn_km"]].reset_index(drop=True)
