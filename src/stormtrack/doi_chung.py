"""Đối chứng không cần mạng (thiet_ke_paper.md mục 6): B2 trung bình đa mô hình, B3 trừ lệch trung bình của Pangu
theo hạn và vùng."""
import numpy as np
import pandas as pd

from stormtrack.cv import LEADS
from stormtrack.fetch import MODELS
from stormtrack.geo import _east_north_km, dich_km, trung_binh_vi_tri
from stormtrack.regions import in_scs

KEYS = ["sid", "t0", "lead_h"]
COLS = ["model", *KEYS, "lat", "lon"]


def consensus(tracks, members=MODELS, min_members=2):
    """Trung bình cầu vị trí các thành viên còn bám tại mỗi hạn trong LEADS; cần ít nhất min_members thành viên
    (như TVCN), không thì không có dự báo. Cột n_tv là số thành viên đã dùng."""
    t = tracks[tracks.model.isin(members) & tracks.lead_h.isin(LEADS)].dropna(subset=["lat", "lon"])
    rows = []
    for key, g in t.groupby(KEYS):
        if len(g) >= min_members:
            rows.append((*key, *trung_binh_vi_tri(g.lat, g.lon), len(g)))
    out = pd.DataFrame(rows, columns=[*KEYS, "lat", "lon", "n_tv"])
    return out.assign(model="CONS")[COLS + ["n_tv"]]


def sai_lech_km(tracks, storms):
    """de_km, dn_km: vị trí thật trừ vị trí dự báo (km đông, bắc tại vị trí dự báo) ở các điểm best track còn là
    xoáy thuận nhiệt đới (mẫu "tc"); điểm không có trong best track thì bỏ."""
    t = tracks.dropna(subset=["lat", "lon"])
    t = t.assign(time=t.t0 + pd.to_timedelta(t.lead_h, unit="h"))
    obs = storms[storms.tc.astype(bool)][["sid", "time", "lat", "lon"]]
    m = t.merge(obs, on=["sid", "time"], suffixes=("", "_obs"))
    de, dn = _east_north_km(m.lat, m.lon, m.lat_obs, m.lon_obs)
    return m[COLS].assign(de_km=np.asarray(de, dtype=float), dn_km=np.asarray(dn, dtype=float)).reset_index(drop=True)


def vung_t0(inits):
    """"scs" khi tâm best track tại t0 trong Biển Đông, "khac" khi ở phần còn lại của lưu vực."""
    return inits[["sid", "t0"]].assign(vung=np.where(in_scs(inits.lat0, inits.lon0), "scs", "khac"))


def lech_tb(train_err, min_storms=5):
    """Lệch trung bình (de_km, dn_km) theo (hạn, vùng), mỗi ca một trọng số. Ô có dưới min_storms cơn bão dùng
    trung bình cả hạn (nguon "ca_han") vì vài cơn bão cho trung bình quá nhiễu."""
    rows = []
    for lead, g in train_err.groupby("lead_h"):
        all_mean = g[["de_km", "dn_km"]].mean()
        for vung in ("scs", "khac"):
            c = g[g.vung == vung]
            n = c.sid.nunique()
            src, mean = ("vung", c[["de_km", "dn_km"]].mean()) if n >= min_storms else ("ca_han", all_mean)
            rows.append((lead, vung, mean.de_km, mean.dn_km, n, src))
    return pd.DataFrame(rows, columns=["lead_h", "vung", "de_km", "dn_km", "n_bao", "nguon"])


def tru_lech(pangu_tracks, inits, bang):
    """Dịch vị trí Pangu ở các hạn LEADS theo lệch trung bình của bang (khớp theo hạn và vùng lúc t0)."""
    t = pangu_tracks[pangu_tracks.lead_h.isin(LEADS)].dropna(subset=["lat", "lon"])
    t = t.merge(vung_t0(inits), on=["sid", "t0"]).merge(bang[["lead_h", "vung", "de_km", "dn_km"]],
                                                         on=["lead_h", "vung"])
    lat, lon = dich_km(t.lat, t.lon, t.de_km, t.dn_km)
    return t.assign(model="BIAS", lat=lat, lon=lon)[COLS].reset_index(drop=True)
