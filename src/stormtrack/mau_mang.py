"""Mẫu cho mạng hiệu chỉnh: mỗi (sid, t0) là ảnh Himawari, ô gió GFS theo hạn, đặc trưng vô hướng và đích (km đông,
bắc của vị trí thật trừ Pangu) ở 5 hạn. Mọi đầu vào chỉ dùng thông tin biết tại t0."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import LEADS
from stormtrack.dac_trung_vo_huong import PANGU, bang_dac_trung
from stormtrack.xgb_hieu_chinh import X_COLS

SST = ("sst_r2", "sst_r5")
_TINH_GOC = ("lat0", "lon0", "gio0", "doy_sin", "doy_cos", "u12", "v12", "u24", "v24", "p_pmin0")
COT_TINH = tuple(c for c in X_COLS if c in _TINH_GOC or c[:-2].endswith("0")) + SST
COT_HAN = tuple(c for c in X_COLS if c not in COT_TINH)
NAN_TOI_DA = 0.05   # khung Himawari có nan_frac lớn hơn coi là thiếu


@dataclass
class MauMang:
    khoa: pd.DataFrame      # sid, t0, season; n hàng
    anh: np.ndarray         # (n, 3, 128, 128) BT t0-6 h, t0-3 h, t0
    anh_thieu: np.ndarray   # (n, 3) 1 khi khung thiếu
    o: np.ndarray           # (n, 6, 16, 21, 21) hạn 0 quanh best track, hạn L quanh Pangu
    o_thieu: np.ndarray     # (n, 6)
    tinh: np.ndarray        # (n, len(cot_tinh))
    han: np.ndarray         # (n, 5, len(cot_han))
    dich: np.ndarray        # (n, 5, 2) km đông, bắc
    co_dich: np.ndarray     # (n, 5) bool
    pangu: np.ndarray       # (n, 5, 2) lat, lon của Pangu; NaN khi mất dấu
    cot_tinh: tuple = COT_TINH
    cot_han: tuple = COT_HAN


def _ten(sid, t0):
    return f"{sid}_{pd.Timestamp(t0):%Y%m%d%H}.npz"


def dich_anh(bt, dlat, dlon, res=0.04):
    """Dời ô ảnh (khung, 256, 256) trên lưới kinh vĩ đều res độ (hàng 0 ở phía bắc, himawari.crop_bt) sang tâm mới
    lệch dlat, dlon độ so với tâm cũ (đầu vào vận hành: CARQ trừ best track). Dải mép không có ảnh lấy giá trị mép
    (vài chục km ở rìa ô rộng khoảng 1.100 km), để khung không bị coi là thiếu."""
    dr, dc = int(round(dlat / res)), int(round(dlon / res))
    n_r, n_c = bt.shape[-2:]
    r = np.clip(np.arange(n_r) - dr, 0, n_r - 1)
    c = np.clip(np.arange(n_c) + dc, 0, n_c - 1)
    return bt[..., r[:, None], c[None, :]]


def _anh(path, lech=None):
    if not path.exists():
        return np.zeros((3, 128, 128), np.float32), np.ones(3, np.float32)
    d = np.load(path)
    bt = d["bt"].astype(np.float32)
    if lech is not None:
        bt = dich_anh(bt, *lech)
    bt = bt.reshape(3, 128, 2, 128, 2).mean(axis=(2, 4))
    thieu = (d["nan_frac"] > NAN_TOI_DA) | ~np.isfinite(bt).all(axis=(1, 2))
    bt[thieu] = np.nan
    return bt, thieu.astype(np.float32)


def _o(path, path0=None, nen=PANGU):
    """Ô gió hạn 0 và các hạn LEADS quanh mô hình nen; path0 (đầu vào vận hành) thay riêng ô hạn 0 bằng ô quanh CARQ."""
    o = np.full((6, 16, 21, 21), np.nan, np.float32)
    nguon = [(path, ["lead_0", *(f"{nen}_lead_{L}" for L in LEADS)])]
    if path0 is not None:
        nguon = [(path, [None, *nguon[0][1][1:]]), (path0, ["lead_0"])]
    for p, keys in nguon:
        if not p.exists():
            continue
        d = np.load(p)
        for i, k in enumerate(keys):
            if k is not None and k in d.files:
                o[i] = d[k]
    thieu = ~np.isfinite(o).all(axis=(1, 2, 3))
    o[thieu] = np.nan
    return o, thieu.astype(np.float32)


def dung_mau(inits, tracks, env, storms, sst, thu_muc_anh, thu_muc_o, thu_muc_o0=None, qua_khu=None, lech_anh=None,
             nen=PANGU):
    """Một mẫu mỗi (sid, t0) mà Pangu còn bám ở ít nhất một hạn trong LEADS. thu_muc_o0, qua_khu, lech_anh: đầu vào
    vận hành (ô gió hạn 0 quanh CARQ, gió và chuyển động quá khứ từ CARQ, bảng sid, t0, dlat, dlon để dời tâm ảnh từ
    best track sang CARQ); None thì như cũ. nen: mô hình được sửa (trường pangu là vị trí của nền)."""
    bang = pd.concat([bang_dac_trung(inits, tracks, env, storms, L, qua_khu=qua_khu, nen=nen) for L in LEADS],
                     ignore_index=True)
    bang = bang.merge(sst[["sid", "t0", *SST]], on=["sid", "t0"], how="left")
    khoa = bang[["sid", "t0", "season"]].drop_duplicates(["sid", "t0"]).sort_values(["t0", "sid"])
    khoa = khoa.reset_index(drop=True)
    n = len(khoa)
    idx = khoa.reset_index().merge(bang, on=["sid", "t0", "season"])
    tinh = idx.drop_duplicates("index").sort_values("index")[list(COT_TINH)].to_numpy(np.float32)
    han = np.full((n, len(LEADS), len(COT_HAN)), np.nan, np.float32)
    dich = np.full((n, len(LEADS), 2), np.nan, np.float32)
    pangu = np.full((n, len(LEADS), 2), np.nan, np.float32)
    pg = tracks[tracks.model == nen].set_index(["sid", "t0", "lead_h"])[["lat", "lon"]]
    for j, L in enumerate(LEADS):
        b = idx[idx.lead_h == L]
        han[b["index"], j] = b[list(COT_HAN)].to_numpy(np.float32)
        dich[b["index"], j] = b[["de_km", "dn_km"]].to_numpy(np.float32)
        keys = pd.MultiIndex.from_frame(b[["sid", "t0"]].assign(lead_h=L))
        pangu[b["index"], j] = pg.reindex(keys).to_numpy(np.float32)
    anh, anh_thieu, o, o_thieu = [], [], [], []
    lech = {} if lech_anh is None else {(r.sid, pd.Timestamp(r.t0)): (r.dlat, r.dlon) for r in lech_anh.itertuples()}
    for sid, t0 in zip(khoa.sid, khoa.t0):
        a, at = _anh(Path(thu_muc_anh) / _ten(sid, t0), lech.get((sid, pd.Timestamp(t0))))
        g, gt = _o(Path(thu_muc_o) / _ten(sid, t0), None if thu_muc_o0 is None else Path(thu_muc_o0) / _ten(sid, t0),
                   nen)
        anh.append(a), anh_thieu.append(at), o.append(g), o_thieu.append(gt)
    return MauMang(khoa, np.stack(anh), np.stack(anh_thieu), np.stack(o), np.stack(o_thieu), tinh, han, dich,
                   np.isfinite(dich).all(axis=2), pangu)


LUU_VUC_COT = tuple(f"lv_{b}" for b in ("EP", "NA", "NI", "SI", "SP", "WP"))
_NAM = ("SI", "SP")


def them_luu_vuc(mau, basin, era5):
    """Bước 5b: thêm vào đặc trưng tĩnh one-hot lưu vực, cờ khởi tạo ERA5, cờ thiếu ảnh (3 khung) và ô gió hạn 0; thêm
    vào đặc trưng theo hạn cờ thiếu ô gió (o_thieu_L) để mạng phân biệt ô thiếu với giá trị trung bình. Bán cầu Nam: sin,
    cos ngày trong năm đổi dấu (lệch nửa năm), các đại lượng khác đã lật gương lúc nạp."""
    basin = np.asarray(basin)
    tinh = mau.tinh.copy()
    nam = np.isin(basin, _NAM)
    for c in ("doy_sin", "doy_cos"):
        j = mau.cot_tinh.index(c)
        tinh[nam, j] = -tinh[nam, j]
    lv = np.stack([basin == c[3:] for c in LUU_VUC_COT], axis=1).astype(np.float32)
    them = np.concatenate([lv, np.asarray(era5, np.float32)[:, None], mau.anh_thieu, mau.o_thieu[:, :1]], axis=1)
    cot = (*LUU_VUC_COT, "khoi_tao_era5", "anh_thieu_0", "anh_thieu_1", "anh_thieu_2", "o_thieu_0")
    han = np.concatenate([mau.han, mau.o_thieu[:, 1:, None]], axis=2)
    return replace(mau, tinh=np.concatenate([tinh, them], axis=1).astype(np.float32), han=han.astype(np.float32),
                   cot_tinh=mau.cot_tinh + cot, cot_han=mau.cot_han + ("o_thieu_L",))


def _z(x, ref, axis):
    m, s = np.nanmean(ref, axis=axis, keepdims=True), np.nanstd(ref, axis=axis, keepdims=True)
    return np.nan_to_num((x - m) / np.where(s > 0, s, 1.0)).astype(np.float32)


def chuan_hoa(mau, train_mask):
    """Chuẩn hoá theo thống kê chỉ của hàng train; NaN thành 0 và thêm cột cờ thiếu (tên cột + "_thieu")."""
    tr = np.asarray(train_mask, bool)
    # Tính theo từng kênh, ghi đè tại chỗ: bản cũ tạo vài bản sao cả mảng (o khoảng 1,1 GB ở D2), RAM 16 GB bị tràn.
    o = mau.o.copy()
    o[mau.o_thieu > 0] = np.nan
    for k in range(o.shape[2]):
        v = o[:, :, k]
        ref = v[tr]
        m, sd = np.nanmean(ref), np.nanstd(ref)
        v -= m
        v /= sd if sd > 0 else 1
        np.nan_to_num(v, copy=False)
    anh = mau.anh.copy()
    anh[mau.anh_thieu > 0] = np.nan
    # Chỉ lấy hàng có ít nhất một khung ảnh: hàng thiếu cả ba khung toàn NaN, bỏ qua không đổi mean, std mà đỡ 1 GB.
    ref = anh[tr & (mau.anh_thieu < 1).any(axis=1)]
    m, sd = np.nanmean(ref), np.nanstd(ref)
    del ref
    anh -= m
    anh /= sd
    np.nan_to_num(anh, copy=False)
    tinh = np.concatenate([_z(mau.tinh, mau.tinh[tr], 0), np.isnan(mau.tinh).astype(np.float32)], axis=1)
    han_ref = mau.han[tr].reshape(-1, mau.han.shape[2])
    han = np.concatenate([_z(mau.han, han_ref[None], (0, 1)), np.isnan(mau.han).astype(np.float32)], axis=2)
    return replace(mau, anh=anh.astype(np.float32), o=o.astype(np.float32), tinh=tinh, han=han,
                   cot_tinh=mau.cot_tinh + tuple(f"{c}_thieu" for c in mau.cot_tinh),
                   cot_han=mau.cot_han + tuple(f"{c}_thieu" for c in mau.cot_han))


def loc_mau(mau, mask):
    """MauMang chỉ giữ các hàng mask (khoa đánh lại chỉ số)."""
    mask = np.asarray(mask, bool)
    mang = ("anh", "anh_thieu", "o", "o_thieu", "tinh", "han", "dich", "co_dich", "pangu")
    return replace(mau, khoa=mau.khoa[mask].reset_index(drop=True), **{k: getattr(mau, k)[mask] for k in mang})


def noi_mau(ds):
    """Nối các MauMang theo hàng (khoa đánh lại chỉ số); cột đặc trưng phải trùng tên và thứ tự."""
    if any(m.cot_tinh != ds[0].cot_tinh or m.cot_han != ds[0].cot_han for m in ds):
        raise ValueError("cột đặc trưng các tầng không trùng nhau")
    mang = ("anh", "anh_thieu", "o", "o_thieu", "tinh", "han", "dich", "co_dich", "pangu")
    return replace(ds[0], khoa=pd.concat([m.khoa for m in ds], ignore_index=True),
                   **{k: np.concatenate([getattr(m, k) for m in ds]) for k in mang})
