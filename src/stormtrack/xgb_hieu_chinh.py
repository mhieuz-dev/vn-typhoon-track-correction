"""Đối chứng B5: XGBoost học độ dịch (km đông, bắc) cần cộng vào vị trí Pangu ở từng hạn, trong kiểm định chéo lồng
(siêu tham số chọn bằng bỏ một mùa bên trong các mùa train của lần ngoài, không nhìn mùa giữ lại)."""
import numpy as np
import pandas as pd
import xgboost as xgb

from stormtrack.cv import folds, folds_tang
from stormtrack.dac_trung_vo_huong import COT_DAC_TRUNG
from stormtrack.geo import dich_km, great_circle_km

# API gốc xgboost.train (không cần scikit-learn): eta = learning_rate, nthread = n_jobs, seed = random_state
CO_DINH = dict(objective="reg:squarederror", eta=0.05, subsample=0.8, colsample_bytree=0.8,
               reg_lambda=1.0, tree_method="hist", nthread=4, seed=0)
# lưới chốt trước khi chạy (plans/2026-10-30-buoc4-doi-chung-b2-b5.md), không mở rộng sau khi xem kết quả
LUOI = [{"max_depth": d, "n_estimators": n, "min_child_weight": w}
        for d in (2, 3, 4) for n in (100, 300) for w in (5, 20)]
# GraphCast không có năm 2021: "thiếu GraphCast" ở 2021 nghĩa là không có mô hình, ở 2022-2025 là mất dấu, và trong
# train nó thành dấu hiệu nhận ra mùa 2021. Mô hình chính bỏ đặc trưng GraphCast; bản đủ (X_COLS_G) chỉ dùng cho độ nhạy
# 2022-2025.
X_COLS_G = list(COT_DAC_TRUNG)
X_COLS = [c for c in COT_DAC_TRUNG if c not in ("g_de", "g_dn", "do_tan")]


def _khop(train, params, cols):
    """Hai mô hình (đông, bắc) cùng một bộ siêu tham số trên các dòng đã có mục tiêu, đặc trưng cols."""
    p = {**CO_DINH, "max_depth": params["max_depth"], "min_child_weight": params["min_child_weight"]}
    return tuple(xgb.train(p, xgb.DMatrix(train[cols], label=train[y]), num_boost_round=params["n_estimators"])
                 for y in ("de_km", "dn_km"))


def _vi_tri(models, df, cols):
    """Vị trí Pangu (dựng lại từ lat0, lon0, p_de, p_dn) dịch theo độ dịch dự đoán."""
    pla, plo = dich_km(df.lat0, df.lon0, df.p_de, df.p_dn)
    d = xgb.DMatrix(df[cols])
    de, dn = (m.predict(d) for m in models)
    return dich_km(pla, plo, de, dn), (pla, plo)


def _sai_so(models, df, cols):
    (la, lo), (pla, plo) = _vi_tri(models, df, cols)
    tla, tlo = dich_km(pla, plo, df.de_km, df.dn_km)
    return great_circle_km(la, lo, tla, tlo)


def _chon_va_du_bao(train, test, cols, chi_wp=False):
    """Chọn bộ siêu tham số có sai số great-circle trung bình nhỏ nhất gộp mọi mùa bỏ ra bên trong train, khớp
    lại trên toàn train, dự báo mọi dòng test (kể cả dòng không có mục tiêu)."""
    tr = train.dropna(subset=["de_km", "dn_km"])
    cham = tr.basin == "WP" if chi_wp else pd.Series(True, index=tr.index)
    best = None
    for params in LUOI:
        errs = np.concatenate([_sai_so(_khop(tr[tr.season != s], params, cols), tr[(tr.season == s) & cham], cols)
                               for s in sorted(tr[cham].season.unique())])
        if best is None or errs.mean() < best[1]:
            best = (params, float(errs.mean()))
    models = _khop(tr, best[0], cols)
    (la, lo), _ = _vi_tri(models, test, cols)
    pred = pd.DataFrame({"model": "XGB", "sid": test.sid.values, "t0": test.t0.values,
                         "lead_h": test.lead_h.values, "lat": la, "lon": lo})
    return pred, {"params": best[0], "err_trong": best[1], "n_train": len(tr)}


def chay_xgb(bang, design, cols=None, tang=False, bang_test=None):
    """Quỹ đạo XGB (cột fold) và bảng siêu tham số đã chọn theo (fold, hạn) cho thiết kế "loso" hoặc "thoi_gian";
    cols mặc định X_COLS. Fold không có mẫu test (độ nhạy chỉ 2022-2025) thì bỏ qua. tang (bước 5b, bang có cột basin):
    chia bằng folds_tang và vòng chọn bên trong chỉ chấm WP. bang_test (bước 5c, perfect-prog): train trên bang (đầu vào
    best track) nhưng mẫu test lấy từ bang_test (đầu vào vận hành) theo đúng cách chia của nó."""
    cols = X_COLS if cols is None else cols
    chia = folds_tang if tang else folds
    preds, sel = [], []
    for lead, b in bang.groupby("lead_h"):
        bt = b if bang_test is None else bang_test[bang_test.lead_h == lead]
        te_bt = {name: te for name, _, te in chia(bt, design)}
        for name, tr, _ in chia(b, design):
            te = te_bt[name]
            if not te.any():
                continue
            pred, info = _chon_va_du_bao(b[tr], bt[te], cols, *([True] if tang else []))
            preds.append(pred.assign(fold=name))
            sel.append({"fold": name, "lead_h": lead, **info["params"], "err_trong": info["err_trong"],
                        "n_train": info["n_train"]})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(sel)
