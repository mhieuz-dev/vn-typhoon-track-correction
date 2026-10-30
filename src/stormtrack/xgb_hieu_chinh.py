"""Đối chứng B5: XGBoost học độ dịch (km đông, bắc) cần cộng vào vị trí Pangu ở từng hạn, trong kiểm định chéo lồng
(siêu tham số chọn bằng bỏ một mùa bên trong các mùa train của lần ngoài, không nhìn mùa giữ lại)."""
import numpy as np
import pandas as pd
import xgboost as xgb

from stormtrack.cv import folds
from stormtrack.dac_trung_vo_huong import COT_DAC_TRUNG
from stormtrack.geo import dich_km, great_circle_km

# API gốc xgboost.train (không cần scikit-learn): eta = learning_rate, nthread = n_jobs, seed = random_state
CO_DINH = dict(objective="reg:squarederror", eta=0.05, subsample=0.8, colsample_bytree=0.8,
               reg_lambda=1.0, tree_method="hist", nthread=4, seed=0)
# lưới chốt trước khi chạy (plans/2026-10-30-buoc4-doi-chung-b2-b5.md), không mở rộng sau khi xem kết quả
LUOI = [{"max_depth": d, "n_estimators": n, "min_child_weight": w}
        for d in (2, 3, 4) for n in (100, 300) for w in (5, 20)]
X_COLS = list(COT_DAC_TRUNG)


def _khop(train, params):
    """Hai mô hình (đông, bắc) cùng một bộ siêu tham số trên các dòng đã có mục tiêu."""
    p = {**CO_DINH, "max_depth": params["max_depth"], "min_child_weight": params["min_child_weight"]}
    return tuple(xgb.train(p, xgb.DMatrix(train[X_COLS], label=train[y]), num_boost_round=params["n_estimators"])
                 for y in ("de_km", "dn_km"))


def _vi_tri(models, df):
    """Vị trí Pangu (dựng lại từ lat0, lon0, p_de, p_dn) dịch theo độ dịch dự đoán."""
    pla, plo = dich_km(df.lat0, df.lon0, df.p_de, df.p_dn)
    d = xgb.DMatrix(df[X_COLS])
    de, dn = (m.predict(d) for m in models)
    return dich_km(pla, plo, de, dn), (pla, plo)


def _sai_so(models, df):
    (la, lo), (pla, plo) = _vi_tri(models, df)
    tla, tlo = dich_km(pla, plo, df.de_km, df.dn_km)
    return great_circle_km(la, lo, tla, tlo)


def _chon_va_du_bao(train, test):
    """Chọn bộ siêu tham số có sai số great-circle trung bình nhỏ nhất gộp mọi mùa bỏ ra bên trong train, khớp
    lại trên toàn train, dự báo mọi dòng test (kể cả dòng không có mục tiêu)."""
    tr = train.dropna(subset=["de_km", "dn_km"])
    best = None
    for params in LUOI:
        errs = np.concatenate([_sai_so(_khop(tr[tr.season != s], params), tr[tr.season == s])
                               for s in sorted(tr.season.unique())])
        if best is None or errs.mean() < best[1]:
            best = (params, float(errs.mean()))
    models = _khop(tr, best[0])
    (la, lo), _ = _vi_tri(models, test)
    pred = pd.DataFrame({"model": "XGB", "sid": test.sid.values, "t0": test.t0.values,
                         "lead_h": test.lead_h.values, "lat": la, "lon": lo})
    return pred, {"params": best[0], "err_trong": best[1], "n_train": len(tr)}


def chay_xgb(bang, design):
    """Quỹ đạo XGB (cột fold) và bảng siêu tham số đã chọn theo (fold, hạn) cho thiết kế "loso" hoặc "thoi_gian"."""
    preds, sel = [], []
    for lead, b in bang.groupby("lead_h"):
        for name, tr, te in folds(b, design):
            pred, info = _chon_va_du_bao(b[tr], b[te])
            preds.append(pred.assign(fold=name))
            sel.append({"fold": name, "lead_h": lead, **info["params"], "err_trong": info["err_trong"],
                        "n_train": info["n_train"]})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(sel)
