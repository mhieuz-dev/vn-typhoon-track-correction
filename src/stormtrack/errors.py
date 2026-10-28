"""Ghép quỹ đạo dự báo với best track và tổng hợp sai số."""
import numpy as np
import pandas as pd

from stormtrack.geo import along_cross_km, great_circle_km
from stormtrack.regions import in_scs, near_vn


def match_errors(tracks, storms):
    """Sai số tại đúng mốc t0 + lead_h; mốc không có trong best track thì bỏ (không ngoại suy)."""
    tr = tracks.dropna(subset=["lat", "lon"]).copy()
    tr["time"] = tr.t0 + pd.to_timedelta(tr.lead_h, unit="h")
    bt = storms[["sid", "time", "lat", "lon"]]
    prev = bt.assign(time=bt.time + pd.Timedelta(hours=6))
    m = tr.merge(bt, on=["sid", "time"], suffixes=("", "_obs"))
    m = m.merge(prev, on=["sid", "time"], how="left", suffixes=("", "_prev"))
    m["err_km"] = great_circle_km(m.lat, m.lon, m.lat_obs, m.lon_obs)
    m["along_km"], m["cross_km"] = along_cross_km(m.lat_prev, m.lon_prev, m.lat_obs, m.lon_obs, m.lat, m.lon)
    m["in_scs"] = in_scs(m.lat_obs, m.lon_obs)
    m["near_vn"] = near_vn(m.lat_obs, m.lon_obs)
    return m[["model", "sid", "t0", "lead_h", "err_km", "along_km", "cross_km", "in_scs", "near_vn"]]


def homogeneous(errs, models):
    """Giữ (sid, t0, lead_h) có đủ mọi mô hình trong models; mô hình vắng mặt làm tập rỗng."""
    errs = errs[errs.model.isin(models)]
    full = errs.groupby(["sid", "t0", "lead_h"]).model.transform("nunique") == len(set(models))
    return errs[full]


def summary(errs, by=("model", "lead_h"), n_boot=1000, seed=0, value="err_km"):
    """Trung bình của cột value (km) và khoảng tin cậy 95% bootstrap theo cơn bão; bỏ dòng NaN."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in errs.dropna(subset=[value]).groupby(list(by)):
        per = g.groupby("sid")[value].agg(["sum", "count"])
        idx = rng.integers(0, len(per), size=(n_boot, len(per)))
        boot = per["sum"].values[idx].sum(1) / per["count"].values[idx].sum(1)
        rows.append((*key, len(g), g[value].mean(), *np.percentile(boot, [2.5, 97.5])))
    return pd.DataFrame(rows, columns=[*by, "n", "mean_km", "ci_lo", "ci_hi"])


def paired_diff(errs, model_a, model_b, by=("lead_h",), n_boot=10000, seed=0):
    """Sai số A trừ B trên đúng các ca cả hai cùng có; CI 95% và p hai phía bằng bootstrap theo cơn bão.
    diff_km < 0 nghĩa là A tốt hơn B."""
    rng = np.random.default_rng(seed)
    w = errs[errs.model.isin([model_a, model_b])].pivot_table(
        index=["sid", "t0", *by], columns="model", values="err_km").dropna(subset=[model_a, model_b]).reset_index()
    w["d"] = w[model_a] - w[model_b]
    rows = []
    for key, g in w.groupby(list(by)):
        per = g.groupby("sid").d.agg(["sum", "count"])
        idx = rng.integers(0, len(per), size=(n_boot, len(per)))
        boot = per["sum"].values[idx].sum(1) / per["count"].values[idx].sum(1)
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        rows.append((*key, len(g), len(per), g[model_a].mean(), g[model_b].mean(), g.d.mean(),
                     *np.percentile(boot, [2.5, 97.5]), p))
    return pd.DataFrame(rows, columns=[*by, "n", "n_bao", "mean_a", "mean_b", "diff_km", "ci_lo", "ci_hi", "p"])
