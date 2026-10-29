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


# Dưới ngưỡng này bootstrap theo cơn bão suy biến (1 cơn bão cho CI rộng 0), nên không báo CI.
MIN_STORMS = 5


def _boot_ci(per, n_boot, rng, min_storms):
    """CI 95% của tỉ số tổng theo cơn bão; per có cột sum, count (mỗi dòng một cơn bão)."""
    if len(per) < min_storms:
        return np.nan, np.nan
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    boot = per["sum"].values[idx].sum(1) / per["count"].values[idx].sum(1)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def _sign_flip_p(sums, n_perm, rng):
    """p hai phía của kiểm định đổi dấu theo cơn bão: chính xác khi <= 16 cơn bão, Monte Carlo khi nhiều hơn."""
    k = len(sums)
    obs = abs(sums.sum())
    if k <= 16:
        signs = 1 - 2 * ((np.arange(2**k)[:, None] >> np.arange(k)) & 1)
        return float((np.abs(signs @ sums) >= obs - 1e-9).mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    return float((1 + (np.abs(signs @ sums) >= obs - 1e-9).sum()) / (1 + n_perm))


def summary(errs, by=("model", "lead_h"), n_boot=1000, seed=0, value="err_km", min_storms=MIN_STORMS):
    """Trung bình của cột value (km), số cơn bão và CI 95% bootstrap theo cơn bão; bỏ dòng NaN.
    CI là NaN khi ít hơn min_storms cơn bão."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in errs.dropna(subset=[value]).groupby(list(by)):
        per = g.groupby("sid")[value].agg(["sum", "count"])
        rows.append((*key, len(g), len(per), g[value].mean(), *_boot_ci(per, n_boot, rng, min_storms)))
    return pd.DataFrame(rows, columns=[*by, "n", "n_bao", "mean_km", "ci_lo", "ci_hi"])


def paired_diff(errs, model_a, model_b, by=("lead_h",), n_boot=10000, seed=0, min_storms=MIN_STORMS):
    """Sai số A trừ B trên đúng các ca cả hai cùng có. CI 95% bootstrap theo cơn bão (NaN khi ít hơn
    min_storms cơn bão); p hai phía từ kiểm định đổi dấu theo cơn bão. diff_km < 0 nghĩa là A tốt hơn B."""
    rng = np.random.default_rng(seed)
    w = errs[errs.model.isin([model_a, model_b])].pivot_table(
        index=["sid", "t0", *by], columns="model", values="err_km").dropna(subset=[model_a, model_b]).reset_index()
    w["d"] = w[model_a] - w[model_b]
    rows = []
    for key, g in w.groupby(list(by)):
        per = g.groupby("sid").d.agg(["sum", "count"])
        rows.append((*key, len(g), len(per), g[model_a].mean(), g[model_b].mean(), g.d.mean(),
                     *_boot_ci(per, n_boot, rng, min_storms), _sign_flip_p(per["sum"].values, n_boot, rng)))
    return pd.DataFrame(rows, columns=[*by, "n", "n_bao", "mean_a", "mean_b", "diff_km", "ci_lo", "ci_hi", "p"])


def holm(p):
    """Hiệu chỉnh Holm-Bonferroni cho một họ kiểm định; giữ nguyên NaN."""
    p = pd.Series(p, dtype=float)
    q = p.dropna().sort_values()
    m = len(q)
    adj = np.minimum(1.0, np.maximum.accumulate(q.values * (m - np.arange(m))))
    return pd.Series(adj, index=q.index).reindex(p.index)


def coverage(tracks, storms):
    """Số ca có best track tại t0 + lead (n_co_obs) và số ca tracker còn bám (n_bam), theo mô hình và hạn."""
    tr = tracks.assign(time=tracks.t0 + pd.to_timedelta(tracks.lead_h, unit="h"))
    m = tr.merge(storms[["sid", "time"]], on=["sid", "time"])
    return (m.assign(bam=m.lat.notna()).groupby(["model", "lead_h"])
            .agg(n_co_obs=("bam", "size"), n_bam=("bam", "sum")).reset_index())
