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
    # trạng thái bão tại thời điểm kiểm tra, để lọc mẫu (còn là xoáy nhiệt đới, đủ cấp bão)
    m = m.merge(storms[["sid", "time", "tc", "wind"]].rename(columns={"tc": "tc_obs", "wind": "wind_obs"}),
                on=["sid", "time"], how="left")
    m["err_km"] = great_circle_km(m.lat, m.lon, m.lat_obs, m.lon_obs)
    m["along_km"], m["cross_km"] = along_cross_km(m.lat_prev, m.lon_prev, m.lat_obs, m.lon_obs, m.lat, m.lon)
    m["in_scs"] = in_scs(m.lat_obs, m.lon_obs)
    m["near_vn"] = near_vn(m.lat_obs, m.lon_obs)
    return m[["model", "sid", "t0", "lead_h", "err_km", "along_km", "cross_km", "in_scs", "near_vn",
              "tc_obs", "wind_obs"]]


MAU = ("tc", "tc34", "tatca")


def chon_mau(errs, mau="tc"):
    """Lọc điểm kiểm tra theo trạng thái bão lúc kiểm: "tc" còn là xoáy thuận nhiệt đới (mẫu chính),
    "tc34" thêm gió từ 34 kt (gần cách Yamaguchi 2025 chấm bão có tên), "tatca" không lọc."""
    if mau == "tc":
        return errs[errs.tc_obs.astype(bool)]
    if mau == "tc34":
        return errs[errs.tc_obs.astype(bool) & (errs.wind_obs >= 34)]
    if mau == "tatca":
        return errs
    raise ValueError(f"mẫu không hợp lệ: {mau}, chọn trong {MAU}")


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


def add_storm_groups(errs):
    """Thêm cột nhom: các cơn bão cùng có mặt trong một lần khởi tạo t0 (chung một lần chạy mô hình)
    được gộp một nhóm, nối bắc cầu; dùng làm đơn vị lấy mẫu lại cho phân tích độ nhạy."""
    sids = errs.sid.unique()
    parent = {s: s for s in sids}

    def root(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for _, g in errs.drop_duplicates(["t0", "sid"]).groupby("t0").sid:
        first = root(g.iloc[0])
        for s in g.iloc[1:]:
            parent[root(s)] = first
    codes = {r: n for n, r in enumerate(sorted({root(s) for s in sids}))}
    return errs.assign(nhom=errs.sid.map(lambda s: codes[root(s)]))


def summary(errs, by=("model", "lead_h"), n_boot=1000, seed=0, value="err_km", min_storms=MIN_STORMS,
            unit="sid"):
    """Trung bình của cột value (km), số cơn bão và CI 95% bootstrap theo đơn vị unit (mặc định cơn bão,
    "nhom" để gộp bão đồng thời); bỏ dòng NaN. CI là NaN khi ít hơn min_storms đơn vị."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in errs.dropna(subset=[value]).groupby(list(by)):
        per = g.groupby(unit)[value].agg(["sum", "count"])
        rows.append((*key, len(g), g.sid.nunique(), g[value].mean(), *_boot_ci(per, n_boot, rng, min_storms)))
    return pd.DataFrame(rows, columns=[*by, "n", "n_bao", "mean_km", "ci_lo", "ci_hi"])


def paired_diff(errs, model_a, model_b, by=("lead_h",), n_boot=10000, seed=0, min_storms=MIN_STORMS,
                unit="sid"):
    """Sai số A trừ B trên đúng các ca cả hai cùng có. CI 95% bootstrap theo đơn vị unit (mặc định cơn bão;
    NaN khi ít hơn min_storms đơn vị); p hai phía từ kiểm định đổi dấu theo cùng đơn vị.
    diff_km < 0 nghĩa là A tốt hơn B."""
    if "lead_h" not in by:
        raise ValueError("by phải chứa lead_h, nếu không các hạn bị lấy trung bình lẫn nhau")
    rng = np.random.default_rng(seed)
    idx = ["sid", "t0", *by] + ([unit] if unit != "sid" else [])
    e = errs[errs.model.isin([model_a, model_b])]
    if e.duplicated([*idx, "model"]).any():
        raise ValueError("có dòng trùng (model, sid, t0, lead_h)")
    w = e.pivot(index=idx, columns="model", values="err_km").dropna(subset=[model_a, model_b]).reset_index()
    w["d"] = w[model_a] - w[model_b]
    rows = []
    for key, g in w.groupby(list(by)):
        per = g.groupby(unit).d.agg(["sum", "count"])
        rows.append((*key, len(g), g.sid.nunique(), g[model_a].mean(), g[model_b].mean(), g.d.mean(),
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
