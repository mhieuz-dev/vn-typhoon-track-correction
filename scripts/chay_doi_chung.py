"""Dự báo quỹ đạo của các đối chứng B2-B5 cho mọi mẫu 2021-2025 theo hai thiết kế (bỏ một mùa, chia theo thời
gian); kèm Pangu, GraphCast, FourCastNet thô. Năm 2026 không chạy (để dành làm bài kiểm tra cuối)."""
from pathlib import Path

import pandas as pd

from stormtrack.cliper import bien_cliper, du_bao_cliper, khop_cliper
from stormtrack.cv import LEADS, SEASONS, folds, them_mua
from stormtrack.dac_trung_vo_huong import PANGU, bang_dac_trung
from stormtrack.doi_chung import consensus, lech_tb, sai_lech_km, tru_lech, vung_t0
from stormtrack.fetch import MODELS
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.nhat_ky import read_csv_t0
from stormtrack.xgb_hieu_chinh import X_COLS_G, chay_xgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua" / "doi_chung"
WP = ROOT / "du_lieu" / "ibtracs" / "wp.csv"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]


def b3(pangu, inits, storms, design):
    """B3: bảng lệch học trên mùa train của từng fold, trừ vào Pangu ở mùa test."""
    err = sai_lech_km(pangu[pangu.lead_h.isin(LEADS)], storms).merge(vung_t0(inits), on=["sid", "t0"]).merge(
        inits[["sid", "t0", "season"]], on=["sid", "t0"])
    out, bangs = [], []
    for name, tr, te in folds(inits, design):
        bang = lech_tb(err[err.season.isin(set(inits.season[tr]))])
        test_keys = inits[te][["sid", "t0"]]
        out.append(tru_lech(pangu.merge(test_keys, on=["sid", "t0"]), inits, bang).assign(fold=name))
        bangs.append(bang.assign(fold=name))
    return pd.concat(out, ignore_index=True), pd.concat(bangs, ignore_index=True)


def gan_fold(df, inits, design):
    """Gắn fold cho phương pháp không học từ 2021-2025 (thô, CONS, CLIP), chỉ giữ các mẫu thuộc mùa test."""
    parts = []
    for name, _, te in folds(inits, design):
        parts.append(df.merge(inits[te][["sid", "t0"]], on=["sid", "t0"]).assign(fold=name))
    return pd.concat(parts, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    storms = load_storms(WP, SEASONS)
    inits = them_mua(init_times(storms), storms)
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"]).merge(
        inits[["sid", "t0"]], on=["sid", "t0"])
    env = read_csv_t0(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv")
    tho = tracks[tracks.model.isin(MODELS) & tracks.lead_h.isin(LEADS)][COLS]
    cons = consensus(tracks)
    # CLIPER khớp trên 1970-2020 theo cách bài gốc (mọi mốc xoáy thuận nhiệt đới, kể cả áp thấp)
    clip_model = khop_cliper(load_storms(WP, range(1970, 2021)), range(1970, 2021), min_wind=0)
    clip = du_bao_cliper(clip_model, bien_cliper(storms, inits))
    print(f"CLIPER: {clip[['sid', 't0']].drop_duplicates().shape[0]}/{len(inits)} mẫu có dự báo", flush=True)
    pangu = tracks[tracks.model == PANGU]
    bang = pd.concat([bang_dac_trung(inits, tracks, env, storms, L) for L in LEADS], ignore_index=True)
    parts, bangs_b3, sels = [], [], []
    for design in ("loso", "thoi_gian"):
        fixed = gan_fold(pd.concat([tho, cons[COLS], clip], ignore_index=True), inits, design)
        bias, bang_b3 = b3(pangu, inits, storms, design)
        xgb_tr, sel = chay_xgb(bang, design)
        print(f"{design}: XGB xong", flush=True)
        parts.append(pd.concat([fixed, bias, xgb_tr], ignore_index=True).assign(thiet_ke=design))
        bangs_b3.append(bang_b3.assign(thiet_ke=design))
        sels.append(sel.assign(thiet_ke=design))
    # độ nhạy: XGBoost có đặc trưng GraphCast, chỉ trên 2022-2025 (mùa có GraphCast), bỏ một mùa trong 4 mùa đó
    xg, sel = chay_xgb(bang[bang.season >= 2022], "loso", cols=X_COLS_G)
    parts.append(xg.assign(model="XGB_G", thiet_ke="loso"))
    sels.append(sel.assign(thiet_ke="loso_g_2022-2025"))
    out = pd.concat(parts, ignore_index=True)
    assert them_mua(out, storms).season.isin(SEASONS).all(), "có mẫu ngoài 2021-2025"
    loso = out[out.thiet_ke == "loso"]
    dup = loso[loso.model.isin(["BIAS", "XGB"])].duplicated(["model", "sid", "t0", "lead_h"]).sum()
    assert dup == 0, f"{dup} dòng BIAS/XGB trùng"
    n_pg = len(tho[(tho.model == PANGU)].dropna(subset=["lat"]))
    for m in ("BIAS", "XGB"):
        assert (loso.model == m).sum() == n_pg, f"{m}: {(loso.model == m).sum()} dòng, Pangu bám {n_pg}"
    out.to_csv(OUT / "quy_dao_doi_chung.csv", index=False)
    pd.concat(bangs_b3).to_csv(OUT / "bang_lech_b3.csv", index=False)
    pd.concat(sels).to_csv(OUT / "sieu_tham_so_b5.csv", index=False)
    print(out.groupby(["thiet_ke", "model", "lead_h"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
