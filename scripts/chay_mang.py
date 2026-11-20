"""Bước 5: mạng hiệu chỉnh đề xuất (NET), các biến thể ablation và B6 TianXing-TC, kiểm định chéo theo mùa 2021-2025.
Ghi ket_qua/mang/quy_dao_<bien_the>_<thiet_ke>.csv và chon_<bien_the>_<thiet_ke>.csv. Bước 5b (--tang D0, D1, D2):
train trên tầng dữ liệu mở rộng, test vẫn là WP 2021-2025; ghi vào ket_qua/mo_rong/ với hậu tố _<tang>. Bước 5c
(--dau-vao op): mọi đầu vào tại t0 lấy từ CARQ (vị trí, gió, chuyển động quá khứ, môi trường, ô gió hạn 0, SST quanh
vị trí CARQ) thay cho best track; ghi vào ket_qua/van_hanh/ với tên <bien_the>-op."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataclasses import replace

from stormtrack.cv import SEASONS, folds, folds_tang, them_mua
from stormtrack.huan_luyen import BT
from stormtrack.ibtracs import init_times, load_storms
from stormtrack.mau_mang import PANGU, dung_mau, loc_mau, noi_mau, them_luu_vuc
from stormtrack.mo_rong import bao_tang, mau_tang
from stormtrack.nhat_ky import read_csv_t0
from stormtrack.van_hanh import ap_op, qua_khu_op

ROOT = Path(__file__).resolve().parents[1]
WP = ROOT / "du_lieu" / "ibtracs" / "wp.csv"
OUT = ROOT / "ket_qua" / "mang"
VH = ROOT / "du_lieu" / "van_hanh"
TAT = {"NET": (), "NET-anh": ("anh",), "NET-o": ("o",), "NET-dan": ("dan",), "NET-tan": ("tan",),
       "NET-sst": ("sst",), "NET-mt": ("o", "dan"), "NET-qk": ("anh", "o", "dan", "tan", "sst"), "NET-s2": ()}
# NET-s2: NET chạy lại với seed khác (chọn 5, huấn luyện 5-9) làm sàn nhiễu huấn luyện cho các hiệu ablation vài km;
# GPU không tái lập từng bit (AdaptiveAvgPool2d lan ngược trên CUDA không tất định).
SEED_KHAC = {"NET-s2": dict(seeds=(5, 6, 7, 8, 9), seed_chon=5)}
# Bước 5d (sau rà soát 18/11/2026): ablation trên đầu vào vận hành (-pp) với ba bộ seed cho mỗi biến thể, bộ gốc 0-4,
# -s2 là 5-9, -s3 là 10-14 (mỗi bộ là trung bình 5 mạng); NET-anh-mt bỏ ảnh, ô gió và dòng dẫn.
TAT["NET-anh-mt"] = ("anh", "o", "dan")
for _b in ("NET", "NET-anh", "NET-anh-mt", "NET-qk"):
    for _s, _kw in {"s2": dict(seeds=(5, 6, 7, 8, 9), seed_chon=5),
                    "s3": dict(seeds=(10, 11, 12, 13, 14), seed_chon=10)}.items():
        TAT[f"{_b}-{_s}"], SEED_KHAC[f"{_b}-{_s}"] = TAT[_b], _kw


def _bo_anh(mau, tat):
    """Biến thể tắt nhánh ảnh: thay mảng ảnh (n, 3, 128, 128) bằng số 0 nhỏ (n, 3, 8, 8). Nhánh ảnh không có thành phần
    ngẫu nhiên và đầu ra bị nhân 0 khi tắt, nên dự báo không đổi; bớt khoảng 3 GB RAM (mẫu pp D2 và bản chuẩn hoá),
    tránh hết RAM như lần 19/11/2026."""
    if "anh" not in tat:
        return mau
    return replace(mau, anh=np.zeros((len(mau.khoa), 3, 8, 8), np.float32))


def _co_chua_kiem(co, dq, nen, ten):
    """Các ca của tầng ten bị cờ tracker (co_tracker_<nen>.csv) mà doi_quy_dao.csv chưa có kết quả bám lại cho nen."""
    da = dq[dq.model == nen][["sid", "t0"]].drop_duplicates().assign(_da=True)
    c = co[co.tang == ten].merge(da, on=["sid", "t0"], how="left")
    return c[c._da.isna()].drop(columns="_da").reset_index(drop=True)


SST_OP = ""   # "_gfs": họ độ nhạy sst_van_hanh, SST ca test lấy từ phân tích GFS (scripts/tai_sst_gfs.py)


def file_sst_op(ten):
    return VH / f"sst_{ten}{SST_OP}.csv"


def _op(inits, env, sst, ten, nen=PANGU):
    """Đổi nguồn t0 của tầng ten (D0 là WP 2021-2025) sang vận hành: inits theo CARQ (bỏ mẫu không ghép được, in số và
    lý do), môi trường hạn 0 tính quanh CARQ (ghi nhãn "op" trong file, đổi thành "best" là nhãn hạn 0 mà
    bang_dac_trung đọc), SST quanh CARQ, độ lệch CARQ trừ best track để dời tâm ảnh Himawari đã cắt quanh best track.
    Trả (inits, env, sst, qua_khu, thư mục ô hạn 0, lệch ảnh)."""
    op, loai = ap_op(inits, read_csv_t0(VH / "op_t0.csv"))
    # ca vượt cận bất biến của tracker mà bám lại với đoán đầu CARQ ra quỹ đạo khác (hoặc không kiểm được) thì loại,
    # vì môi trường các hạn sau đã tính quanh quỹ đạo cũ (scripts/bam_lai_co.py)
    dq = read_csv_t0(VH / "doi_quy_dao.csv")
    chua = _co_chua_kiem(read_csv_t0(VH / f"co_tracker_{nen}.csv"), dq, nen, ten)
    assert chua.empty, f"{ten} {nen}: {len(chua)} ca cờ tracker chưa bám lại, chạy scripts/bam_lai_co.py trước"
    bo = dq[(dq.model == nen) & (dq.ket_qua != "giu_nguyen")][["sid", "t0"]].assign(bo=True)
    op = op.merge(bo, on=["sid", "t0"], how="left")
    loai = pd.concat([loai, op[op.bo.notna()][["sid", "t0"]].assign(ly_do="doi_quy_dao_tracker")], ignore_index=True)
    op = op[op.bo.isna()].drop(columns="bo").reset_index(drop=True)
    print(f"{ten} vận hành: giữ {len(op)}/{len(inits)}, loại {loai.ly_do.value_counts().to_dict()}", flush=True)
    e0 = read_csv_t0(VH / f"moi_truong_{ten}" / "dac_trung.csv")
    assert set(e0.model) == {"op"} and (e0.lead_h == 0).all()
    env = pd.concat([env[env.model != "best"], e0.assign(model="best")], ignore_index=True)
    lech = op[["sid", "t0"]].assign(dlat=op.lat0 - op.lat0_bt, dlon=(op.lon0 - op.lon0_bt + 180) % 360 - 180)
    sst = None if sst is None else read_csv_t0(file_sst_op(ten))
    return op, env, sst, qua_khu_op(op, op[["sid", "t0"]]), VH / f"moi_truong_{ten}" / "o", lech


def tai_mau(van_hanh=False, nen=PANGU):
    storms = load_storms(WP, SEASONS)
    inits = them_mua(init_times(storms), storms)
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"]).merge(
        inits[["sid", "t0"]], on=["sid", "t0"])
    env = read_csv_t0(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv")
    sst = read_csv_t0(ROOT / "du_lieu" / "sst" / "sst_t0.csv")
    o0 = qk = lech = None
    if van_hanh:
        inits, env, sst, qk, o0, lech = _op(inits, env, sst, "D0", nen)
    return dung_mau(inits, tracks, env, storms, sst, ROOT / "du_lieu" / "himawari", ROOT / "du_lieu" / "moi_truong" / "o",
                    thu_muc_o0=o0, qua_khu=qk, lech_anh=lech, nen=nen)


def _nguon_moi(t):
    """(inits, tracks, env, storms, sst) của tầng mở rộng D1 hoặc D2."""
    mr = ROOT / "du_lieu" / "mo_rong"
    return (mau_tang(t), pd.read_csv(ROOT / "ket_qua" / "mo_rong" / f"quy_dao_nen_{t}.csv", parse_dates=["t0"],
                        keep_default_na=False, na_values=[""]),
            read_csv_t0(mr / f"moi_truong_{t}" / "dac_trung.csv"), bao_tang(t), read_csv_t0(mr / f"sst_{t}.csv"))


def _era5(k, tracks):
    kt = tracks[(tracks.model == "PANG_v100") & (tracks.lead_h == 0)].drop_duplicates(["sid", "t0"])
    return k.merge(kt[["sid", "t0", "khoi_tao"]], on=["sid", "t0"], how="left").khoi_tao.eq("era5").to_numpy()


def _tang_moi(t, van_hanh=False, nen=PANGU):
    """Mẫu mạng của một tầng mở rộng (D1 hoặc D2); season là năm dương lịch của t0 để chia theo ngày."""
    mr = ROOT / "du_lieu" / "mo_rong"
    inits, tracks, env, storms, sst = _nguon_moi(t)
    o0 = qk = lech = None
    if van_hanh:
        inits, env, sst, qk, o0, lech = _op(inits, env, sst, t, nen)
    m = dung_mau(inits, tracks, env, storms, sst, mr / f"himawari_{t}", mr / f"moi_truong_{t}" / "o",
                 thu_muc_o0=o0, qua_khu=qk, lech_anh=lech, nen=nen)
    k = m.khoa.merge(inits[["sid", "t0", "basin"]], on=["sid", "t0"], how="left")
    assert len(k) == len(m.khoa) and k.basin.notna().all()
    k["season"] = k.t0.dt.year
    return them_luu_vuc(replace(m, khoa=k), k.basin.to_numpy(), _era5(k, tracks))


def bang_tang(tang, van_hanh=False):
    """Bảng đặc trưng vô hướng cho XGB ở tầng (như bước 4 cộng one-hot lưu vực, cờ ERA5; bán cầu Nam đổi dấu sin, cos
    ngày trong năm như them_luu_vuc)."""
    from stormtrack.cv import LEADS
    from stormtrack.dac_trung_vo_huong import bang_dac_trung
    from stormtrack.mau_mang import LUU_VUC_COT
    storms = load_storms(WP, SEASONS)
    inits = them_mua(init_times(storms), storms)
    tracks = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"]).merge(inits[["sid", "t0"]], on=["sid", "t0"])
    env = read_csv_t0(ROOT / "du_lieu" / "moi_truong" / "dac_trung.csv")
    qk = None
    if van_hanh:
        inits, env, _, qk, _, _ = _op(inits, env, None, "D0")
    b0 = pd.concat([bang_dac_trung(inits, tracks, env, storms, L, qua_khu=qk) for L in LEADS], ignore_index=True)
    parts = [b0.assign(basin="WP", khoi_tao_era5=0.0)]
    for t in {"D0": [], "D1": ["D1"], "D2": ["D1", "D2"]}[tang]:
        it, tr, ev, st, _ = _nguon_moi(t)
        qk = None
        if van_hanh:
            it, ev, _, qk, _, _ = _op(it, ev, None, t)
        b = pd.concat([bang_dac_trung(it, tr, ev, st, L, qua_khu=qk) for L in LEADS], ignore_index=True)
        b = b.merge(it[["sid", "t0", "basin"]], on=["sid", "t0"], how="left").assign(season=lambda d: d.t0.dt.year)
        parts.append(b.assign(khoi_tao_era5=_era5(b, tr).astype(float)))
    bang = pd.concat(parts, ignore_index=True)
    # Tầng ERA5 không có FourCastNet nên do_tan, do_tan_pf toàn None, nối vào thành kiểu object mà XGB từ chối.
    bang[["do_tan", "do_tan_pf"]] = bang[["do_tan", "do_tan_pf"]].astype(float)
    nam = bang.basin.isin(["SI", "SP"])
    bang.loc[nam, ["doy_sin", "doy_cos"]] *= -1
    for c in LUU_VUC_COT:
        bang[c] = (bang.basin == c[3:]).astype(float)
    return bang


def tai_mau_tang(tang, van_hanh=False, nen=PANGU):
    """D0 là đúng mẫu bước 5 (WP 2021-2025) thêm cột lưu vực; D1 thêm lưu vực khác 2021-2025; D2 thêm 2018-2020.
    nen: mô hình được sửa (bước 5c; GraphCast chỉ có ở D0 từ 2022)."""
    d0 = tai_mau(van_hanh, nen)
    d0 = them_luu_vuc(replace(d0, khoa=d0.khoa.assign(basin="WP")), np.full(len(d0.khoa), "WP"), np.zeros(len(d0.khoa), bool))
    them = {"D0": [], "D1": ["D1"], "D2": ["D1", "D2"]}[tang]
    mau = noi_mau([d0, *(_tang_moi(t, van_hanh, nen) for t in them)])
    assert not mau.khoa.duplicated(["sid", "t0"]).any() and not (mau.khoa.t0.dt.year >= 2026).any()
    return mau


def mau_pp(tang, nen, tu_nam, design):
    """Perfect-prog (bước 5c): train trên mẫu tầng với đầu vào best track, test trên mẫu WP 2021-2025 với đầu vào vận
    hành (CARQ). Nối hai mẫu để chuẩn hoá chỉ lấy thống kê từ hàng train rồi áp cho hàng test; lần giữ ra lấy mask
    train từ phần best, mask test từ phần vận hành, và mask phụ là các ca test WP của fold với đầu vào best track
    (cùng mô hình chấm trên cả hai loại đầu vào, đo riêng phần mất khi bỏ best track). Trả (mẫu nối, cách chia)."""
    m_tr, m_te = tai_mau_tang(tang, False, nen), tai_mau_tang("D0", True, nen)
    if tu_nam:
        m_tr = loc_mau(m_tr, m_tr.khoa.season.to_numpy() >= tu_nam)
        m_te = loc_mau(m_te, m_te.khoa.season.to_numpy() >= tu_nam)
    n_tr, n_te = len(m_tr.khoa), len(m_te.khoa)
    te_op = {name: te for name, _, te in folds_tang(m_te.khoa, design)}
    chia = [(name, np.r_[tr, np.zeros(n_te, bool)], np.r_[np.zeros(n_tr, bool), te_op[name]],
             np.r_[te_bt, np.zeros(n_te, bool)]) for name, tr, te_bt in folds_tang(m_tr.khoa, design)]
    return noi_mau([m_tr, m_te]), chia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bien-the", required=True, choices=[*TAT, "TXTC", "TXTCr", "XGB"])
    ap.add_argument("--thiet-ke", required=True, choices=["loso", "thoi_gian"])
    ap.add_argument("--tang", choices=["D0", "D1", "D2"], help="bước 5b: tầng dữ liệu train")
    ap.add_argument("--dau-vao", choices=["best", "op", "pp"], default="best",
                    help="bước 5c: nguồn đầu vào tại t0 (pp: train best track, test vận hành)")
    ap.add_argument("--nen", choices=["PANG_v100", "GRAP_v100", "FOUR_v200"], default=PANGU,
                    help="bước 5c: mô hình AI được sửa")
    ap.add_argument("--tu-nam", type=int, help="bước 5c: chỉ giữ mùa từ năm này (đối chứng cùng mẫu với GraphCast)")
    ap.add_argument("--sst-op", choices=["oisst", "gfs"], default="oisst",
                    help="họ sst_van_hanh: nguồn SST của ca test vận hành (chỉ với --dau-vao pp)")
    a = ap.parse_args()
    global SST_OP
    if a.sst_op == "gfs":
        assert a.dau_vao == "pp", "--sst-op gfs chỉ dùng cho perfect-prog"
        SST_OP = "_gfs"
    op, pp = a.dau_vao == "op", a.dau_vao == "pp"
    khac_mac_dinh = op or pp or a.nen != PANGU or a.tu_nam
    assert a.tang or not khac_mac_dinh, "các cờ bước 5c chỉ chạy theo tầng (--tang)"
    out = ROOT / "ket_qua" / ("van_hanh" if khac_mac_dinh else "mo_rong") if a.tang else OUT
    hau_to = f"_{a.tang}" if a.tang else ""
    ten = (a.bien_the + ("" if a.nen == PANGU else "-" + a.nen[:4]) + (f"-tu{a.tu_nam}" if a.tu_nam else "")
           + ("-sstg" if SST_OP else "") + ("-op" if op else "-pp" if pp else ""))
    import torch
    from stormtrack.thiet_bi import thiet_bi
    dev = thiet_bi()
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.bien_the == "XGB":
        from stormtrack.mau_mang import LUU_VUC_COT
        from stormtrack.xgb_hieu_chinh import X_COLS, chay_xgb
        assert a.tang, "XGB bước 4 chạy bằng scripts/chay_doi_chung.py"
        assert a.nen == PANGU and not a.tu_nam, "XGB chỉ sửa Pangu trên toàn mẫu"
        bang = bang_tang(a.tang, op)
        bang_test = bang_tang("D0", True) if pp else None
        tr, chon = chay_xgb(bang, a.thiet_ke, cols=[*X_COLS, *LUU_VUC_COT, "khoi_tao_era5"], tang=True,
                            bang_test=bang_test)
        assert not tr.duplicated(["sid", "t0", "lead_h"]).any() and set(bang.basin) >= {"WP"}
        tr.assign(thiet_ke=a.thiet_ke).to_csv(out / f"quy_dao_{ten}_{a.thiet_ke}{hau_to}.csv", index=False)
        chon.to_csv(out / f"chon_{ten}_{a.thiet_ke}{hau_to}.csv", index=False)
        print(f"XGB {a.tang}: {len(bang)} dòng train+test, {len(tr)} dự báo, {time.time() - t:.0f} s")
        return
    if pp:
        mau, chia = mau_pp(a.tang, a.nen, a.tu_nam, a.thiet_ke)
    else:
        mau = tai_mau_tang(a.tang, op, a.nen) if a.tang else tai_mau()
        if a.tu_nam:
            mau = loc_mau(mau, mau.khoa.season.to_numpy() >= a.tu_nam)
        chia = folds_tang(mau.khoa, a.thiet_ke) if a.tang else folds(mau.khoa, a.thiet_ke)
    if not a.bien_the.startswith("TXTC"):
        mau = _bo_anh(mau, TAT[a.bien_the])
    # GraphCast không có 2021: lần giữ ra không có mẫu test thì bỏ (không thì dự báo trên tập rỗng sẽ lỗi)
    chia = [c for c in chia if c[2].any()]
    wp = (mau.khoa.basin == "WP").to_numpy() if a.tang else None
    print(f"{len(mau.khoa)} mẫu, đích theo hạn {mau.co_dich.sum(0).tolist()}, dựng {time.time() - t:.0f} s", flush=True)
    if a.bien_the.startswith("TXTC"):
        from stormtrack.b6_tianxing import chay_b6
        tr, chon = chay_b6(mau, a.thiet_ke, dev=dev, du=a.bien_the == "TXTCr", chia=chia, chi_danh_gia=wp,
                           tam=out / f"tam_{ten}_{a.thiet_ke}{hau_to}")
    else:
        from stormtrack.huan_luyen import chay_mang
        tr, chon = chay_mang(mau, a.thiet_ke, tat=frozenset(TAT[a.bien_the]), ten=ten, dev=dev, chia=chia,
                             chi_danh_gia=wp, **SEED_KHAC.get(a.bien_the, {}))
    assert not (pd.DatetimeIndex(tr.t0).year >= 2026).any()
    assert not tr.duplicated(["model", "sid", "t0", "lead_h"]).any()
    dem = lambda k: int(np.isfinite(mau.pangu).all(axis=2)[np.any([c[k] for c in chia], axis=0)].sum())
    bt = tr.model.str.endswith(BT).to_numpy()
    assert (~bt).sum() == dem(2) and bt.sum() == (dem(3) if pp else 0)
    # mask phụ (pp): dự báo trên đầu vào best track của các ca test ghi file riêng tên <bien_the>-pp-bt
    for ten_f, phan in [(ten, tr[~bt]), (ten + BT, tr[bt])]:
        if len(phan):
            phan.assign(thiet_ke=a.thiet_ke).to_csv(out / f"quy_dao_{ten_f}_{a.thiet_ke}{hau_to}.csv", index=False)
    chon.to_csv(out / f"chon_{ten}_{a.thiet_ke}{hau_to}.csv", index=False)
    print(chon.to_string(), f"\n{time.time() - t:.0f} s, VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
