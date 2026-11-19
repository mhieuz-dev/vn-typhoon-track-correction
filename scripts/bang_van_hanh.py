"""Bảng bước 5c (đầu vào vận hành, nền khác Pangu, so dự báo vận hành). Test WP 2021-2025, mẫu chấm "tc".

Thiết kế chính là perfect-prog (-pp): train trên đầu vào best track (đủ D2), test chỉ bằng đầu vào có lúc phát tin
(CARQ), như các mô hình hướng dẫn vận hành kiểu SHIPS. Lý do (ghi 12/11/2026, trước mọi lần train bước 5c): a-deck mở
không có CARQ cho lưu vực JTWC trước 2021 (WP 2018-2020 ghép được 0/815, NI 0/175, SI 31 %, SP 28 %; thư mục carq/ của
2018, 2020 trống), nên không thể train D2 bằng đầu vào vận hành. Train cũng bằng đầu vào vận hành (-op) chỉ làm được ở
D1 (CARQ phủ 72-97 %), là phân tích phụ.

Họ Holm chốt trước khi train:
"van_hanh"      NET-anh-pp-D2 trừ {Pangu, CONS, XGB-pp-D2, TXTCr-pp-D2} x 5 hạn = 20, trên mẫu đồng nhất của mọi mô hình
                trong họ này và họ "gia_van_hanh".
"gia_van_hanh"  NET-anh-pp-D2 trừ NET-anh-D2, TXTCr-pp-D2 trừ TXTCr-D2 x 5 = 10: phần mất khi test bằng đầu vào vận hành.
"huan_luyen_op" NET-anh-op-D1 trừ NET-anh-pp-D1 x 5 = 5 (phụ): train bằng đầu vào vận hành có giúp không.
"nen"           NET-anh-GRAP-pp-D0 trừ GraphCast, NET-anh-FOUR-pp-D0 trừ FourCastNet, NET-anh-tu2022-pp-D0 trừ Pangu
                x 5 = 15: NET sửa được mô hình AI nào; theo cặp (mỗi cặp trên các ca cả hai cùng có).
"aids"          NET-anh-pp-D2 trừ từng dự báo vận hành trong a-deck mở (AIDS) x 5: theo cặp. Các aid là mô hình "muộn"
                cùng lần khởi tạo t0 như Pangu-GFS, nên so cùng t0 là công bằng; dự báo chính thức không có trong kho mở.

Thêm sau rà soát độc lập (15/11/2026), là phân tích khám phá, không thuộc kiểm định đăng ký trước:
"sau_ra_soat"   NET-anh-pp-D2 trừ NET-anh-pp-bt-D2, TXTCr-pp-D2 trừ TXTCr-pp-bt-D2 x 5 = 10: cùng mô hình chấm trên đầu
                vào vận hành và best track của cùng ca test, tách phần mất do đầu vào khỏi nhiễu huấn luyện.
Độ nhạy (họ van_hanh trên tập con của mẫu đồng nhất): chỉ ca CARQ từ 34 kt (CARQ ghi cả giai đoạn áp thấp mà best
track "tc" vẫn chấm), và chỉ ca có đủ vị trí CARQ t0-24 h (chuyển động 24 h; thiếu ở 17 % dòng test).

Thêm ngày 19/11/2026, TRƯỚC khi train (bước 5d, theo rà soát thứ hai): mỗi biến thể dưới đây train ba bộ seed
(gốc 0-4, -s2 5-9, -s3 10-14; mỗi bộ trung bình 5 mạng), perfect-prog D2, bỏ một mùa. Sai số mỗi ca lấy trung bình qua
ba bộ (đuôi D2x3, chỉ ca có đủ ba bộ) rồi mới kiểm định, để nhiễu seed nằm trong phép thử.
"ablation_pp"   {NET-pp (thêm ảnh Himawari), NET-anh-mt-pp (bỏ cả ô gió và dòng dẫn), NET-qk-pp (chỉ quỹ đạo quá khứ)}
                trừ NET-anh-pp, cùng đuôi D2x3, x 5 hạn = 15: cái gì mang phần sửa khi chạy bằng đầu vào vận hành.
"van_hanh_x3"   (phụ, độ bền theo seed) NET-anh-pp-D2x3 trừ {Pangu, CONS, XGB-pp-D2, TXTCr-pp-D2} x 5 = 20.
"dong_thuan_sua" (thêm 19/11/2026, trước khi tính, theo rà soát thứ hai: NET chỉ hơn CONS 2-4 km) CONS-NET trừ
                {CONS, NET-anh-pp-D2} x 5 = 10, theo cặp. CONS-NET là trung bình cầu của các bản đã sửa
                {NET-anh-pp-D2, NET-anh-GRAP-pp-D0, NET-anh-FOUR-pp-D0} theo đúng quy tắc CONS (từ 2 thành viên còn
                bám), kiểu corrected consensus của NHC; chỉ thiết kế bỏ một mùa (bản sửa GraphCast, FourCastNet chỉ
                có loso). Không train thêm.

Giả thuyết mùa 2026 (thiet_ke_paper.md, đoạn đăng ký 12/11/2026, đổi tên -op thành -pp cùng ngày; chấm một lần ở
bước 6): SHA-256 của nguyên câu "Giả thuyết cho mùa 2026 ... chứa 0,7." (UTF-8, 250 ký tự) là
5fa07407f2756019811fce7c269a98c442e5566f30a369fbd1779104549d9195. Ghi vào đây để có mốc thời gian trong git,
trước mọi lần chấm 2026.

Thêm ngày 20/11/2026 theo rà soát độc lập lần 2, TRƯỚC khi tải hay tính bất kỳ số nào dưới đây:
"sst_van_hanh"  (độ nhạy) SST của ca test lấy từ nhiệt độ bề mặt trong phân tích GFS 0,5° f000 tại t0 (TMP:surface, chỉ ô
                biển LAND:surface = 0, độ C, trung bình 200 và 500 km quanh CARQ; có ở lúc phát tin như chính điều kiện
                đầu của Pangu-GFS) thay cho OISST bản final ngày t0-1; train giữ nguyên OISST (perfect-prog).
                NET-anh-sstg-pp-D2 trừ {NET-anh-pp-D2, Pangu} x 5 = 10, theo cặp, bỏ một mùa.
"cham_usa"      (độ nhạy, chỉ mô tả lại họ chính) bốn cặp của họ van_hanh chấm theo vị trí USA_LAT, USA_LON (JTWC, cùng cơ
                quan với CARQ) thay vì LAT, LON gộp của IBTrACS, trên đúng các ca của mẫu đồng nhất họ van_hanh có vị trí
                USA; Holm 20 như họ van_hanh. Chọn mẫu ("tc") giữ theo IBTrACS như bảng chính.
Giả thuyết bổ sung mùa 2026: SHA-256 của nguyên câu "Giả thuyết bổ sung cho mùa 2026 ... ở 96 và 120 giờ." (UTF-8,
280 ký tự, chép ở thiet_ke_paper.md đoạn rà soát lần 2) là
bfbe44dd4f325fe1b4948dd6d4731688da7f81d45de7d805722ceb624c8ba1e3.
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from stormtrack.cv import LEADS, SEASONS
from stormtrack.doi_chung import consensus
from stormtrack.errors import add_storm_groups, chon_mau, holm, homogeneous, match_errors, paired_diff, summary
from stormtrack.ibtracs import load_storms
from stormtrack.nhat_ky import read_csv_t0
from stormtrack.van_hanh import aids, doc_atcf

ROOT = Path(__file__).resolve().parents[1]
MR, VH = ROOT / "ket_qua" / "mo_rong", ROOT / "ket_qua" / "van_hanh"
COLS = ["model", "sid", "t0", "lead_h", "lat", "lon"]
AIDS = ("AVNX", "UKM", "CMC", "NVGM", "AEMN")
HO = {
    "van_hanh": [("NET-anh-pp-D2", b) for b in ("PANG_v100", "CONS", "XGB-pp-D2", "TXTCr-pp-D2")],
    "gia_van_hanh": [("NET-anh-pp-D2", "NET-anh-D2"), ("TXTCr-pp-D2", "TXTCr-D2")],
    "huan_luyen_op": [("NET-anh-op-D1", "NET-anh-pp-D1")],
    "nen": [("NET-anh-GRAP-pp-D0", "GRAP_v100"), ("NET-anh-FOUR-pp-D0", "FOUR_v200"),
            ("NET-anh-tu2022-pp-D0", "PANG_v100")],
    "aids": [("NET-anh-pp-D2", t) for t in AIDS],
    "sau_ra_soat": [("NET-anh-pp-D2", "NET-anh-pp-bt-D2"), ("TXTCr-pp-D2", "TXTCr-pp-bt-D2")],
    "ablation_pp": [(f"{v}-pp-D2x3", "NET-anh-pp-D2x3") for v in ("NET", "NET-anh-mt", "NET-qk")],
    "van_hanh_x3": [("NET-anh-pp-D2x3", b) for b in ("PANG_v100", "CONS", "XGB-pp-D2", "TXTCr-pp-D2")],
    "dong_thuan_sua": [("CONS-NET", "CONS"), ("CONS-NET", "NET-anh-pp-D2")],
    "sst_van_hanh": [("NET-anh-sstg-pp-D2", b) for b in ("NET-anh-pp-D2", "PANG_v100")],
}
THANH_VIEN_SUA = ("NET-anh-pp-D2", "NET-anh-GRAP-pp-D0", "NET-anh-FOUR-pp-D0")
GOP_SEED = ("NET", "NET-anh", "NET-anh-mt", "NET-qk")
CHINH = sorted({m for h in ("van_hanh", "gia_van_hanh") for c in HO[h] for m in c})


def _doc_file(thu_muc, tk):
    parts = []
    for p in sorted(thu_muc.glob(f"quy_dao_*_{tk}_D?.csv")):
        v, tang = p.stem.removeprefix("quy_dao_").removesuffix(f"_{tk}_{p.stem[-2:]}"), p.stem[-2:]
        parts.append(pd.read_csv(p, parse_dates=["t0"]).assign(model=f"{v}-{tang}")[COLS])
    return parts


def doc_aids():
    m = read_csv_t0(ROOT / "du_lieu" / "van_hanh" / "atcf_id.csv").dropna(subset=["atcf_id"])
    ma_sid = dict(zip(m.atcf_id, m.sid))
    parts = []
    for p in sorted((ROOT / "du_lieu" / "van_hanh" / "adeck").glob("WP*.dat.gz")):
        with gzip.open(p, "rt") as f:
            lines = [ln for ln in f.read().splitlines() if ln]
        if lines:
            parts.append(aids(doc_atcf(lines, atcf_id=p.name[:8]), AIDS, ma_sid, LEADS))
    return pd.concat(parts, ignore_index=True)


def doc(tk):
    dc = pd.read_csv(ROOT / "ket_qua" / "doi_chung" / "quy_dao_doi_chung.csv", parse_dates=["t0"])
    nen = pd.read_csv(ROOT / "ket_qua" / "quy_dao_nen.csv", parse_dates=["t0"])
    parts = [dc[(dc.thiet_ke == tk) & dc.model.isin(("PANG_v100", "CONS"))][COLS],
             nen[nen.model.isin(("GRAP_v100", "FOUR_v200")) & nen.lead_h.isin(LEADS)][COLS],
             doc_aids()[COLS], *_doc_file(MR, tk), *_doc_file(VH, tk)]
    tr = pd.concat(parts, ignore_index=True)
    if set(THANH_VIEN_SUA) <= set(tr.model):
        tr = pd.concat([tr, dong_thuan_sua(tr)[COLS]], ignore_index=True)
    return tr[pd.DatetimeIndex(tr.t0).year < 2026]


def dong_thuan_sua(tr):
    """CONS-NET: trung bình cầu các bản NET đã sửa (THANH_VIEN_SUA), cùng quy tắc với CONS."""
    return consensus(tr, members=THANH_VIEN_SUA).assign(model="CONS-NET")


def gop_seed(e):
    """Thêm dòng <biến thể>-pp-D2x3: sai số mỗi ca (sid, t0, lead_h) lấy trung bình qua ba bộ seed (gốc, -s2, -s3),
    chỉ ca có đủ ba bộ; các cột khác lấy từ bộ gốc."""
    k = ["sid", "t0", "lead_h"]
    them = []
    for v in GOP_SEED:
        ms = [f"{v}-pp-D2", f"{v}-s2-pp-D2", f"{v}-s3-pp-D2"]
        g = e[e.model.isin(ms)]
        if set(g.model) != set(ms):
            continue
        tb = g.groupby(k).err_km.agg(["mean", "size"]).reset_index()
        tb = tb[tb["size"] == 3]
        goc = g[g.model == ms[0]].drop(columns="err_km").merge(tb[[*k, "mean"]], on=k)
        them.append(goc.rename(columns={"mean": "err_km"}).assign(model=f"{v}-pp-D2x3"))
    return pd.concat([e, *them], ignore_index=True) if them else e


def doc_usa(csv_path):
    """Vị trí USA_LAT, USA_LON (JTWC ở WP) của IBTrACS theo (sid, time)."""
    d = pd.read_csv(csv_path, skiprows=[1], usecols=["SID", "ISO_TIME", "USA_LAT", "USA_LON"], dtype=str,
                    keep_default_na=False)
    return pd.DataFrame({"sid": d.SID, "time": pd.to_datetime(d.ISO_TIME),
                         "usa_lat": pd.to_numeric(d.USA_LAT, errors="coerce"),
                         "usa_lon": pd.to_numeric(d.USA_LON, errors="coerce")})


def doi_vi_tri_usa(storms, usa):
    """Họ cham_usa: đích là vị trí USA thay vị trí gộp; điểm không có vị trí USA bị bỏ. Cờ tc, gió giữ như IBTrACS."""
    s = storms.merge(usa, on=["sid", "time"], how="inner").dropna(subset=["usa_lat", "usa_lon"])
    return s.assign(lat=s.usa_lat, lon=s.usa_lon).drop(columns=["usa_lat", "usa_lon"]).reset_index(drop=True)


def tap_do_nhay(e, op):
    """Tập con độ nhạy của bảng sai số e theo đầu vào CARQ tại t0 (op_t0.csv, chỉ tầng D0 là ca test)."""
    o = op[op.tang == "D0"]
    giu = {"carq_tu_34kt": o[o.vmax_op >= 34], "du_u24": o[o.lat_m24.notna()]}
    return {k: e.merge(v[["sid", "t0"]], on=["sid", "t0"]) for k, v in giu.items()}


def bang_cap(e, ho_list, unit):
    models = set(e.model)
    caps = [(a, b, h) for h in ho_list for a, b in HO[h] if a in models and b in models]
    if not caps:
        return None
    t = pd.concat([paired_diff(e, a, b, unit=unit).assign(a=a, b=b, ho=h) for a, b, h in caps], ignore_index=True)
    t["p_holm"] = np.nan
    for _, g in t.groupby("ho"):
        t.loc[g.index, "p_holm"] = holm(g.p).to_numpy()
    return t


def in_bang(t, tieu_de):
    c = t.assign(cap=t.a + " - " + t.b)
    print(f"{tieu_de}\n" + c.pivot(index="cap", columns="lead_h", values="diff_km").round(1).to_string() + "\n"
          + c.pivot(index="cap", columns="lead_h", values="p_holm").round(3).to_string())


def main():
    VH.mkdir(parents=True, exist_ok=True)
    storms = load_storms(ROOT / "du_lieu" / "ibtracs" / "wp.csv", SEASONS)
    storms_usa = doi_vi_tri_usa(storms, doc_usa(ROOT / "du_lieu" / "ibtracs" / "wp.csv"))
    for tk in ("loso", "thoi_gian"):
        tr = doc(tk)
        if not any("-pp-" in m or "-op-" in m for m in set(tr.model)):
            print(f"{tk}: chưa có kết quả vận hành")
            continue
        e = add_storm_groups(gop_seed(chon_mau(match_errors(tr, storms), "tc")))
        for vung, sub in {"wnp": e, "scs": e[e.in_scs], "vn": e[e.near_vn]}.items():
            chinh = homogeneous(sub, [m for m in CHINH if m in set(sub.model)])
            if len(chinh):
                s = summary(chinh)
                s.to_csv(VH / f"sai_so_{tk}_{vung}.csv", index=False)
                print(f"\n== {tk} {vung}: km, mẫu đồng nhất họ van_hanh ==\n"
                      + s.pivot(index="lead_h", columns="model", values="mean_km").round(1).to_string())
            for unit, suf in (("sid", ""), ("nhom", "_nhom")):
                ts = [bang_cap(chinh, ("van_hanh", "gia_van_hanh"), unit) if len(chinh) else None,
                      bang_cap(sub, ("huan_luyen_op", "nen", "aids", "sau_ra_soat", "ablation_pp",
                                              "van_hanh_x3", "dong_thuan_sua"), unit)]
                ts = [x for x in ts if x is not None]
                if not ts:
                    continue
                t = pd.concat(ts, ignore_index=True)
                t.to_csv(VH / f"so_sanh_{tk}_{vung}{suf}.csv", index=False)
                in_bang(t, f"{tk} {vung} theo {unit}:")
                print("số ca theo cặp:\n" + t.assign(cap=t.a + " - " + t.b).pivot(
                    index="cap", columns="lead_h", values="n").to_string())
            if vung != "wnp" or not len(chinh):
                continue
            # họ cham_usa: cùng ca của mẫu đồng nhất họ van_hanh, đích là vị trí USA (JTWC)
            k = ["model", "sid", "t0", "lead_h"]
            eu = chon_mau(match_errors(tr[tr.model.isin(set(chinh.model))], storms_usa), "tc")
            eu = add_storm_groups(eu.merge(chinh[k], on=k))
            for unit, suf in (("sid", ""), ("nhom", "_nhom")):
                t = bang_cap(eu, ("van_hanh",), unit)
                t.to_csv(VH / f"do_nhay_cham_usa_{tk}{suf}.csv", index=False)
                in_bang(t, f"{tk} độ nhạy cham_usa (đích USA_LAT/LON, giữ {len(eu) / len(chinh):.1%} dòng) theo {unit}:")
            print(f"{tk} cham_usa km:\n" + summary(eu).pivot(index="lead_h", columns="model", values="mean_km").round(1).to_string())
            for ten_tap, tap in tap_do_nhay(chinh, read_csv_t0(ROOT / "du_lieu" / "van_hanh" / "op_t0.csv")).items():
                for unit, suf in (("sid", ""), ("nhom", "_nhom")):
                    t = bang_cap(tap, ("van_hanh",), unit)
                    t.to_csv(VH / f"do_nhay_{ten_tap}_{tk}{suf}.csv", index=False)
                    in_bang(t, f"{tk} độ nhạy {ten_tap} ({tap.drop_duplicates(['sid', 't0']).shape[0]} lần khởi tạo, "
                               f"giữ {len(tap) / len(chinh):.0%} dòng) theo {unit}:")


if __name__ == "__main__":
    main()
