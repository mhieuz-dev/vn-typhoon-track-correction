"""Vẽ hình cho bài báo (PDF vector, khổ cột IEEE) từ các bảng kết quả đã có trong ket_qua/van_hanh.

Hình 2 sai số và hiệu ghép cặp (họ van_hanh, dong_thuan_sua), Hình 3 bộ sửa trên ba mô hình nền (họ nen), Hình 4 độ
phủ nón trước và sau hiệu chuẩn, Hình 5 lệch dọc và ngang quỹ đạo. Điểm tô đặc khi p Holm < 0,05 ở cả hai đơn vị
lấy mẫu (cơn bão và nhóm bão đồng thời), rỗng khi không.

Chạy: env -u PYTHONPATH .venv/bin/python -I scripts/ve_hinh_bai_bao.py [thư mục ra, mặc định ket_qua/bai_bao/hinh]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VH = ROOT / "ket_qua" / "van_hanh"
COT_DON, COT_DOI = 3.5, 7.16   # inch, khổ cột IEEE
MAU = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")   # bảng màu phân loại đã kiểm CVD
DAU = ("o", "s", "^", "D", "v")
TEN = {"PANG_v100": "Pangu", "CONS": "CONS", "XGB-pp-D2": "XGB-pp", "TXTCr-pp-D2": "TXTCr-pp",
       "NET-anh-pp-D2": "NET-pp", "GRAP_v100": "GraphCast", "FOUR_v200": "FourCastNet"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def co_y_nghia(p_bao, p_nhom, nguong=0.05):
    """Chỉ gọi là có ý nghĩa khi p Holm dưới ngưỡng ở cả hai đơn vị lấy mẫu."""
    return (p_bao < nguong) & (p_nhom < nguong)


def doc_cap(ten="so_sanh_loso_wnp"):
    a = pd.read_csv(VH / f"{ten}.csv")
    b = pd.read_csv(VH / f"{ten}_nhom.csv")[["lead_h", "a", "b", "ho", "p_holm"]]
    m = a.merge(b, on=["lead_h", "a", "b", "ho"], suffixes=("", "_nhom"))
    return m.assign(sig=co_y_nghia(m.p_holm, m.p_holm_nhom))


def _ve_hieu(ax, g, mau, dau, nhan, dich=0.0):
    x = g.lead_h + dich
    ax.errorbar(x, g.diff_km, yerr=[g.diff_km - g.ci_lo, g.ci_hi - g.diff_km], color=mau, lw=1, capsize=2,
                fmt="none")
    ax.plot(x, g.diff_km, color=mau, lw=1)
    ax.scatter(x[g.sig], g.diff_km[g.sig], marker=dau, s=22, color=mau, zorder=3, label=nhan)
    ax.scatter(x[~g.sig], g.diff_km[~g.sig], marker=dau, s=22, facecolor="white", edgecolor=mau, zorder=3)


def hinh_sai_so(cap, ra):
    s = pd.read_csv(VH / "sai_so_loso_wnp.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COT_DOI, 2.5))
    for i, m in enumerate(("PANG_v100", "CONS", "XGB-pp-D2", "TXTCr-pp-D2", "NET-anh-pp-D2")):
        g = s[s.model == m]
        x = g.lead_h + (i - 2) * 1.2
        a1.errorbar(x, g.mean_km, yerr=[g.mean_km - g.ci_lo, g.ci_hi - g.mean_km], color=MAU[i], marker=DAU[i],
                    ms=4, capsize=2, lw=1, label=TEN[m])
    a1.set(xlabel="Lead time (h)", ylabel="Mean track error (km)", xticks=(24, 48, 72, 96, 120))
    a1.legend(frameon=False, loc="upper left")
    a1.set_title("(a) Homogeneous sample, LOSO 2021-2025", loc="left")
    chon = [("NET-anh-pp-D2", "PANG_v100", "van_hanh", "NET-pp minus Pangu"),
            ("NET-anh-pp-D2", "CONS", "van_hanh", "NET-pp minus CONS"),
            ("CONS-NET", "CONS", "dong_thuan_sua", "CONS-NET minus CONS")]
    for i, (a, b, ho, nhan) in enumerate(chon):
        g = cap[(cap.a == a) & (cap.b == b) & (cap.ho == ho)]
        _ve_hieu(a2, g, MAU[(0, 1, 2)[i]], DAU[i], nhan, dich=(i - 1) * 1.5)
    a2.axhline(0, color="#8a8984", lw=0.8)
    a2.set(xlabel="Lead time (h)", ylabel="Paired difference (km)", xticks=(24, 48, 72, 96, 120))
    a2.legend(frameon=False, loc="lower left")
    a2.set_title("(b) Paired differences, 95% storm-bootstrap CI", loc="left")
    fig.savefig(ra / "fig_errors.pdf")
    plt.close(fig)


def hinh_nen(cap, ra):
    chon = [("NET-anh-FOUR-pp-D0", "FOUR_v200", "nen", "FourCastNet v2 (2021-2025)"),
            ("NET-anh-GRAP-pp-D0", "GRAP_v100", "nen", "GraphCast (2022-2025)"),
            ("NET-anh-tu2022-pp-D0", "PANG_v100", "nen", "Pangu (2022-2025)"),
            ("NET-anh-pp-D2", "PANG_v100", "van_hanh", "Pangu (2021-2025)")]
    fig, ax = plt.subplots(figsize=(COT_DON, 2.4))
    for i, (a, b, ho, nhan) in enumerate(chon):
        g = cap[(cap.a == a) & (cap.b == b) & (cap.ho == ho)]
        _ve_hieu(ax, g, MAU[i], DAU[i], nhan, dich=(i - 1.5) * 1.5)
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.set(xlabel="Lead time (h)", ylabel="Corrected minus raw (km)", xticks=(24, 48, 72, 96, 120))
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(ra / "fig_base_models.pdf")
    plt.close(fig)


def hinh_hieu_chuan(ra):
    h = pd.read_csv(VH / "hieu_chuan_NET-anh-pp_loso_D2.csv")
    fig, axs = plt.subplots(1, 3, figsize=(COT_DOI, 2.2), sharey=False)
    for ax, p in zip(axs, (0.5, 0.7, 0.9)):
        ax.axhline(p, color="#8a8984", lw=0.8, ls="--")
        ax.plot(h.lead_h, h[f"phu_goc_{p}"], color=MAU[1], marker=DAU[1], ms=4, label="Raw $\\sigma$")
        ax.errorbar(h.lead_h, h[f"phu_hc_{p}"], yerr=[h[f"phu_hc_{p}"] - h[f"phu_hc_{p}_lo"],
                                                    h[f"phu_hc_{p}_hi"] - h[f"phu_hc_{p}"]],
                    color=MAU[0], marker=DAU[0], ms=4, capsize=2, lw=1, label="Calibrated $c\\,\\sigma$")
        ax.plot(h.lead_h, h[f"phu_khi_hau_gfs_{p}"], color=MAU[2], marker=DAU[2], ms=4,
                label="Climatological cone")
        ax.set(xlabel="Lead time (h)", xticks=(24, 48, 72, 96, 120))
        ax.set_title(f"Nominal {int(p * 100)}%", loc="left")
    axs[0].set_ylabel("Empirical coverage")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.savefig(ra / "fig_calibration.pdf")
    plt.close(fig)


def hinh_co_che(ra):
    c = pd.read_csv(VH / "co_che_loso.csv")
    c = c[c.che_do == "tat_ca"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COT_DON, 1.9), sharex=True)
    for i, m in enumerate(("PANG_v100", "NET-anh-pp-D2")):
        g = c[c.model == m]
        mau, dau = (MAU[0], MAU[4])[i], (DAU[0], DAU[4])[i]
        a1.plot(g.lead_h, g.along, color=mau, marker=dau, ms=4, label=TEN[m])
        a2.plot(g.lead_h, g.cross, color=mau, marker=dau, ms=4, label=TEN[m])
    for ax, t in ((a1, "(a) Along-track (+ fast)"), (a2, "(b) Cross-track (+ right)")):
        ax.axhline(0, color="#8a8984", lw=0.8)
        ax.set(xlabel="Lead time (h)", xticks=(24, 72, 120))
        ax.set_title(t, loc="left")
    a1.set_ylabel("Mean bias (km)")
    a2.legend(frameon=False, loc="upper left")
    fig.savefig(ra / "fig_bias.pdf")
    plt.close(fig)


def main(ra):
    ra.mkdir(parents=True, exist_ok=True)
    cap = doc_cap()
    hinh_sai_so(cap, ra)
    hinh_nen(cap, ra)
    hinh_hieu_chuan(ra)
    hinh_co_che(ra)
    print("đã ghi:", sorted(p.name for p in ra.glob("fig_*.pdf")))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ket_qua" / "bai_bao" / "hinh")
