"""Huấn luyện mạng hiệu chỉnh trong kiểm định chéo lồng theo mùa: cấu hình và số epoch chọn bằng bỏ một mùa bên trong
các mùa train của lần ngoài, rồi huấn luyện lại trên toàn train với 5 seed và lấy trung bình."""
import numpy as np
import pandas as pd
import torch

from stormtrack.cv import LEADS, folds
from stormtrack.geo import dich_km, great_circle_km
from stormtrack.mang import MangHieuChinh, mat_mat_nll
from stormtrack.mau_mang import chuan_hoa
from stormtrack.thiet_bi import dat_seed

# chốt trước khi chạy (plans/2026-10-30-buoc5-mang-de-xuat-b6.md), không đổi sau khi xem kết quả
LUOI_MANG = [{"an": a, "dropout": d} for a in (32, 64) for d in (0.1, 0.3)]
EPOCH_TOI_DA, MOC = 60, 5
SEEDS = (0, 1, 2, 3, 4)
LR, WD, BATCH = 1e-3, 1e-4, 64
DON_VI = 100.0   # km; đích và đầu ra của mạng tính theo 100 km


BT = "-bt"   # đuôi tên mô hình khi cùng mô hình dự báo trên mask phụ (đầu vào best track của các ca test, bước 5c)


def _tensor(mau, idx, dev):
    f = lambda x: torch.as_tensor(x[idx], device=dev)
    return dict(anh=f(mau.anh), o=f(mau.o), tinh=f(mau.tinh), han=f(mau.han)), f(mau.dich) / DON_VI, f(mau.co_dich)


def _du_doan(models, mau, idx, dev, lo=256):
    """(seed, n, 5, 3) đầu ra của từng mô hình ở chế độ eval."""
    out = []
    for m in models:
        m.eval()
        with torch.no_grad():
            out.append(torch.cat([m(**_tensor(mau, idx[i:i + lo], dev)[0]) for i in range(0, len(idx), lo)]))
    return torch.stack(out).cpu().numpy()


def _sai_so_km(y, mau, idx):
    """Sai số great-circle (km) của dự đoán y (n, 5, 3) ở mọi hạn có đích."""
    co = mau.co_dich[idx]
    pla, plo = mau.pangu[idx, :, 0][co], mau.pangu[idx, :, 1][co]
    la, lo = dich_km(pla, plo, y[..., 0][co] * DON_VI, y[..., 1][co] * DON_VI)
    tla, tlo = dich_km(pla, plo, mau.dich[idx, :, 0][co], mau.dich[idx, :, 1][co])
    return great_circle_km(la, lo, tla, tlo)


def huan_luyen(mau, idx_train, cau_hinh, n_epoch, seed, tat, idx_danh_gia=None, moc=MOC, dev=None):
    """Mạng huấn luyện n_epoch trên idx_train (mau đã chuẩn hoá); kèm {epoch: sai số km trung bình trên idx_danh_gia}
    ở mỗi moc epoch."""
    dev = dev or torch.device("cpu")
    dat_seed(seed)
    m = MangHieuChinh(mau.cot_tinh, mau.cot_han, tat=tat, **cau_hinh).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    x, y, co = _tensor(mau, np.asarray(idx_train), dev)
    g = torch.Generator().manual_seed(seed)
    log = {}
    for ep in range(1, n_epoch + 1):
        m.train()
        perm = torch.randperm(len(idx_train), generator=g).to(dev)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:   # BatchNorm cần ít nhất 2 mẫu
                continue
            opt.zero_grad()
            loss = mat_mat_nll(m(**{k: v[b] for k, v in x.items()}), y[b], co[b])
            loss.backward()
            opt.step()
        if idx_danh_gia is not None and ep % moc == 0:
            log[ep] = float(_sai_so_km(_du_doan([m], mau, idx_danh_gia, dev)[0], mau, idx_danh_gia).mean())
    return m, log


def chon_long(mau, train_mask, tat, luoi=LUOI_MANG, epoch_toi_da=EPOCH_TOI_DA, moc=MOC, dev=None, seed=0, chi_danh_gia=None):
    """Cặp (cấu hình, epoch) có sai số great-circle trung bình nhỏ nhất gộp mọi mùa bỏ ra bên trong train; chi_danh_gia
    (mask) giới hạn mẫu được chấm của mùa bỏ ra (bước 5b: chỉ WP), mùa không còn mẫu chấm thì bỏ qua."""
    mua = mau.khoa.season.to_numpy()
    cham = np.ones(len(mua), bool) if chi_danh_gia is None else np.asarray(chi_danh_gia, bool)
    rows = []
    for ch in luoi:
        tong, dem = {}, 0
        for s in sorted(set(mua[train_mask])):
            tr_in = train_mask & (mua != s)
            te_in = np.where(train_mask & (mua == s) & cham)[0]
            if len(te_in) == 0:
                continue
            n_te = int(mau.co_dich[te_in].sum())
            m, log = huan_luyen(chuan_hoa(mau, tr_in), np.where(tr_in)[0], ch, epoch_toi_da, seed, tat,
                                idx_danh_gia=te_in, moc=moc, dev=dev)
            for ep, e in log.items():
                tong[ep] = tong.get(ep, 0.0) + e * n_te
            dem += n_te
        rows += [{**ch, "epoch": ep, "err_km": t / dem} for ep, t in sorted(tong.items())]
    bang = pd.DataFrame(rows)
    best = bang.loc[bang.err_km.idxmin()]
    return {"cau_hinh": {k: type(v)(best[k]) for k, v in luoi[0].items()}, "n_epoch": int(best.epoch), "bang": bang}


def du_bao(models, mau, idx, ten, dev=None):
    """Quỹ đạo hiệu chỉnh (trung bình độ dịch của các seed cộng vào Pangu) ở mọi hạn Pangu còn bám."""
    dev = dev or torch.device("cpu")
    idx = np.asarray(idx)
    y = _du_doan(models, mau, idx, dev)
    de, dn = y[..., 0].mean(0) * DON_VI, y[..., 1].mean(0) * DON_VI
    s2 = np.exp(2 * np.clip(y[..., 2], -3, 3)).mean(0) + (y[..., 0].var(0) + y[..., 1].var(0)) / 2
    ok = np.isfinite(mau.pangu[idx]).all(axis=2)
    i, j = np.nonzero(ok)
    la, lo = dich_km(mau.pangu[idx][i, j, 0], mau.pangu[idx][i, j, 1], de[i, j], dn[i, j])
    k = mau.khoa.iloc[idx[i]]
    return pd.DataFrame({"model": ten, "sid": k.sid.values, "t0": k.t0.values,
                         "lead_h": np.asarray(LEADS)[j], "lat": la, "lon": lo,
                         "sigma_km": np.sqrt(s2[i, j]) * DON_VI, "de_km": de[i, j], "dn_km": dn[i, j]})


def chay_mang(mau, design, tat=frozenset(), ten="NET", seeds=SEEDS, dev=None, seed_chon=0, chia=None, chi_danh_gia=None,
              **kw):
    """Quỹ đạo của mạng (cột fold) và bảng lựa chọn theo fold cho thiết kế "loso" hoặc "thoi_gian". Phần tử chia có
    mask thứ tư (mask phụ) thì cùng các mô hình của fold dự báo thêm trên đó, tên mô hình thêm đuôi BT."""
    out, chon = [], []
    for name, tr, te, *phu in chia if chia is not None else folds(mau.khoa, design):
        c = chon_long(mau, tr, tat, dev=dev, seed=seed_chon, chi_danh_gia=chi_danh_gia, **kw)
        mc = chuan_hoa(mau, tr)
        models = [huan_luyen(mc, np.where(tr)[0], c["cau_hinh"], c["n_epoch"], s, tat, dev=dev)[0] for s in seeds]
        out.append(du_bao(models, mc, np.where(te)[0], ten, dev=dev).assign(fold=name))
        if phu:
            out.append(du_bao(models, mc, np.where(phu[0])[0], ten + BT, dev=dev).assign(fold=name))
        chon.append({"fold": name, **c["cau_hinh"], "n_epoch": c["n_epoch"],
                     "err_trong": float(c["bang"].err_km.min()), "n_train": int(tr.sum())})
        # bỏ bản chuẩn hoá trước khi sang fold sau: mẫu pp D2 mỗi bản khoảng 2,7 GB, ba bản cùng lúc là vượt 9 GB
        del mc, models
    return pd.concat(out, ignore_index=True), pd.DataFrame(chon)


def du_bao_trong(mau, train_mask, cau_hinh, n_epoch, tat, seeds=SEEDS, chi_danh_gia=None, dev=None, ten="NET"):
    """Dự báo ngoài fold bên trong train của một lần ngoài: mỗi mùa train lần lượt bị giữ ra, train lại đúng cấu hình
    và số epoch đã chọn của lần ngoài (5 seed như mô hình cuối) trên các mùa còn lại, dự báo mùa giữ ra. Chỉ dùng để
    ước lượng hệ số hiệu chuẩn sigma mà không nhìn mùa test. Cột mua_trong là mùa bị giữ ra."""
    mua = mau.khoa.season.to_numpy()
    cham = np.ones(len(mua), bool) if chi_danh_gia is None else np.asarray(chi_danh_gia, bool)
    out = []
    for s in sorted(set(mua[train_mask])):
        tr_in = train_mask & (mua != s)
        te_in = np.where(train_mask & (mua == s) & cham)[0]
        if len(te_in) == 0:
            continue
        mc = chuan_hoa(mau, tr_in)
        models = [huan_luyen(mc, np.where(tr_in)[0], cau_hinh, n_epoch, sd, tat, dev=dev)[0] for sd in seeds]
        out.append(du_bao(models, mc, te_in, ten, dev=dev).assign(mua_trong=s))
        del mc, models
    return pd.concat(out, ignore_index=True)
