"""Đối chứng B6: TianXing-TC (Yuan và cs. 2026) tái huấn luyện từ code công bố (github.com/Vsooong/tianxing-tc, commit
0a82c23, MIT) trên cùng mẫu và cùng cách chia với mạng đề xuất.

Giữ đúng code công bố: CyclonePredictionModel(use_field=True) (GRU, không attention), MSE có mặt nạ nhân 10,
AdaBelief lr 1,5e-4, StepLR 2 epoch gamma 0,7, batch 32, đích lon, lat tuyệt đối chuẩn hoá bằng hằng WPAC của họ. Bài
báo ghi Soft-DTW và attention nhưng code công bố không có; mẫu của mình không có nhãn cường độ nên kênh MSW, MSLP không
vào mất mát. Một thành viên (Pangu) thay cho 15 thành viên TianXing."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from stormtrack.cv import LEADS, folds
from stormtrack.geo import dich_km, great_circle_km, wrap_lon
from stormtrack.huan_luyen import BT
from stormtrack.mau_mang import chuan_hoa
from stormtrack.thiet_bi import dat_seed
from stormtrack.tianxing.cyclone_model import CyclonePredictionModel

SHA256_GOC = "bdfa731d82bdd1d620df8c54454bd6ba8eab40f84c9263d95455889ad9c60d8c"
LON_TB, LON_DL, LAT_TB, LAT_DL = 132.260497, 15.0, 19.050167, 7.0   # hằng WPAC trong test_cyclone_model.py
EPOCHS = (5, 10, 20, 30)   # StepLR đưa lr về khoảng 1e-7 sau 30 epoch nên không cần dài hơn
# lr 1,5e-4 của code công bố không hội tụ trên mẫu nhỏ này (khoảng 1.100 lần khởi tạo, đích tuyệt đối); cho chọn lồng
# thêm lr 1e-3 để B6 có cùng cơ hội điều chỉnh như mạng đề xuất. Chọn bằng bỏ một mùa bên trong.
LR_B6 = (1.5e-4, 1e-3)
SEEDS = (0, 1, 2, 3, 4)
BATCH = 32


def chuan_lonlat(lon, lat):
    return (wrap_lon(lon) - LON_TB) / LON_DL, (np.asarray(lat, float) - LAT_TB) / LAT_DL


def giai_lonlat(a, b):
    return wrap_lon(np.asarray(a) * LON_DL + LON_TB), np.asarray(b) * LAT_DL + LAT_TB


class _BanDu(torch.nn.Module):
    """TXTCr: cộng vị trí Pangu chuẩn hoá vào kênh lon, lat của mạng gốc. Lớp cuối của code công bố là
    fc2(cat[đặc trưng, quỹ đạo Pangu]) nên phải tự học ánh xạ đồng nhất; trên khoảng 900 mẫu nó học thuộc vị trí tuyệt
    đối (mùa 2025: train 110 km, test 271 km so với Pangu 152,6 km) còn bản dư về ngang Pangu (148,9 km)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, **k):
        y = self.m(**k)
        p = torch.stack([k["pred_lons"], k["pred_lats"]], 2)[:, 1:]
        return torch.cat([y[..., :2], y[..., 2:] + p], 2)


def tao_mang_b6(factor_dim, du=False):
    net = CyclonePredictionModel(field_dim=16, image_dim=1, factor_dim=factor_dim, use_field=True)
    return _BanDu(net) if du else net


def _quy_dao_vao(mau, idx):
    """Pangu ở hạn 0 (best track t0) và 24-120 h; hạn mất dấu lấy vị trí hạn trước (chỉ làm đầu vào)."""
    lat0 = mau.tinh[idx, mau.cot_tinh.index("lat0")]
    lon0 = mau.tinh[idx, mau.cot_tinh.index("lon0")]
    la = np.concatenate([lat0[:, None], mau.pangu[idx, :, 0]], axis=1)
    lo = np.concatenate([lon0[:, None], mau.pangu[idx, :, 1]], axis=1)
    la, lo = pd.DataFrame(la).ffill(axis=1).to_numpy(), pd.DataFrame(lo).ffill(axis=1).to_numpy()
    return chuan_lonlat(lo, la)


def dau_vao_b6(mau, mc, idx, dev):
    """mau: bản chưa chuẩn hoá (lấy vị trí), mc: bản đã chuẩn hoá theo train."""
    f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
    anh = F.interpolate(f(mc.anh[idx, 2:3]), size=(101, 101), mode="bilinear", align_corners=False)
    a, b = _quy_dao_vao(mau, idx)
    return dict(images=anh, factors=f(np.concatenate([mc.tinh[idx], mc.han[idx, 0]], axis=1)), fields=f(mc.o[idx]),
                pred_lons=f(a), pred_lats=f(b))


def _dich_chuan(mau, idx):
    """(n, 5, 2) lon, lat thật chuẩn hoá; NaN ở hạn không có đích."""
    la, lo = dich_km(mau.pangu[idx, :, 0], mau.pangu[idx, :, 1], mau.dich[idx, :, 0], mau.dich[idx, :, 1])
    a, b = chuan_lonlat(lo, la)
    return np.stack([a, b], axis=2).astype(np.float32)


def mat_mat_b6(out, dich, co):
    """MSE có mặt nạ nhân 10 như training_step công bố, chỉ trên kênh lon, lat (2, 3) ở hạn có đích."""
    w = co[..., None].float().expand(-1, -1, 2)
    d = (out[..., 2:] - torch.nan_to_num(dich)) ** 2 * w
    return 10 * d.sum() / w.sum().clamp(min=1)


def _train(mau, mc, idx_tr, n_epoch, seed, dev, idx_dg=None, moc=EPOCHS, lr=1.5e-4, du=False):
    from adabelief_pytorch import AdaBelief
    dat_seed(seed)
    x = dau_vao_b6(mau, mc, idx_tr, dev)
    net = tao_mang_b6(x["factors"].shape[1], du).to(dev)
    opt = AdaBelief(net.parameters(), lr=lr, eps=1e-16, betas=(0.9, 0.999), weight_decouple=True,
                    print_change_log=False)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.7)
    y = torch.as_tensor(_dich_chuan(mau, idx_tr), device=dev)
    co = torch.as_tensor(mau.co_dich[idx_tr], device=dev)
    g = torch.Generator().manual_seed(seed)
    log = {}
    for ep in range(1, n_epoch + 1):
        net.train()
        perm = torch.randperm(len(idx_tr), generator=g).to(dev)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            opt.zero_grad()
            mat_mat_b6(net(**{k: v[b] for k, v in x.items()}), y[b], co[b]).backward()
            opt.step()
        sch.step()
        if idx_dg is not None and ep in moc:
            log[ep] = float(_sai_so(mau, idx_dg, _du_doan([net], mau, mc, idx_dg, dev)).mean())
    return net, log


def _du_doan(nets, mau, mc, idx, dev, lo=32):
    """(n, 5, 2) lat, lon trung bình các mạng."""
    out = []
    for net in nets:
        net.eval()
        with torch.no_grad():
            y = torch.cat([net(**dau_vao_b6(mau, mc, idx[i:i + lo], dev)) for i in range(0, len(idx), lo)])
        lon, lat = giai_lonlat(y[..., 2].cpu().numpy(), y[..., 3].cpu().numpy())
        out.append(np.stack([lat, lon], axis=2))
    return np.stack(out)


def _trung_binh(p):
    """Trung bình vị trí của các mạng theo vectơ đơn vị (đúng cả khi qua kinh tuyến 180)."""
    la, lo = np.radians(p[..., 0]), np.radians(p[..., 1])
    v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]).mean(axis=1)
    return np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))), wrap_lon(np.degrees(np.arctan2(v[1], v[0])))


def _sai_so(mau, idx, p):
    la, lo = _trung_binh(p)
    co = mau.co_dich[idx]
    tla, tlo = dich_km(mau.pangu[idx, :, 0], mau.pangu[idx, :, 1], mau.dich[idx, :, 0], mau.dich[idx, :, 1])
    return great_circle_km(la[co], lo[co], tla[co], tlo[co])


def chay_b6(mau, design, epochs=EPOCHS, seeds=SEEDS, lrs=LR_B6, dev=None, du=False, chia=None, chi_danh_gia=None,
            tam=None):
    """Quỹ đạo TXTC, hoặc TXTCr khi du (cột fold), và bảng (lr, số epoch) đã chọn theo fold.

    tam: thư mục lưu kết quả từng fold; fold đã có file thì đọc lại, không train (mỗi fold tự đặt seed nên kết quả
    như chạy liền). Lượt TXTCr loso D2 dài 6-8 h, máy treo giữa chừng thì không mất các fold đã xong."""
    dev = dev or torch.device("cpu")
    mua = mau.khoa.season.to_numpy()
    out, chon = [], []
    cham = np.ones(len(mua), bool) if chi_danh_gia is None else np.asarray(chi_danh_gia, bool)
    for name, tr, te, *phu in chia if chia is not None else folds(mau.khoa, design):
        if tam is not None and (Path(tam) / f"fold_{name}.csv").exists():
            out.append(pd.read_csv(Path(tam) / f"fold_{name}.csv", parse_dates=["t0"], dtype={"fold": str}))
            chon.append(pd.read_csv(Path(tam) / f"chon_{name}.csv").iloc[0].to_dict())
            continue
        tong, dem = {(lr, ep): 0.0 for lr in lrs for ep in epochs}, 0
        for s in sorted(set(mua[tr])):
            tr_in, te_in = tr & (mua != s), np.where(tr & (mua == s) & cham)[0]
            if len(te_in) == 0:
                continue
            n_te = int(mau.co_dich[te_in].sum())
            mc_in = chuan_hoa(mau, tr_in)
            for lr in lrs:
                _, log = _train(mau, mc_in, np.where(tr_in)[0], max(epochs), 0, dev, te_in, epochs, lr, du)
                for ep in epochs:
                    tong[lr, ep] += log[ep] * n_te
            dem += n_te
            del mc_in  # giải phóng trước lần chuẩn hoá sau: mỗi bản 2,3 GB ở D2, giữ hai bản cùng lúc thì OOM
        lr, n_ep = min(tong, key=tong.get)
        mc = chuan_hoa(mau, tr)
        nets = [_train(mau, mc, np.where(tr)[0], n_ep, s, dev, lr=lr, du=du)[0] for s in seeds]
        ten = "TXTCr" if du else "TXTC"
        fold = []
        # mask phụ (bước 5c): cùng các mạng dự báo trên đầu vào best track của các ca test, tên thêm đuôi BT
        for m, ten_m in [(te, ten)] + ([(phu[0], ten + BT)] if phu else []):
            idx = np.where(m)[0]
            la, lo = _trung_binh(_du_doan(nets, mau, mc, idx, dev))
            ok = np.isfinite(mau.pangu[idx]).all(axis=2)
            i, j = np.nonzero(ok)
            k = mau.khoa.iloc[idx[i]]
            fold.append(pd.DataFrame({"model": ten_m, "sid": k.sid.values, "t0": k.t0.values,
                                      "lead_h": np.asarray(LEADS)[j], "lat": la[i, j], "lon": lo[i, j], "fold": name}))
        out.append(pd.concat(fold, ignore_index=True))
        chon.append({"fold": name, "lr": lr, "n_epoch": n_ep, "err_trong": tong[lr, n_ep] / dem, "n_train": int(tr.sum()),
                     "n_tham_so": sum(p.numel() for p in nets[0].parameters())})
        del mc, nets
        if tam is not None:
            Path(tam).mkdir(parents=True, exist_ok=True)
            out[-1].to_csv(Path(tam) / f"fold_{name}.csv", index=False)
            pd.DataFrame([chon[-1]]).to_csv(Path(tam) / f"chon_{name}.csv", index=False)
    return pd.concat(out, ignore_index=True), pd.DataFrame(chon)
