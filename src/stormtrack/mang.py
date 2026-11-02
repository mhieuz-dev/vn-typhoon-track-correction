"""Mạng hiệu chỉnh quỹ đạo Pangu: CNN ảnh Himawari, CNN ô gió GFS dùng chung mọi hạn, MLP đặc trưng vô hướng, GRU qua
5 hạn; đầu ra độ dịch (đông, bắc, đơn vị 100 km) và log độ lệch chuẩn. Nhóm đầu vào trong `tat` bị thay bằng 0 (ảnh,
ô gió: embedding 0; cột vô hướng: giá trị 0) để làm ablation mà không đổi kiến trúc."""
import torch
from torch import nn

NHOM = ("anh", "o", "dan", "tan", "sst")
_COT = {
    "dan": lambda c: c.startswith(("steer", "venti", "shear", "lech")),
    "tan": lambda c: c in ("do_tan_pf", "f_de", "f_dn"),
    "sst": lambda c: c.startswith("sst_"),
    "anh": lambda c: c.startswith("anh_thieu"),   # cờ thiếu (bước 5b) tắt cùng nhánh của nó
    "o": lambda c: c.startswith("o_thieu"),
}
LOG_SIGMA = (-3.0, 3.0)


def cot_cua_nhom(nhom, cot):
    """Chỉ số các cột thuộc nhóm (kể cả cột cờ thiếu "<tên>_thieu" của chúng)."""
    return [i for i, c in enumerate(cot) if _COT[nhom](c.removesuffix("_thieu"))]


def _cnn(c_in, kenh):
    lop = []
    for c in kenh:
        lop += [nn.Conv2d(c_in, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.SiLU()]
        c_in = c
    return nn.Sequential(*lop, nn.AdaptiveAvgPool2d(1), nn.Flatten())


class MangHieuChinh(nn.Module):
    def __init__(self, cot_tinh, cot_han, an=64, dropout=0.2, tat=frozenset()):
        super().__init__()
        self.tat = frozenset(tat)
        assert self.tat <= set(NHOM), self.tat
        bo = [i for g in self.tat & set(_COT) for i in cot_cua_nhom(g, cot_tinh)]
        bo_h = [i for g in self.tat & set(_COT) for i in cot_cua_nhom(g, cot_han)]
        self.register_buffer("giu_tinh", torch.ones(len(cot_tinh)).index_fill_(0, torch.tensor(bo, dtype=torch.long), 0))
        self.register_buffer("giu_han", torch.ones(len(cot_han)).index_fill_(0, torch.tensor(bo_h, dtype=torch.long), 0))
        self.anh = _cnn(3, (16, 32, 64))
        self.o = _cnn(16, (32, 64))
        self.tinh = nn.Sequential(nn.Linear(len(cot_tinh), an), nn.SiLU(), nn.Linear(an, an))
        self.h0 = nn.Linear(64 + 64 + an, an)
        self.vao = nn.Linear(64 + len(cot_han), an)
        self.gru = nn.GRU(an, an, batch_first=True)
        self.ra = nn.Sequential(nn.Dropout(dropout), nn.Linear(an, 3))

    def forward(self, anh, o, tinh, han):
        n, t = o.shape[:2]
        e_anh = self.anh(anh)
        e_o = self.o(o.reshape(n * t, *o.shape[2:])).reshape(n, t, -1)
        if "anh" in self.tat:
            e_anh = torch.zeros_like(e_anh)
        if "o" in self.tat:
            e_o = torch.zeros_like(e_o)
        e_t = self.tinh(tinh * self.giu_tinh)
        h0 = torch.tanh(self.h0(torch.cat([e_anh, e_o[:, 0], e_t], dim=1)))
        x = self.vao(torch.cat([e_o[:, 1:], han * self.giu_han], dim=2))
        y, _ = self.gru(x, h0[None])
        return self.ra(y)


def mat_mat_nll(du_doan, dich, co_dich):
    """NLL Gauss đẳng hướng 2 chiều (bỏ hằng số), trung bình trên các hạn có đích; dich cùng đơn vị với du_doan."""
    log_s = du_doan[..., 2].clamp(*LOG_SIGMA)
    r2 = ((du_doan[..., :2] - torch.nan_to_num(dich)) ** 2).sum(-1)
    nll = 2 * log_s + r2 / (2 * torch.exp(2 * log_s))
    w = co_dich.float()
    return (nll * w).sum() / w.sum().clamp(min=1)
