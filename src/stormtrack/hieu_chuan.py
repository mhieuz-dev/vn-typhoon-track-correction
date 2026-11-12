"""Hiệu chuẩn độ bất định của NET. Mạng cho mỗi dự báo một sigma (độ lệch chuẩn mỗi trục của Gauss 2 chiều đẳng hướng,
km), nên khoảng cách r từ dự báo tới vị trí thật có r/sigma theo phân phối Rayleigh. Nón xác suất p có bán kính
sigma * sqrt(-2 ln(1 - p)). Hệ số co giãn c (sigma mới = c * sigma) ước lượng hợp lý cực đại: c^2 = trung bình(r^2 /
sigma^2) / 2; c > 1 nghĩa là mạng quá tự tin. Chỉ được ước lượng c trên dữ liệu train (dự báo ngoài fold bên trong)."""
import numpy as np


def ban_kinh(sigma, p):
    return np.asarray(sigma, dtype=float) * np.sqrt(-2 * np.log(1 - p))


def he_so_scale(r, sigma):
    r, sigma = np.asarray(r, dtype=float), np.asarray(sigma, dtype=float)
    return float(np.sqrt(np.mean((r / sigma) ** 2) / 2))


def do_phu(r, sigma, p, c=1.0):
    """Tỉ lệ vị trí thật nằm trong nón xác suất p (sigma nhân c)."""
    return float(np.mean(np.asarray(r, dtype=float) <= ban_kinh(c * np.asarray(sigma, dtype=float), p)))


def nll(r, sigma):
    """Âm log hợp lý của sai số 2 chiều (đông, bắc) theo Gauss đẳng hướng, bỏ hằng số chung."""
    r, sigma = np.asarray(r, dtype=float), np.asarray(sigma, dtype=float)
    return np.log(2 * np.pi * sigma**2) + r**2 / (2 * sigma**2)


def do_phu_ci(df, p, c=1.0, n_boot=1000, seed=0):
    """(độ phủ, cận 2,5 %, cận 97,5 %) với bootstrap lấy lại theo cơn bão (cột sid, r_km, sigma_km)."""
    trong = (df.r_km.to_numpy() <= ban_kinh(c * df.sigma_km.to_numpy(), p)).astype(float)
    g = df.assign(trong=trong).groupby("sid").trong.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    s, n = g["sum"].to_numpy()[idx].sum(1), g["size"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(s / n, [0.025, 0.975])
    return float(trong.mean()), float(lo), float(hi)
