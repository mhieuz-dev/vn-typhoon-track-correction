"""Chia kiểm định chéo theo mùa bão (thiet_ke_paper.md mục 4): bỏ một mùa 2021-2025, và chia theo thời gian."""
import numpy as np

SEASONS = (2021, 2022, 2023, 2024, 2025)
LEADS = (24, 48, 72, 96, 120)
# 2026 là bài kiểm tra cuối, chỉ chạy khi mô hình đề xuất đã chốt; mọi đường chia ở đây từ chối nó
TRAIN_THOI_GIAN, TEST_THOI_GIAN = (2021, 2022, 2023), (2024, 2025)


def them_mua(df, storms):
    """Thêm cột season (SEASON của IBTrACS) theo sid: bão kéo qua giao thừa thuộc trọn một mùa."""
    mua = storms.drop_duplicates("sid").set_index("sid").season
    return df.assign(season=df.sid.map(mua).astype(int))


def folds(df, design):
    """[(tên, mask train, mask test)] trên df.season: "loso" giữ lần lượt từng mùa làm test, "thoi_gian" train
    2021-2023, test 2024-2025."""
    s = df.season.to_numpy()
    if not np.isin(s, SEASONS).all():
        raise ValueError(f"có mùa ngoài {SEASONS}: {sorted(set(s) - set(SEASONS))}")
    if design == "loso":
        return [(str(y), s != y, s == y) for y in SEASONS]
    if design == "thoi_gian":
        return [("2024-2025", np.isin(s, TRAIN_THOI_GIAN), np.isin(s, TEST_THOI_GIAN))]
    raise ValueError(f"thiết kế không hợp lệ: {design}")


def folds_tang(khoa, design):
    """Như folds nhưng cho tầng mở rộng bước 5b (khoa có season và basin): test chỉ là WP của mùa giữ ra, train bỏ mùa
    đó ở MỌI lưu vực (cùng ngày có chung trạng thái khí quyển); năm 2018-2020 chỉ vào train. Với lưu vực khác WP,
    season là năm dương lịch của t0."""
    s, wp = khoa.season.to_numpy(), (khoa.basin == "WP").to_numpy()
    if (s >= 2026).any():
        raise ValueError("có mẫu 2026: mùa này khoá cho kiểm tra cuối")
    if design == "loso":
        return [(str(y), s != y, (s == y) & wp) for y in SEASONS]
    if design == "thoi_gian":
        return [("2024-2025", s <= max(TRAIN_THOI_GIAN), np.isin(s, TEST_THOI_GIAN) & wp)]
    raise ValueError(f"thiết kế không hợp lệ: {design}")
