"""Chọn thiết bị cho PyTorch có giới hạn VRAM, và cố định seed để huấn luyện lặp lại được."""
import random

import numpy as np
import torch


def thiet_bi(frac=0.75):
    """GPU nếu có (giới hạn frac VRAM của tiến trình này), không thì CPU."""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
        return torch.device("cuda")
    return torch.device("cpu")


def dat_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
