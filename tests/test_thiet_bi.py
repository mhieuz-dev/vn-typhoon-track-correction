import torch

from stormtrack.thiet_bi import dat_seed, thiet_bi


def test_dat_seed_lap_lai():
    dat_seed(0)
    a = torch.rand(3)
    dat_seed(0)
    assert torch.equal(a, torch.rand(3))


def test_thiet_bi_tra_ve_device():
    assert isinstance(thiet_bi(), torch.device)
