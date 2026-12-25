import torch

from scripts.verify_shared_floor import between_eigenvalues, center, error_shares


def _toy(k=12, d=20, per=60):
    g = torch.Generator().manual_seed(0)
    y = torch.arange(k).repeat_interleave(per)
    x = 3 * torch.randn(k, d, generator=g)[y] + torch.randn(k * per, d, generator=g)
    return center(x), y


def test_floor_holds_for_any_low_dimensional_decoder_and_is_attained():
    x, y = _toy()
    ev = between_eigenvalues(x, y)
    energy = float(x.pow(2).sum(1).mean())
    for m in (1, 4, 8):
        floor = float(ev[m:].sum()) / energy
        for seed in range(5):
            g = torch.Generator().manual_seed(seed)
            basis = torch.linalg.qr(torch.randn(x.shape[1], m, generator=g))[0]
            dec = torch.tanh(x @ basis) @ basis.T + 0.1 * torch.randn(1, x.shape[1], generator=g)
            assert error_shares(x, dec, y)["shared"] >= floor - 1e-6
        mu = torch.stack([x[y == c].mean(0) for c in range(12)]).double()
        top = torch.linalg.eigh(mu.T @ mu)[1][:, -m:].float()
        assert abs(error_shares(x, x @ top @ top.T, y)["shared"] - floor) < 1e-5


def test_floor_vanishes_with_enough_dimensions():
    x, y = _toy()
    assert float(between_eigenvalues(x, y)[11:].sum()) < 1e-6
