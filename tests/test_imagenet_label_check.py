import torch

from scripts.diagnose_imagenet_labels import K, least_squares, measure, tail_rows


def test_least_squares_recovers_group_rows_from_mixed_rows():
    g = torch.Generator().manual_seed(0)
    m = torch.randn(20, 6, generator=g)
    i, j = torch.randint(20, (4000,), generator=g), torch.randint(20, (4000,), generator=g)
    w = torch.rand(4000, generator=g)
    z = w[:, None] * m[i] + (1 - w)[:, None] * m[j]
    assert torch.allclose(least_squares(i, j, w, 1 - w, z, 20, 1e-4), m, atol=1e-2)


def test_measures_and_tail_fit():
    g = torch.Generator().manual_seed(0)
    top = torch.arange(3000) % 3
    p = torch.softmax(2 * torch.randn(3, K, generator=g)[top] + 0.1 * torch.randn(3000, K, generator=g), 1)
    u = torch.full_like(p, 1 / K)
    assert abs(measure(p, u, 1.0)["signal_lost"] - 1) < 1e-5 and measure(p, p, 1.0)["kl"] == 0
    tail = torch.ones_like(p).scatter_(1, p.topk(5, 1).indices, 0.0)
    flat, fit = tail / tail.sum(1, keepdim=True), tail_rows(p, tail, top)[top].exp() * tail
    mass, fit = (p * tail).sum(1, keepdim=True), fit / fit.sum(1, keepdim=True)
    head = p * (1 - tail)
    assert measure(p, head + mass * fit, 1.0)["kl"] < 0.1 * measure(p, head + mass * flat, 1.0)["kl"]
