import torch

from scripts.diagnose_imagenet_labels import K, least_squares, measure, tail_rows, verdict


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


def test_verdict_uses_the_strongest_average_and_every_temperature():
    def res(code, limit=1.0):
        return {"image_mean_limit_kl": limit, "held_out": {"class_mean_logit": {"kl": 1.3}, "image_mean_logit": {"kl": 1.1}, "vq4B_image_residual": {"kl": code}, "vq4B_class_residual": {"kl": 0.8}}}

    good = {"T20": res(0.7), "T2": res(0.9)}
    assert verdict(good)["gate_open"] and not verdict(good)["vq4B_class_residual"]["passes"]
    assert not verdict({"T20": res(0.76), "T2": res(0.5)})["gate_open"]
    assert not verdict({"T20": res(0.7), "T2": res(1.05)})["gate_open"]
