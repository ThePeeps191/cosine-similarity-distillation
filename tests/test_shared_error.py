import torch

from scripts.shared_error import class_means, error_split, random_signs, repair, shared_error_logits, topk_logits
from simhash_csd.core import logit_standardize


def _toy(n=2000, k=10):
    g = torch.Generator().manual_seed(1)
    y = torch.arange(n) % k
    mu = 3 * torch.eye(k) + 0.5 * torch.randn(k, k, generator=g)
    t = mu[y] + 0.4 * torch.randn(n, k, generator=g)
    blind = t + 1.2 * torch.randn(k, k, generator=g)[y]
    return t, blind, y, torch.arange(n - 200)


def test_shared_part_never_exceeds_total_and_repair_removes_it():
    t, blind, y, fit = _toy()
    a = error_split(t[fit], blind[fit], y[fit])
    b = error_split(t[fit], repair(t, blind, y, fit)[fit], y[fit])
    assert a["zkl_shared"] <= a["zkl"] + 1e-6
    assert b["zkl_shared"] < 0.05 * a["zkl_shared"] and b["zkl"] < 0.2 * a["zkl"]


def test_flip_matches_zkl_but_not_shared_part():
    t, blind, y, fit = _toy()
    arms, gain = shared_error_logits(t, blind, y, fit)
    s, f = (error_split(t[fit], arms[k][fit], y[fit]) for k in ("same", "flip"))
    assert abs(s["zkl"] - f["zkl"]) < 1e-3 and 0.5 < gain["flip"] < 3
    h = error_split(t[fit], arms["half"][fit], y[fit])
    assert abs(s["zkl"] - h["zkl"]) < 1e-3 and f["zkl_shared"] < h["zkl_shared"] < s["zkl_shared"]
    assert f["zkl_shared"] < 0.4 * s["zkl_shared"]
    err = class_means((arms["flip"] - logit_standardize(t))[fit], y[fit])
    assert err.abs().max() < 1e-5


def test_signs_balanced_and_class_stats_ignore_heldout_rows():
    t, blind, y, fit = _toy()
    s = random_signs(y)
    assert all(abs(float(s[y == c].sum())) <= 1 for c in range(10))
    assert abs(float((random_signs(y, 3, 4) < 0).float().mean()) - 0.25) < 0.01 and not torch.equal(s, random_signs(y, 1))
    other = blind.clone()
    other[-200:] = 100 * torch.randn(200, 10)
    assert torch.equal(repair(t, blind, y, fit)[fit], repair(t, other, y, fit)[fit])


def test_topk_keeps_probabilities():
    t, *_ = _toy()
    p, q = torch.softmax(t / 2, 1), torch.softmax(topk_logits(t, 3) / 2, 1)
    v, i = p.topk(3, 1)
    assert torch.allclose(q.gather(1, i), v, atol=1e-5) and torch.allclose(q.sum(1), torch.ones(len(q)))

