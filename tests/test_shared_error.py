import torch

from scripts.shared_error import class_means, error_split, random_signs, repair, shared_error_logits, topk_logits
from scripts.verify_repair_groups import repair_by, repair_topk, wrong_labels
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



def test_repair_by_any_grouping_removes_exactly_the_energy_of_the_group_means():
    k = 10
    t, blind, y, _ = _toy(40000)

    def reduction(g):
        return float(((t - blind) ** 2).sum(1).mean() - ((t - repair_by(t, blind, g, k, int8=False)) ** 2).sum(1).mean())

    for g in (wrong_labels(y, k, 0.5), blind.argmax(1), torch.zeros_like(y), torch.arange(len(y)) // 7 % k):
        assert reduction(g) >= -1e-4
    full, bar = reduction(y), float(class_means(blind - t, y).mean(0).pow(2).sum())
    for w in (0.1, 0.3):
        g, a = wrong_labels(y, k, w), w * k / (k - 1)
        assert abs(float((g != y).float().mean()) - w) < 1e-3
        assert abs(reduction(g) / ((1 - a) ** 2 * (full - bar) + bar) - 1) < 0.03


def test_topk_repair_uses_fit_rows_only_and_no_label():
    t, _, _, fit = _toy()
    a = repair_topk(t, 3, fit)
    s = topk_logits(t, 3)
    assert torch.allclose(a[fit], repair_by(t[fit], s[fit], s[fit].argmax(1), 10))
    other = t.clone()
    other[-200:] = 50 * torch.randn(200, 10)
    assert torch.equal(a[fit], repair_topk(other, 3, fit)[fit])
