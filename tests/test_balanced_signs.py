import pytest
import torch

from ctq_kd.core import logit_standardize
from scripts.shared_error import class_means
from scripts.balanced_signs import ARMS, BLOCKS, balanced_targets, check_balance, class_signs, score, slope


def _toy(n=20000, k=100):
    g = torch.Generator().manual_seed(1)
    y = torch.arange(n) % k
    t = 5 * torch.eye(k)[y] + 0.5 * torch.randn(k, k, generator=g)[y] + 0.4 * torch.randn(n, k, generator=g)
    return t, t + 0.3 * torch.randn(k, k, generator=g)[y], y, torch.arange(n - 2000)


def test_arms_hold_the_same_two_targets_per_image_and_differ_in_sharing():
    t, dec, y, fit = _toy()
    out, stats = balanced_targets(t, dec, y, fit, 11)
    assert set(out) == set(ARMS)
    z = logit_standardize(t)
    for a in ARMS:
        assert torch.equal(out[a][len(fit):], z[len(fit):])
        assert torch.equal(out[a].argmax(1), t.argmax(1))
        assert torch.allclose(logit_standardize(out[a]), out[a], atol=1e-3)
    assert stats["bal_class_p"]["shared_share_logit"] > 0.9 and stats["bal_image_p"]["shared_share_logit"] < 0.2
    broken = {**out, "bal_image_p": out["bal_class_p"]}
    with pytest.raises(ValueError):
        check_balance(broken, stats, fit)


def test_class_signs_balanced_and_blocks_differ():
    s = [class_signs(100, 1000 + b) for b in BLOCKS]
    assert all(float(v.sum()) == 0 for v in s) and len({tuple(v.tolist()) for v in s}) == len(BLOCKS)


def test_score_needs_every_run_and_both_conditions():
    acc = {a: {s: 68.0 + 0.1 * (s % 3) + (0.8 if "image" in a else 0.0) for s in BLOCKS} for a in ARMS}
    r = score(acc)
    assert r["passes"] and abs(r["D_mean"] - 0.8) < 1e-9
    small = {a: {s: v - (0.5 if "image" in a else 0.0) for s, v in m.items()} for a, m in acc.items()}
    assert score(small)["one_sided_95_lower"] > 0 and not score(small)["passes"]
    del acc["bal_image_m"][18]
    assert score(acc) == {"complete": False, "missing_runs": 1}


def test_slope_is_one_for_a_student_that_copies_and_small_for_random_signs():
    t, dec, y, fit = _toy()
    out, _ = balanced_targets(t, dec, y, fit, 11)
    e = class_means((out["bal_class_p"][fit] - out["bal_class_m"][fit]) / 2, y[fit])
    assert abs(slope(out["bal_class_p"][fit], out["bal_class_m"][fit], y[fit], e) - 1) < 1e-3
    assert abs(slope(out["bal_image_p"][fit], out["bal_image_m"][fit], y[fit], e)) < 0.1
