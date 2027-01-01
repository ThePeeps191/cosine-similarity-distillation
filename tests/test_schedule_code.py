import hashlib
import json
import math
import os

import numpy as np
import pytest
import torch

import scripts.run_schedule_code as q
from scripts import run_label_storage_pilot as base
from scripts import run_lpqld_head_to_head as h

CPU = torch.device("cpu")


def _logits(n=3000):
    g = torch.Generator().manual_seed(0)
    z = 120 * torch.randn(n, 1000, generator=g) * (1 / torch.arange(1, 1001) ** 0.7) @ torch.linalg.qr(torch.randn(1000, 1000, generator=g))[0]
    return z - z.mean(1, keepdim=True)


def test_encoder_minimizes_the_second_order_kl():
    """Against a brute-force search over every word of one code."""
    g = torch.Generator().manual_seed(1)
    z, mean, c = _logits(6), torch.zeros(1000), 0.5 * torch.randn(3, 16, 1000, generator=g)
    w = torch.tensor(q.WEIGHTS[q.OURS])
    k0 = torch.randint(16, (6, 3), generator=g).to(torch.uint8)
    k = q.encode(c[:1], z, mean, k0[:, :1], w, 1)
    for n in range(6):
        cost = []
        for j in range(16):
            d, total = c[0, j] - z[n], 0.0
            for t, v in zip(q.TEMPS, w):
                p = torch.softmax(z[n] / t, 0)
                total += float(v * ((p * d**2).sum() - (p * d).sum() ** 2))
            cost.append(total)
        assert cost[int(k[n, 0])] <= min(cost) * (1 + 1e-4)


def test_optimized_files_have_the_format_of_ordinary_pq_and_lower_its_kl():
    z = _logits()
    mean = z.mean(0).half()
    start = dict(zip(q.FILES, h.fit_code(z - mean.float(), 4, torch.Generator().manual_seed(0))))
    new = q.optimize(z, mean.float(), start, q.WEIGHTS[q.OURS], rounds=2)
    assert {n: (x.shape, x.dtype) for n, x in start.items()} == {n: (x.shape, x.dtype) for n, x in new.items()}

    def kl(f):
        c = torch.bmm(torch.from_numpy(f["words.f16"]).float(), (torch.from_numpy(f["basis.i8"]).float() * torch.from_numpy(f["basis_scale.f32"])).reshape(4, 8, 1000))
        a = mean.float() + q.decode(c, torch.from_numpy(f["codes.u8"]))
        return sum(v * t * t * float((torch.softmax(z / t, 1) * (torch.log_softmax(z / t, 1) - torch.log_softmax(a / t, 1))).sum(1).mean()) for t, v in zip(q.TEMPS, q.WEIGHTS[q.OURS]))

    assert kl(new) < kl(start)  # two rounds of two steps


def test_temperatures_and_weights():
    assert len(q.TEMPS) == 8 and q.TEMPS[0] == 20 and q.TEMPS[-1] == 2
    assert all(len(w) == 8 and math.isclose(sum(w), 1, abs_tol=1e-3) for w in q.WEIGHTS.values())


@pytest.mark.parametrize("bits", [6, 7])
def test_codes_are_packed_without_gaps(bits):
    x = np.random.default_rng(0).integers(0, 2**bits, (301, 20)).astype(np.uint8)
    p = q.pack_bits(x, bits)
    assert len(p) == math.ceil(301 * 20 * bits / 8) and np.array_equal(q.unpack_bits(p, bits, x.shape), x)


def test_vqsoft_targets_come_from_the_files_alone(tmp_path):
    y = torch.softmax(_logits() / 20, 1)
    vq = q.VQSoft(y, 1000, 50, 128, steps=60)
    s, d = base.Setup(images=640, epochs=2, batch=64), str(tmp_path / "vq")
    codes = vq.codes(y[: s.rows])
    for n, x in vq.files(codes).items():
        base.write(os.path.join(d, n), x)
    lab = q.VQLabels("vqsoft100", d, s, CPU)
    p = lab.target(64, {}, 20.0)
    want = ((vq.book[torch.from_numpy(codes[64:128]).long()].reshape(64, -1) @ vq.dec) / vq.s + vq.mean).detach().clamp_min(1e-6)
    assert torch.allclose(p, want / want.sum(1, keepdim=True), atol=1e-7) and torch.allclose(p.sum(1), torch.ones(64), atol=1e-5)
    assert float(((p - y[64:128]) ** 2).sum()) < float(((y.mean(0) - y[64:128]) ** 2).sum())
    with pytest.raises(SystemExit):
        lab.target(0, {}, 14.0)


def test_training_recipe_per_arm_and_reset():
    s = base.Setup(epochs=300)
    q.Run._recipe(None, "vqsoft200")
    assert h.temperature(299) == 20 and np.array_equal(h.schedule(s, 3, 1), np.arange(234, 312))
    q.Run._recipe(None, "vqsoft100")
    assert h.temperature(299) == 20 and h.schedule is q.released_schedule
    q.Run._recipe(None, q.OURS)
    assert h.temperature(299) == 2 and h.temperature is q.released_temperature


def _top1(**change):
    v = {q.PQ: 30.0, q.OURS: 31.5, q.MSE: 30.5, q.LOW: 29.0, "vqsoft100": 28.0, "vqsoft200": 15.0}
    top = {(a, s): v[a] + 0.1 * s for a, s in PLAN}
    top.update({(k.rsplit("_s", 1)[0], int(k[-1])): x for k, x in change.items()})
    return {k: {"top1": x, "bytes": {"total": 9.66e6}} for k, x in top.items()}


PLAN = [tuple(x) for x in q.PLAN["order"]]
score = lambda d, plan=PLAN: q.score(d, q.THRESHOLDS, plan)  # noqa: E731


def test_rules():
    assert len(PLAN) == len(set(PLAN)) == 20 and score(_top1())["verdict"] == "PASS"
    for change, rule in (({f"{q.PQ}_s{s}": 30.9 for s in range(1, 6)}, "1"), ({f"vqsoft100_s{s}": 30.9 for s in (1, 2, 3)}, "2"), ({f"{q.MSE}_s{s}": 31.9 for s in (1, 2, 3)}, "3")):
        r = score(_top1(**change))
        assert r["verdict"] == "FAIL" and [k[0] for k, v in r["rules"].items() if not v] == [rule]
    noisy = score(_top1(**{f"{q.OURS}_s1": 37.0, f"{q.OURS}_s2": 29.0}))  # a large mean from one lucky seed is not enough
    assert noisy["margins"][q.PQ] > 1 and noisy["lower_bound_over_pq"] < 0 and not noisy["rules"]["1_beats_ordinary_pq"]


def test_validity_and_missing_runs():
    assert score(_top1(vqsoft200_s1=10.9))["verdict"].startswith("NOT VALID")
    assert score(_top1(**{f"{q.PQ}_s{s}": 28.0 for s in range(1, 6)}))["verdict"].startswith("NOT VALID")
    full = _top1()
    for x in PLAN:
        assert score({k: v for k, v in full.items() if k != x})["verdict"] == "NOT FINISHED"
    short = [x for x in PLAN if x not in ((q.LOW, 3), (q.MSE, 3))]
    assert score({k: v for k, v in full.items() if k in short}, short)["complete"]
    less = [x for x in short if x != (q.PQ, 5)]
    assert score({k: v for k, v in full.items() if k in less}, less)["verdict"] == "NOT FINISHED"


def test_budget():
    assert len(h.plan_for(1.65, 3.0, q.PLAN)["runs"]) == 20
    slow = h.plan_for(2.0, 3.0, q.PLAN)
    assert slow["fits"] and slow["dropped"] == q.PLAN["drop_first"] and not h.plan_for(2.2, 3.0, q.PLAN)["fits"]


def test_lock_matches_the_code():
    lock = json.load(open(q.LOCK))
    for key, path in (("code_sha256", q.__file__), ("recipe_sha256", h.__file__), ("base_sha256", base.__file__)):
        with open(path, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == lock[key]
    assert lock["thresholds"] == q.THRESHOLDS and lock["plan"] == q.PLAN and [tuple(w) for w in lock["weights"].values()] == list(q.WEIGHTS.values())
    assert base.crops_hash(base.Setup(epochs=30)) == lock["crops_sha256"] and q.order_hash(300) == lock["schedule_sha256"] == h.schedule_hash(base.Setup(epochs=30), 300, q.SEEDS)


@pytest.mark.parametrize("arm", ["vqsoft200", "vqsoft100", q.OURS])
def test_locked_mode_accepts_the_crops_of_every_arm(arm):
    """The smoke mode skips these checks. The order of vqsoft200 must not be compared with the random one."""
    run = object.__new__(q.Run)
    run.locked, run.lock, run.epochs, run.s = True, json.load(open(q.LOCK)), 300, base.Setup(epochs=300 if arm == "vqsoft200" else 30)
    try:
        run._recipe(arm)
        assert run.check_crops() == run.lock["every_crop_sha256" if arm == "vqsoft200" else "crops_sha256"]
        if arm == "vqsoft200":
            h.schedule = q.released_schedule
            with pytest.raises(SystemExit):
                run.check_crops()
    finally:
        h.temperature, h.schedule = q.released_temperature, q.released_schedule


def test_bound_uses_the_exact_quantile():
    gaps = [1.724, 1.916, 1.506, 0.436, -0.574]  # mean 1.0016, exact lower bound just below zero
    r = score(_top1(**{f"{q.PQ}_s{s}": 30.0 for s in range(1, 6)}, **{f"{q.OURS}_s{s}": 30.0 + g for s, g in zip(range(1, 6), gaps)}))
    assert -1e-4 < r["lower_bound_over_pq"] < 0 and not r["rules"]["1_beats_ordinary_pq"]
