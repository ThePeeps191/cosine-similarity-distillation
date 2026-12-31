import hashlib
import json
import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import scripts.run_lpqld_head_to_head as h
from scripts import run_label_storage_pilot as base

SMALL = base.Setup(images=640, epochs=2, batch=64)
CPU = torch.device("cpu")


def released_loss(out, value, index, temp, student):
    """The MR branch of train() in train_FKD_LPQLD.py at commit 107c7a5, written out."""
    soft = F.softmax(value / temp, dim=1)
    full = torch.zeros(value.size(0), 1000).scatter_(1, index, soft)
    return torch.nn.KLDivLoss(reduction="batchmean")(F.log_softmax(out / student, dim=1), full), full


def _lpqld(tmp_path, k, s=SMALL):
    g = torch.Generator().manual_seed(k)
    v, i = (6 * torch.randn(s.rows, 1000, generator=g)).half().float().topk(k, 1)
    d = str(tmp_path / f"top{k}")
    base.write(os.path.join(d, "index.u8"), h.pack10(i.numpy()))
    base.write(os.path.join(d, "value.f16"), v.half().numpy())
    return h.Labels(f"lpqld_top{k}", d, s, CPU), v, i


@pytest.mark.parametrize("k,size", [(10, 33), (50, 163)])
def test_topk_labels_match_the_released_code(tmp_path, k, size):
    lab, v, i = _lpqld(tmp_path, k)
    d = str(tmp_path / f"top{k}")
    assert sum(os.path.getsize(os.path.join(d, n)) for n in os.listdir(d)) == size * SMALL.rows
    assert torch.equal(lab.index, i)
    out = torch.randn(64, 1000, generator=torch.Generator().manual_seed(1))
    q = lab.target(128, {}, 14.0)
    loss, full = released_loss(out, v[128:192], i[128:192], 14.0, 0.37)
    assert torch.equal(q, full) and ((q > 0).sum(1) == k).all()
    assert math.isclose(float(F.kl_div(torch.log_softmax(out / 0.37, 1), q, reduction="batchmean")), float(loss), rel_tol=1e-6)


def test_calibration_matches_the_released_grid_search(tmp_path):
    lab, v, i = _lpqld(tmp_path, 10)
    out = 0.2 * torch.randn(64, 1000, generator=torch.Generator().manual_seed(2))
    out.scatter_add_(1, i[:64], 0.1 * v[:64])
    losses = [float(released_loss(out, v[:64], i[:64], 20.0, t)[0]) for t in np.linspace(0.01, 1, 100)]
    tau = h.calibrate(out, lab.target(0, {}, 20.0))
    assert tau == np.linspace(0.01, 1, 100)[int(np.argmin(losses))] and 0.01 < tau < 1.0


def test_temperature_follows_the_released_schedule():
    released = [max(20.0 * 0.7 ** (e // 30), 2) for e in range(1, 301)]
    assert [h.temperature(e) for e in range(300)] == released
    assert released[28] == 20 and released[29] == 14 and released[-1] == 2


def test_batches_are_drawn_without_replacement_and_differ_by_seed():
    s = base.Setup(epochs=30)
    use = np.zeros(2340, dtype=int)
    for e in range(300):
        k = h.schedule(s, e, 1)
        assert len(np.unique(k)) == 78 and k.min() >= 0 and k.max() < 2340
        use[k] += 1
    assert use.sum() == 23400 and 2.5 < use.std() < 3.5  # binomial: 2.95
    assert not np.array_equal(h.schedule(s, 0, 1), h.schedule(s, 0, 2)) and not np.array_equal(h.schedule(s, 0, 1), h.schedule(s, 1, 1))


def test_ten_bit_packing_survives():
    i = np.random.default_rng(0).integers(0, 1000, (300, 50))
    assert h.pack10(i).shape == (300, 63) and np.array_equal(h.unpack10(h.pack10(i), 50), i)


def test_groups_use_every_direction_once_and_balance():
    lam = 1.0 / np.arange(1, 1001) ** 1.3
    g = h.groups(lam, 28)
    assert sorted(k for x in g for k in x) == list(range(224)) and {len(x) for x in g} == {8}
    p = [np.log(lam[x]).sum() for x in g]
    first = [np.log(lam[8 * a : 8 * a + 8]).sum() for a in range(28)]
    assert np.std(p) < np.std(first) / 5


def test_dense_targets_are_rebuilt_from_the_files(tmp_path):
    s, rng = SMALL, np.random.default_rng(0)
    d = str(tmp_path / "ours")
    f = {"rows.i8": rng.integers(-127, 128, (1000, 1000)).astype(np.int8), "scale.f32": np.full((1000, 1), 0.05, np.float32), "basis.i8": rng.integers(-127, 128, (224, 1000)).astype(np.int8),
         "basis_scale.f32": np.full((224, 1), 1e-3, np.float32), "words.f16": rng.normal(size=(28, 256, 8)).astype(np.float16), "codes.u8": rng.integers(0, 256, (s.rows, 28)).astype(np.uint8)}
    for n, x in f.items():
        base.write(os.path.join(d, n), x)
    lab, b, row = h.Labels("class_pq28", d, s, CPU), base.batch_of(base.crops(s, 1), s, 3, CPU), 13 * 64
    z = lab.logits(row, b)
    for r in (0, 63):
        i, j = int(b["image"][r]) // 10, int(b["image"][b["partner"][r]]) // 10
        want = b["share"] * 0.05 * f["rows.i8"][i].astype(float) + (1 - b["share"]) * 0.05 * f["rows.i8"][j].astype(float)
        for m in range(28):
            want = want + 1e-3 * f["words.f16"][m, f["codes.u8"][row + r, m]].astype(float) @ f["basis.i8"][8 * m : 8 * m + 8].astype(float)
        assert np.abs(z[r].numpy() - want).max() < 2e-3


def test_code_is_better_with_more_bytes():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(4000, 1000, generator=g) * (1 / torch.arange(1, 1001) ** 0.8) @ torch.linalg.qr(torch.randn(1000, 1000, generator=g))[0]
    err = []
    for m in (4, 16):
        basis, scale, words, codes = h.fit_code(r, m, torch.Generator().manual_seed(0))
        back = torch.from_numpy(words).float()[torch.arange(m), torch.from_numpy(codes).long()].reshape(len(r), -1) @ (torch.from_numpy(basis).float() * torch.from_numpy(scale))
        err.append(float(((r - back) ** 2).sum() / (r**2).sum()))
    assert err[1] < err[0] < 0.7


FULL = {f"{a}_s{s}": v for a, v in dict(full=34.0, class_pq28=30.0, class_pq64=32.0, plain_pq31=28.0, class_mean=22.0, lpqld_top10=21.0, lpqld_top50=29.0).items() for s in (1, 2)}
PLAN = [tuple(x) for x in h.PLAN["order"]]


def _done(top1, size=None):
    size = {"class_pq28": 9.73e6, "plain_pq31": 9.66e6, "lpqld_top10": 9.88e6, **(size or {})}
    return {(k[:-3], int(k[-1])): {"top1": v, "bytes": {"total": size.get(k[:-3], 5e7)}} for k, v in top1.items()}


def _score(size=None, **change):
    return h.score(_done({**FULL, **change}, size), h.THRESHOLDS, PLAN)


def test_each_rule_fails_alone():
    assert _score()["verdict"] == "PASS"
    for change, rule in ((dict(lpqld_top10_s2=33.1), "1"), (dict(lpqld_top50_s2=31.1), "2"), (dict(plain_pq31_s1=30.1), "3")):
        r = _score(**change)
        assert r["verdict"] == "FAIL" and [k[0] for k, v in r["rules"].items() if not v] == [rule]
    assert _score(size={"class_pq28": 9.89e6})["rules"]["4_no_more_bytes_than_lpqld_top10"] is False
    assert _score(size={"class_pq28": 9.89e6})["verdict"] == "FAIL"


def test_a_weak_rival_or_setting_is_not_a_pass():
    for a, v in (("full", 29.6), ("lpqld_top10", 16.9), ("lpqld_top50", 24.2)):
        assert _score(**{a + "_s1": v, a + "_s2": v})["verdict"].startswith("NOT VALID")
        assert h.stop_reason(_done({"full_s1": 34.0, a + "_s1": v}), "class_pq28", 1, h.THRESHOLDS) is None
        assert h.stop_reason(_done({"full_s1": 34.0, a + "_s1": v - 1}), "class_pq28", 1, h.THRESHOLDS)
    assert _score(full_s1=29.6, full_s2=29.9)["verdict"] == "PASS" and _score(full_s1=29.8, full_s2=29.0)["verdict"].startswith("NOT VALID")
    assert "first" in h.stop_reason({}, "class_pq28", 1, h.THRESHOLDS) and h.stop_reason({}, "full", 1, h.THRESHOLDS) is None


def test_no_verdict_without_every_planned_run():
    for name in FULL:
        assert h.score(_done({k: v for k, v in FULL.items() if k != name}), h.THRESHOLDS, PLAN)["verdict"] == "NOT FINISHED"
    with pytest.raises(SystemExit):
        h.score(_done(FULL), h.THRESHOLDS, PLAN[:-1])
    short = {k: v for k, v in FULL.items() if k != "full_s2"}  # also if a plan leaves it out
    assert h.score(_done(short), h.THRESHOLDS, [x for x in PLAN if x != ("full", 2)])["verdict"] == "NOT FINISHED"


def test_plan_keeps_both_seeds_of_the_arms_in_the_rules():
    assert len(h.plan_for(1.7, 2.0, h.PLAN)["runs"]) == 14
    slow = h.plan_for(4.1, 2.0, h.PLAN)
    assert slow["fits"] and len(slow["runs"]) == 10 and all([a, s] in slow["runs"] for a in h.BOTH for s in (1, 2))
    assert not h.plan_for(4.3, 2.0, h.PLAN)["fits"]


def test_price_follows_the_gpu():
    p = h.PLAN["units_per_hour"]
    assert h.price_of("NVIDIA L4", p) == 2.73 and h.price_of("NVIDIA A100-SXM4-80GB", p) == 9.59
    with pytest.raises(SystemExit):
        h.price_of("NVIDIA L40S", p)


def test_lock_matches_the_code():
    lock = json.load(open(h.LOCK))
    for key, path in (("code_sha256", h.__file__), ("base_sha256", base.__file__)):
        with open(path, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == lock[key]
    s = base.Setup(epochs=30)
    assert base.crops_hash(s) == lock["crops_sha256"] and h.schedule_hash(s, 300) == lock["schedule_sha256"]
    assert lock["thresholds"] == h.THRESHOLDS and lock["plan"] == h.PLAN
