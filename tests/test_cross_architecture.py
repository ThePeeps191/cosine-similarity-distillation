import argparse
import hashlib
import json
import math
import os

import numpy as np
import pytest
import torch
import torchvision

import scripts.run_cross_architecture as x
from scripts import run_label_storage_pilot as base
from scripts import run_lpqld_head_to_head as h
from scripts import run_schedule_code as q

CPU = torch.device("cpu")
TINY = base.Setup(images=640, epochs=2, batch=64)


def _resnet18():
    """Random weights, with batch norm statistics that are not trivial."""
    torch.manual_seed(0)
    m = torchvision.models.resnet18()
    for b in m.modules():
        if isinstance(b, torch.nn.BatchNorm2d):
            b.running_mean.normal_(0, 0.3)
            b.running_var.uniform_(0.5, 2)
            b.weight.data.uniform_(0.5, 1.5)
            b.bias.data.normal_(0, 0.2)
    return m.eval()


@torch.no_grad()
def test_int8_teacher_equals_the_original_up_to_rounding():
    m, v = _resnet18(), torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    f = x.teacher_files(m)
    z, z8 = m(v), x.teacher_from(f, CPU)(v)
    assert float((z - z8).norm() / (z - z.mean(1, keepdim=True)).norm()) < 0.05
    coarse = x.teacher_from(x.teacher_files(m, 4), CPU)(v)
    assert float((z - coarse).norm()) > 3 * float((z - z8).norm())
    size = {n: a.nbytes for n, a in f.items()}
    assert size["weights.i8"] == sum(p.numel() for p in m.parameters() if p.ndim > 1) and size["scales.f32"] == size["biases.f32"] == 4 * 5800
    assert not any(isinstance(b, torch.nn.BatchNorm2d) for b in x.teacher_from(f, CPU).modules())


@torch.no_grad()
def test_every_weight_is_within_half_a_step():
    m = _resnet18()
    f, a, c = x.teacher_files(m), 0, 0
    for parent, name, bn in x.layers(m):
        w = getattr(parent, name).weight
        if bn is not None:
            w = w * (bn.weight / (bn.running_var + bn.eps).sqrt()).reshape(-1, 1, 1, 1)
        scale = torch.from_numpy(f["scales.f32"][c : c + len(w)])
        back = torch.from_numpy(f["weights.i8"][a : a + w.numel()]).float().reshape(len(w), -1) * scale[:, None]
        assert bool(((back - w.flatten(1)).abs() <= 0.501 * scale[:, None]).all())
        a, c = a + w.numel(), c + len(w)


def _labels(folder, arm, s):
    g = np.random.default_rng(0)
    index = np.stack([g.permutation(1000)[:10] for _ in range(s.rows)])
    base.write(os.path.join(folder, "index.u8"), h.pack10(index))
    base.write(os.path.join(folder, "value.f16"), np.sort(g.normal(8, 3, (s.rows, 10)))[:, ::-1].astype(np.float16))


def test_stored_batches_follow_the_locked_recipe(tmp_path):
    _labels(str(tmp_path), x.TOP10, TINY)
    src, lab = x.Stored(x.TOP10, str(tmp_path), TINY, CPU), h.Labels(x.TOP10, str(tmp_path), TINY, CPU)
    assert src.top_k and np.array_equal(src.batches(1, 2), h.schedule(TINY, 1, 2))
    k = 13  # epoch 1, step 3
    b, want = src.batch(k), base.batch_of(base.crops(TINY, 1), TINY, 3, CPU)
    assert all(torch.equal(b[n], want[n]) for n in ("image", "box", "flip", "partner")) and b["cutmix"] == want["cutmix"]
    assert torch.equal(src.target(k, b, None, 5.0), lab.target(k * 64, want, 5.0))


def test_teacher_record_covers_every_epoch(tmp_path):
    run = _run(tmp_path, "w", x)
    run.epochs = 300
    run.write_teacher(_resnet18())
    assert json.load(open(os.path.join(run.arm_dir(x.LIVE), "crops.json")))["epochs"] == 300 and run.s.epochs == 2
    assert base.bytes_of(run.arm_dir(x.LIVE), run.every_crop())["labels"] == 11678912 + 2 * 23200


def test_live_teacher_sees_the_rendered_batch_and_new_crops(tmp_path):
    m = _resnet18()
    for n, a in x.teacher_files(m).items():
        base.write(str(tmp_path / n), a)
    s = base.Setup(images=640, epochs=4, batch=64)
    src = x.Live(str(tmp_path), s, CPU)
    assert [int(k) for e in range(4) for k in src.batches(e, 1)] == list(range(40))  # every batch once, in order
    assert np.array_equal(src.batch(0)["image"], base.crops(TINY, 0)["image"][:64]) and not torch.equal(src.batch(0)["image"], src.batch(30)["image"])
    v = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(src.target(0, {}, v, 4.0), torch.softmax(src.teacher(v) / 4, 1))


def _run(tmp_path, name, script, **a):
    args = argparse.Namespace(**{"smoke": True, "work": str(tmp_path / name), "local": str(tmp_path / "local"), "teacher": None, "stop_after": None, "arm": x.TOP10, "seed": 1, "model": "resnet18", **a})
    run = script.Run(args)
    run.s, run.epochs, run.device = base.Setup(images=64, epochs=2, batch=16), 2, CPU  # bit for bit only holds on a CPU
    return run


@pytest.mark.parametrize("stop", [None, 1])
def test_resnet18_training_is_that_of_the_earlier_test(tmp_path, stop, monkeypatch):
    """Same weights after training, bit for bit, also after a restart. So the earlier ResNet-18 students can be compared."""
    monkeypatch.setattr(base, "SIDE", 32)
    s, final = base.Setup(images=64, epochs=2, batch=16), {}
    os.makedirs(tmp_path / "local")
    base.write(str(tmp_path / "local" / "images.u8"), np.random.default_rng(0).integers(0, 255, (64, 3, 32, 32)).astype(np.uint8))
    for name, script in (("old", h), ("new", x)):
        run = _run(tmp_path, name, script)
        _labels(run.arm_dir(x.TOP10), x.TOP10, s)
        base.write(os.path.join(run.arm_dir(x.TOP10), "crops.json"), np.zeros(1, dtype=np.uint8))
        sha = base.file_hash(run.arm_dir(x.TOP10))
        base.save_json(os.path.join(run.work, "tables.json"), {"arms": {x.TOP10: {"sha256": sha, "bytes": base.bytes_of(run.arm_dir(x.TOP10), s)}}})
        base.save_json(os.path.join(run.work, "plan.json"), {"fits": True})
        run.accuracy = lambda m, n=name: final.setdefault(n, [p.detach().clone() for p in m.state_dict().values()]) and 1.0
        if name == "new" and stop:
            run.a.stop_after = stop
            run.train()
            run.a.stop_after = None
        run.train()
    assert len(final["old"]) == len(final["new"]) and all(torch.equal(a, b) for a, b in zip(final["old"], final["new"]))


def test_dropout_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "SIDE", 32)
    final = {}
    os.makedirs(tmp_path / "local")
    base.write(str(tmp_path / "local" / "images.u8"), np.random.default_rng(0).integers(0, 255, (64, 3, 32, 32)).astype(np.uint8))
    for name, stop in (("one", None), ("two", 1)):
        run = _run(tmp_path, name, x, model="mobilenet_v2")
        _labels(run.arm_dir(x.TOP10), x.TOP10, run.s)
        base.write(os.path.join(run.arm_dir(x.TOP10), "crops.json"), np.zeros(1, dtype=np.uint8))
        base.save_json(os.path.join(run.work, "tables.json"), {"arms": {x.TOP10: {"sha256": base.file_hash(run.arm_dir(x.TOP10)), "bytes": {"total": 0}}}})
        base.save_json(os.path.join(run.work, "plan.json"), {"fits": True})
        run.accuracy = lambda m, n=name: final.setdefault(n, [p.detach().clone() for p in m.state_dict().values()]) and 1.0
        if stop:
            run.a.stop_after = stop
            run.train()
            run.a.stop_after = None
            torch.manual_seed(999)
        run.train()
    assert all(torch.equal(a, b) for a, b in zip(final["one"], final["two"]))


# ---- rules
PLAN = [tuple(v) for v in x.PLAN["order"]]
SPEED = [{"seconds_per_epoch": {m: {x.PQ: {"median": 10.0}, x.LIVE: {"median": 12.0}} for m in x.MODELS}}]
BEFORE = {x.PQ: {1: 30.0, 2: 30.0, 3: 30.0}, x.LOW: {1: 30.8, 2: 30.8, 3: 30.8}, x.TOP10: {1: 20.0, 2: 20.0}, x.TOP50: {1: 27.0, 2: 27.0}}


def _done(**change):
    v = {x.PQ: 30.0, x.LOW: 30.8, x.TOP10: 20.0, x.TOP50: 27.0, x.LIVE: 35.0}
    top = {k: v[k[1]] + 0.1 * k[2] for k in PLAN}
    top.update({tuple([*n.split("__")[:1], *n.split("__")[1].rsplit("_s", 1)]): w for n, w in change.items()})
    return {(m, a, int(s)): {"top1": w} for (m, a, s), w in top.items()}


score = lambda d, plan=PLAN, speed=SPEED: x.score(d, x.THRESHOLDS, plan, BEFORE, speed)  # noqa: E731


def test_verdicts():
    r = score(_done())
    assert (r["A_codes_beat_lpqld_on_new_networks"]["verdict"], r["B_low_temperature_code_beats_pq"]["verdict"], r["C_live_int8_teacher"]["verdict"]) == ("PASS", "PASS", "TEACHER WINS")
    assert r["B_low_temperature_code_beats_pq"]["pairs"] == 6
    one = score(_done(**{f"resnet50__{x.TOP10}_s2": 30.3}))["A_codes_beat_lpqld_on_new_networks"]  # one seed the other way is enough to fail
    assert one["verdict"] == "FAIL" and one["rules"]["mobilenet_v2: over LPQLD top-10"]
    assert score(_done(**{f"mobilenet_v2__{x.TOP50}_s1": 34.0}))["A_codes_beat_lpqld_on_new_networks"]["verdict"] == "FAIL"
    assert score(_done(**{f"resnet50__{x.LOW}_s1": 24.0}))["B_low_temperature_code_beats_pq"]["verdict"] == "FAIL"


def test_live_teacher_verdicts():
    live = lambda v: {f"{m}__{x.LIVE}_s{s}": v for m, a, s in PLAN if a == x.LIVE}  # noqa: E731
    c = lambda d, sp=SPEED: score(d, speed=sp)["C_live_int8_teacher"]["verdict"]  # noqa: E731
    slow = [{"seconds_per_epoch": {m: {x.PQ: {"median": 10.0}, x.LIVE: {"median": 16.0}} for m in x.MODELS}}]
    assert c(_done(), slow) == "TRADE-OFF" and c(_done(**live(31.7))) == "TRADE-OFF"
    assert c(_done(**live(20.0))) == "CODES WIN"
    r = score(_done(**{f"mobilenet_v2__{x.PQ}_s2": 34.0, f"mobilenet_v2__{x.PQ}_s1": 30.0, f"mobilenet_v2__{x.LOW}_s1": 31.2, f"mobilenet_v2__{x.LIVE}_s1": 31.4, f"mobilenet_v2__{x.LIVE}_s2": 31.4}))
    assert math.isclose(r["C_live_int8_teacher"]["lead_over_best_code"]["mobilenet_v2"], min(((31.4 - 30) + (31.4 - 34)) / 2, ((31.4 - 31.2) + (31.4 - 31.0)) / 2))
    assert c(_done(**{n: 29.0 for n in live(0) if not n.startswith("resnet18")}, **{n: 31.6 for n in live(0) if n.startswith("resnet18")})) == "TRADE-OFF"


def test_missing_runs_and_plan():
    full = _done()
    for k in PLAN:
        assert score({a: b for a, b in full.items() if a != k})["verdict"] == "NOT FINISHED"
    with pytest.raises(SystemExit):
        score({**full, ("resnet50", x.PQ, 9): {"top1": 1.0}})
    assert len(set(PLAN)) == len(PLAN) and all(d in x.PLAN["order"] for d in x.PLAN["drop_first"])
    for n in range(x.OPTIONAL + 1):  # whatever the budget drops, the rules still work
        short = [k for k in PLAN if list(k) not in x.PLAN["drop_first"][:n]]
        assert score({k: v for k, v in full.items() if k in short}, short)["complete"]
    assert len(x.MUST) == 17 and PLAN[:17] == x.MUST


def test_budget():
    hours = {m: {"stored": 1.0, "live": 1.0} for m in x.MODELS}
    n = len(PLAN)
    fit = x.plan_for(hours, 76.0 / n, 0.4, x.PLAN)
    assert fit["fits"] and not fit["dropped"]
    tight = x.plan_for(hours, 76.0 / (n - 1), 0.4, x.PLAN)
    assert tight["fits"] and tight["dropped"] == x.PLAN["drop_first"][:1]
    assert not x.plan_for(hours, 90.0 / (n - len(x.PLAN["drop_first"])), 0.4, x.PLAN)["fits"]


def test_t_quantiles():
    """Exact values have a cumulative probability of 0.95."""
    for df, t in x.T95.items():
        u = np.linspace(-400000 if df == 1 else -2000, t, 20_000_001 if df == 1 else 4_000_001)
        pdf = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2)) * (1 + u**2 / df) ** (-(df + 1) / 2)
        assert abs(np.trapezoid(pdf, u) - 0.95) < 1e-4
    assert math.isclose(x.T95[4], q.THRESHOLDS["t95_4"], rel_tol=1e-9)


def test_lock_matches_the_code():
    lock = json.load(open(x.LOCK))
    for key, path in (("code_sha256", x.__file__), ("schedule_code_sha256", q.__file__), ("recipe_sha256", h.__file__), ("base_sha256", base.__file__)):
        with open(path, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == lock[key]
    assert lock["thresholds"] == x.THRESHOLDS and lock["plan"] == x.PLAN
    for name, arms in x.EARLIER.items():
        tables = json.load(open(os.path.join(os.path.dirname(x.LOCK), name)))["tables"]
        for a in arms:
            assert lock["files"][a] == {"sha256": tables["arms"][a]["sha256"], "bytes": tables["arms"][a]["bytes"]["total"]} and lock["crops_sha256"] == tables["crops_sha256"]
    run = object.__new__(x.Run)
    run.locked, run.lock, run.epochs, run.s = True, lock, 300, base.Setup(epochs=30)
    assert run.check_crops()["every_crop_sha256"] == json.load(open(q.LOCK))["every_crop_sha256"]
    assert lock["resnet18_before"] == {a: {str(s): v for s, v in d.items()} for a, d in x.earlier_resnet18().items()}
