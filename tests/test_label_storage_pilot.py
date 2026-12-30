import os

import numpy as np
import pytest
import torch

import scripts.run_label_storage_pilot as p

SMALL = p.Setup(images=640, epochs=2, batch=64)


def test_locked_crops_are_rebuilt_from_the_seed_alone():
    assert p.crops_hash(SMALL) == "c2b67a386ba915dfd5b5ed8d2eeb0c2bb94243180fac6af97ec09c5172ba94a5"
    a, b, other = p.crops(SMALL, 1), p.crops(SMALL, 1), p.crops(p.Setup(images=640, epochs=2, batch=64, crop_seed=7), 1)
    assert all(np.array_equal(a[k], b[k]) for k in a) and not np.array_equal(a["box"], other["box"])
    assert not np.array_equal(a["image"], p.crops(SMALL, 0)["image"])


def test_crops_are_valid_and_follow_the_published_augmentation():
    s = p.Setup()
    c = p.crops(s, 5)
    top, left, h, w = c["box"].T
    assert len(np.unique(c["image"])) == s.steps * s.batch == 9984
    assert (top >= 0).all() and (left >= 0).all() and (top + h <= 224).all() and (left + w <= 224).all()
    area = h * w / 224**2
    assert 0.07 < area.min() and 0.45 < area.mean() < 0.56 and 0.70 < (w / h).min() and (w / h).max() < 1.4
    assert abs(c["flip"].mean() - 0.5) < 0.03
    assert all(np.array_equal(np.sort(x), np.arange(s.batch)) for x in c["partner"])
    t, d, l, r = c["cutmix"].T
    assert (d >= t).all() and (r >= l).all() and d.max() <= 224


def test_renderer_matches_pil():
    from PIL import Image

    rng = np.random.RandomState(0)
    im = np.asarray(Image.fromarray(rng.randint(0, 255, (14, 14, 3), dtype=np.uint8)).resize((224, 224), Image.BICUBIC))
    x, box = torch.from_numpy(im.transpose(2, 0, 1).copy())[None], (31, 50, 90, 120)
    ref = np.asarray(Image.fromarray(im).crop((50, 31, 170, 121)).resize((224, 224), Image.BILINEAR)).astype(np.float32)
    out = p.resized_crop(x, torch.tensor([box]), torch.tensor([False]))[0].permute(1, 2, 0).numpy() * 255
    assert np.abs(out - ref).max() < 1.5
    flipped = p.resized_crop(x, torch.tensor([box]), torch.tensor([True]))[0].permute(1, 2, 0).numpy() * 255
    assert np.abs(flipped[:, ::-1] - out).max() < 0.02


def test_top5_takes_17_bytes_and_survives_packing():
    g = torch.Generator().manual_seed(0)
    v, i = torch.softmax(torch.randn(500, 1000, generator=g) / 2, 1).topk(5, 1)
    packed, prob = p.pack_top5(i.numpy(), v.numpy())
    assert packed.shape[1] * packed.itemsize + prob.shape[1] * prob.itemsize == 17
    assert torch.equal(p.unpack_top5(torch.from_numpy(packed)), i)


def test_no_stored_probability_is_zero():
    z = torch.zeros(4, 1000)
    z[:, 0], z[:, 1:5] = 40.0, torch.tensor([20.0, 15.0, 10.0, 5.0])
    v, i = torch.softmax(z, 1).topk(5, 1)
    assert (v.numpy().astype(np.float16) == 0).any()  # what version 2 stored
    prob = p.pack_top5(i.numpy(), v.numpy())[1]
    assert prob.dtype == np.float16 and (prob > 0).all() and np.abs(prob - v.numpy())[:, 1:].max() <= 2.0**-24


def test_gate_treats_infinite_error_as_outside():
    want = {"a": [0.3, 0.6], "b": [1.0, 2.0]}
    assert p.outside({"a": 0.4, "b": 1.5, "c": None}, want) == {}
    assert p.outside({"a": None, "b": 2.5}, want) == {"a": None, "b": 2.5}


def test_bytes_are_the_real_file_sizes(tmp_path):
    d = str(tmp_path / "arm")
    p.write(os.path.join(d, "codes.u32"), np.zeros(SMALL.rows, dtype=np.uint32))
    p.write(os.path.join(d, "crops.json"), np.zeros(55, dtype=np.uint8))
    b = p.bytes_of(d, SMALL)
    assert b["labels"] == 4 * SMALL.rows and b["total"] == 4 * SMALL.rows + 55
    assert b["total"] < b["total_with_compact_crop_records"] < b["total_with_published_crop_format"]


def _done(**top1):
    size = {"full": 6e9, "image_mean_vq": 25e6, "image_mean": 10e6}
    out = {}
    for name, v in top1.items():
        arm, seed = name.rsplit("_s", 1)
        out[arm, int(seed)] = {"top1": v, "bytes": {"total": size.get(arm, 51e6)}}
    return out


BASE = dict(full_s1=34.0, image_mean_s1=26.0, image_mean_vq_s1=30.0, top5_renorm_s1=12.0, top5_renorm_T1_s1=15.0, top5_flat_s1=8.0, top5_flat_T1_s1=20.0)


FULL = {**BASE, "class_mean_s1": 22.0, "class_mean_vq_s1": 28.0, "image_mean_s2": 26.0, "image_mean_vq_s2": 30.0, "full_s2": 34.0}
PLAN = [tuple(x) for x in p.DEFAULT_PLAN["order"]]


def _score(**change):
    return p.score(_done(**{**FULL, **change}), p.THRESHOLDS, PLAN)


@pytest.mark.parametrize("change,rule", [(dict(full_s1=31.5, full_s2=31.5), "1"), (dict(image_mean_vq_s2=23.9), "2"), (dict(image_mean_vq_s2=25.9), "3"),
                                         (dict(top5_renorm_T1_s1=29.5), "4"), (dict(top5_flat_T1_s1=29.5), "5")])
def test_each_rule_fails_alone(change, rule):
    assert _score()["verdict"] == "PASS"
    r = _score(**change)
    assert r["verdict"] == "FAIL"
    failed = {k[0] for k, v in r["rules"].items() if not v}
    assert rule in failed and failed <= {"2", "3"} if rule in "23" else failed == {rule}


def test_no_pass_without_every_planned_run():
    for name in FULL:
        r = p.score(_done(**{k: v for k, v in FULL.items() if k != name}), p.THRESHOLDS, PLAN)
        assert not r["complete"] and r["verdict"] == "NOT FINISHED"
    with pytest.raises(SystemExit):
        p.score(_done(**FULL, class_mean_s2=1.0), p.THRESHOLDS, PLAN)


def test_a_rival_far_below_its_published_accuracy_is_not_a_pass():
    assert _score(top5_renorm_s1=7.0, top5_renorm_T1_s1=9.0)["verdict"].startswith("NOT VALID")
    assert _score(top5_renorm_s1=7.0, top5_renorm_T1_s1=9.6)["verdict"] == "PASS"


def test_early_stops_count_as_failures():
    r = p.score(_done(full_s1=30.0), p.THRESHOLDS, PLAN)
    assert r["verdict"].startswith("FAIL, stopped early") and "rule 1" in r["verdict"]
    assert "no room" in p.score(_done(full_s1=34.0, image_mean_s1=33.5), p.THRESHOLDS, PLAN)["verdict"]
    assert "first" in p.stop_reason({}, "image_mean", 1, {}) and p.stop_reason({}, "full", 1, {}) is None


def test_exact_thresholds_survive_floating_point():
    assert p.stop_reason(_done(full_s1=32.004, image_mean_s1=31.004), "image_mean_vq", 1, {}) is None
    assert p.stop_reason(_done(full_s1=32.004, image_mean_s1=31.006), "image_mean_vq", 1, {})
    assert _score(top5_renorm_s1=28.998 + 0.002)["rules"]["4_beats_renormalized_top5"]


def test_plan_depends_on_time_only():
    assert len(p.plan_for(0.25, 0.4, p.DEFAULT_PLAN, 4.0)["runs"]) == 12
    slow = p.plan_for(0.38, 0.4, p.DEFAULT_PLAN, 4.0)
    assert slow["fits"] and slow["dropped"] == p.DEFAULT_PLAN["drop_first"]
    assert not p.plan_for(0.5, 0.4, p.DEFAULT_PLAN, 4.0)["fits"] and not p.plan_for(0.38, 0.6, p.DEFAULT_PLAN, 4.0)["fits"]
    measured_l4 = p.plan_for(33.5 / 60, 0.49, p.DEFAULT_PLAN, 9.0)
    assert measured_l4["fits"] and len(measured_l4["runs"]) == 12 and measured_l4["max_hours"] == 9.0


def test_time_limit_follows_the_gpu():
    assert p.limit_for("NVIDIA A100-SXM4-40GB", p.DEFAULT_PLAN) == 5.0 and p.limit_for("NVIDIA L4", p.DEFAULT_PLAN) == 9.0
    for other in ("Tesla T4", "NVIDIA L40S", "NVIDIA H100 80GB HBM3"):
        with pytest.raises(SystemExit):
            p.limit_for(other, p.DEFAULT_PLAN)


def test_saved_json_is_strict(tmp_path):
    with pytest.raises(ValueError):
        p.save_json(str(tmp_path / "x.json"), {"kl": float("inf")})


def test_lock_matches_the_code_and_the_crops():
    import hashlib
    import json

    lock = json.load(open(p.LOCK))
    with open(p.__file__, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == lock["code_sha256"]
    assert p.crops_hash(p.Setup()) == lock["crops_sha256"]
    assert lock["thresholds"] == p.THRESHOLDS and lock["plan"] == p.DEFAULT_PLAN
