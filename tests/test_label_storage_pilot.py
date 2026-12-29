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


@pytest.mark.parametrize("change,rule", [(dict(full_s1=31.5), "1_"), (dict(image_mean_vq_s1=26.9), "2_"), (dict(image_mean_vq_s1=27.9), "3_"),
                                         (dict(top5_renorm_T1_s1=29.5), "4_"), (dict(top5_flat_T1_s1=29.5), "5_")])
def test_each_rule_can_fail_alone(change, rule):
    assert p.score(_done(**BASE), p.THRESHOLDS)["passes"]
    r = p.score(_done(**{**BASE, **change}), p.THRESHOLDS)
    assert not r["passes"] and not next(v for k, v in r["rules"].items() if k.startswith(rule))


def test_score_waits_for_every_arm_and_for_paired_seeds():
    assert not p.score(_done(**{k: v for k, v in BASE.items() if k != "top5_flat_s1"}), p.THRESHOLDS)["complete"]
    assert not p.score(_done(**BASE, image_mean_s2=26.0), p.THRESHOLDS)["complete"]


def test_plan_depends_on_speed_only_and_early_stops():
    assert len(p.plan_for(0.25, p.DEFAULT_PLAN)["runs"]) == 12
    slow = p.plan_for(0.38, p.DEFAULT_PLAN)
    assert slow["fits"] and slow["dropped"] == p.DEFAULT_PLAN["drop_first"]
    assert not p.plan_for(0.5, p.DEFAULT_PLAN)["fits"]
    assert p.stop_reason({}, "full", 1, {}) is None and "first" in p.stop_reason({}, "image_mean", 1, {})
    assert "rule 1" in p.stop_reason(_done(full_s1=30.0), "image_mean", 1, {})
    assert "no room" in p.stop_reason(_done(full_s1=34.0, image_mean_s1=33.5), "image_mean_vq", 1, {})
    assert p.stop_reason(_done(full_s1=34.0, image_mean_s1=26.0), "image_mean_vq", 1, {}) is None


def test_lock_matches_the_code_and_the_crops():
    import hashlib
    import json

    lock = json.load(open(p.LOCK))
    with open(p.__file__, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == lock["code_sha256"]
    assert p.crops_hash(p.Setup()) == lock["crops_sha256"]
    assert lock["thresholds"] == p.THRESHOLDS and lock["plan"] == p.DEFAULT_PLAN
