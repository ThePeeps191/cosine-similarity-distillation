from scripts.score_locked_runs import NEEDS, A, B, score


def _acc(values, seeds_missing=()):
    acc = {}
    for needs in NEEDS.values():
        for p, a, seeds in needs:
            for s in seeds:
                if (p, a, s) not in seeds_missing:
                    acc.setdefault((p, a), {})[s] = values.get((p, a), values.get(a, 70.0)) + 0.01 * (s % 7)
    return acc


GOOD = {"ce": 70.0, "err_same": 70.1, "err_flip": 73.0, "fp16_logits": 74.0, "alloc32_global": 70.2, "alloc32_repaired": 72.5, "class_mean": 72.0,
        "pre_pca_r16_ro": 73.0, "rvq1_global": 72.6, "top3": 70.3, "top3_repaired": 72.4, "alloc64_global": 71.0}


def test_all_predictions_hold_on_a_favourable_case():
    r = score(_acc(GOOD))
    assert all(all(b["verdicts"].values()) for b in r.values())


def test_each_failure_is_detected():
    v = lambda **kw: {k: ok for b in score(_acc({**GOOD, **{(kk[0] if isinstance(kk, tuple) else kk): x for kk, x in kw.items()}})).values() for k, ok in b["verdicts"].items()}
    assert not v(err_flip=70.5)["SE1"] and not v(err_same=71.0)["SE2"] and not v(alloc32_repaired=71.0)["SE4"] and not v(alloc32_repaired=71.9)["SE4b"]
    assert not v(top3=71.5)["TK1"] and not v(top3=70.6)["TK3"] and not v(top3_repaired=71.4)["TK2"]
    assert not v(rvq1_global=71.5)["OB1"] and not v(alloc32_global_w3=70.8)["LW1"] and not v(alloc32_global_w3=73.5)["LW2"]
    one = score(_acc({**GOOD, (B, "err_flip"): 70.2}))["shared_error"]
    assert one["SE1_by_pair"] == {A: True, B: False} and not one["verdicts"]["SE1"]


def test_nothing_is_scored_while_a_run_is_missing():
    r = score(_acc(GOOD, seeds_missing={(A, "err_flip", 1000)}))
    assert r["shared_error"] == {"complete": False, "missing_runs": 1} and r["loss_weight"]["complete"]


def test_primary_block_agrees_with_the_full_block():
    for change in ({}, {(B, "err_flip"): 70.2}, {"err_same": 71.0}):
        r = score(_acc({**GOOD, **change}))
        assert r["shared_error_primary"]["SE1_by_pair"] == r["shared_error"]["SE1_by_pair"]
        assert all(r["shared_error"]["verdicts"][k] == v for k, v in r["shared_error_primary"]["verdicts"].items())
    r = score(_acc(GOOD, seeds_missing={(A, "fp16_logits", 1000)}))
    assert r["shared_error_primary"]["complete"] and not r["shared_error"]["complete"]


def test_repair_block_agrees_with_the_full_block():
    for change in ({}, {"alloc32_repaired": 71.0}, {"alloc32_repaired": 71.9}):
        r = score(_acc({**GOOD, **change}))
        assert all(r["shared_error"]["verdicts"][k] == v for k, v in r["repair"]["verdicts"].items()) and set(r["repair"]["verdicts"]) == {"SE4", "SE4b"}
