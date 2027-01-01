"""Exploratory, written after twelve of the fourteen accuracies of the LPQLD test were known. No training.

How much of each arm's label error (squared error of the target probabilities, over the signal of the teacher's) is
shared by all crops of a class or of an image? A crop counts for the image that fills at least half of it. The part
that independent errors would leave in the averages is subtracted, so small values can be negative.

    python scripts/explore_h2h_shared_error.py WORK LOCAL OUT.json   # folders of run_lpqld_head_to_head.py
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import run_label_storage_pilot as base
from scripts import run_lpqld_head_to_head as h


def main(work: str, local: str, out: str) -> None:
    torch.set_num_threads(5)
    s, cpu, report = base.Setup(epochs=30), torch.device("cpu"), {}
    full, crops = h.Labels("full", f"{local}/labels/full", s, cpu), [base.crops(s, e) for e in range(s.epochs)]
    for arm in h.ARMS[1:]:
        lab, report[arm] = h.Labels(arm, f"{work}/labels/{arm}", s, cpu), {}
        for t in h.REPORT_T:
            total, signal, err, n = 0.0, 0.0, torch.zeros(s.images, 1000), torch.zeros(s.images)
            for k in range(s.epochs * s.steps):
                b = base.batch_of(crops[k // s.steps], s, k % s.steps, cpu)
                if b["share"] < 0.5:
                    continue
                p = full.target(k * s.batch, b, t)
                d = lab.target(k * s.batch, b, t) - p
                total, signal = total + float((d**2).sum()), signal + float(((p - 1e-3) ** 2).sum())
                err.index_add_(0, b["image"], d)
                n.index_add_(0, b["image"], torch.ones(s.batch))
            r = {"error": total / signal}
            for name, size in (("class_shared", s.per_class), ("image_shared", 1)):
                e, m = err.view(-1, size, 1000).sum(1), n.view(-1, size).sum(1)
                between, groups = float((e**2 / m.clamp(min=1)[:, None]).sum()), len(m)
                r[name] = (between - (total - between) / (float(n.sum()) - groups) * groups) / signal
            report[arm][f"{t:g}"] = r
            print(arm, t, r, flush=True)
    with open(out, "w") as f:
        json.dump({"note": __doc__.split("\n\n")[0], "share_of_signal": report}, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
