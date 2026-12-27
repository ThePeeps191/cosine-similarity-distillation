"""Pre-push import verification for all active library modules, scripts, and reference code.

Run from repo root:
    python scripts/check_imports.py
"""

from __future__ import annotations

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

MODULES = [
    "ctq_kd",
    "simhash_csd",
    "ctq_kd.config",
    "ctq_kd.utils",
    "ctq_kd.models",
    "ctq_kd.data",
    "ctq_kd.core",
    "ctq_kd.trainer",
    "ctq_kd.plotting",
    "scripts.verify_icml_theory",
    "scripts.verify_icml_cpu_mechanisms",
    "scripts.verify_icml_breakthrough_theory",
    "scripts.verify_icml_unified_metrics",
    "scripts.predict_student_ranking",
    "scripts.two_part_model",
    "scripts.evaluate_final_matrix",
    "scripts.verify_label_value",
    "scripts.analyze_student_runs",
    "scripts.build_anonymous_release",
    "scripts.verify_external_teachers",
    "scripts.shared_error",
    "scripts.verify_shared_floor",
    "scripts.verify_repair_groups",
    "scripts.score_locked_runs",
    "scripts.run_breakthrough_probes",
    "scripts.run_icml_confirmatory",
    "scripts.eval_student_linear_probe",
    "scripts.run_nlp_bge_bench",
    "scripts.run_nlp_val_and_oracles",
    "scripts.run_stl10_bench",
    "scripts.generate_icml_figures",
    "scripts.run_cifar_cuda_port_check",
    "scripts.run_imagenet_colab",
    "scripts.storage_audit",
    "scripts.check_paper_parity",
    "ctq_reference",
    "main",
]


def main() -> None:
    failed = []
    for mod in MODULES:
        if mod == "scripts.build_anonymous_release" and not os.path.exists(os.path.join(ROOT, "scripts", "build_anonymous_release.py")):
            continue  # not part of the anonymous release
        try:
            importlib.import_module(mod)
            print(f"  [OK]   {mod}")
        except Exception as e:
            print(f"  [FAIL] {mod}: {e}")
            failed.append((mod, e))

    if failed:
        print(f"\n{len(failed)} module(s) failed to import.")
        sys.exit(1)
    print(f"\nAll {len(MODULES)} active modules imported cleanly.")


if __name__ == "__main__":
    main()
