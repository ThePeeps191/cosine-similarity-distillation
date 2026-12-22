"""Pre-push import verification for all SimHash-CSD library modules and scripts.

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
    "simhash_csd",
    "simhash_csd.config",
    "simhash_csd.utils",
    "simhash_csd.models",
    "simhash_csd.data",
    "simhash_csd.core",
    "simhash_csd.trainer",
    "simhash_csd.plotting",
    "scripts.run_cifar_benchmarks",
    "scripts.run_crd_protocol",
    "scripts.run_table1_upgrades",
    "scripts.run_nlp_bge_bench",
    "scripts.run_stl10_bench",
    "scripts.run_vit_and_ensemble",
    "scripts.run_tier_b",
    "scripts.run_tier_c",
    "scripts.run_bussgang_multiseed",
    "scripts.run_frontier_experiments",
    "scripts.run_nlp_bussgang",
    "scripts.run_stiefel_sweep",
    "scripts.run_bussgang_ablation",
    "scripts.run_bussgang_screen",
    "scripts.verify_theory_normalized",
    "scripts.run_nlp_val_and_oracles",
    "scripts.run_cifar_val_and_fresh",
    "scripts.run_post_push_autonomous",
    "scripts.run_final_verification_runs",
    "scripts.extract_final_epoch_tables",
    "scripts.run_pre_colab_local_suite",
    "scripts.run_cifar_cuda_port_check",
    "scripts.run_imagenet_colab",
    "scripts.eval_student_linear_probe",
    "scripts.run_phase2_val_screen",
    "scripts.run_phase2_final_suite",
    "scripts.screen_srd_vkd_2bit",
    "scripts.verify_icml_theory",
    "scripts.verify_icml_cpu_mechanisms",
    "scripts.verify_icml_breakthrough_theory",
    "scripts.run_breakthrough_probes",
    "scripts.run_icml_confirmatory",
    "scripts.generate_method_diagram",
    "scripts.generate_figures",
    "scripts.generate_icml_figures",
    "scripts.storage_audit",
    "simhash_csd_reference",
    "main",
]


def main() -> None:
    failed = []
    for mod in MODULES:
        try:
            importlib.import_module(mod)
            print(f"  [OK]   {mod}")
        except Exception as e:
            print(f"  [FAIL] {mod}: {e}")
            failed.append((mod, e))

    if failed:
        print(f"\n{len(failed)} module(s) failed to import.")
        sys.exit(1)
    print(f"\nAll {len(MODULES)} modules imported cleanly.")


if __name__ == "__main__":
    main()
