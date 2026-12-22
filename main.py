"""Turnkey Clean-Clone Verification, Figure Regeneration, and ICML Confirmatory Entry Point.

Usage:
    python main.py                  # Clean-clone safe: check imports + regenerate all figures from artifacts/*.json
    python main.py --rebuild-theory # Recompute CPU theory JSONs from cached teacher tensors in results/
    python main.py --run-students   # Also launch the confirmatory CIFAR/STL-10 student benchmarks (GPU/MPS)
"""

from __future__ import annotations

import os as _os
import sys as _sys

_SRC = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)

import argparse
import subprocess
import time

from simhash_csd.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(description="Condition, Then Quantize — Reproducible Entry Point")
    parser.add_argument(
        "--rebuild-theory",
        action="store_true",
        help="Recompute CPU theory & mechanism JSONs from cached teacher features in results/.",
    )
    parser.add_argument(
        "--run-students",
        action="store_true",
        help="Also run multi-seed confirmatory student benchmarks (GPU/MPS recommended).",
    )
    args = parser.parse_args()

    t0 = time.time()
    cfg = Config()
    py = _sys.executable
    print("=" * 72)
    print(f"Condition, Then Quantize | Device: {cfg.device}")
    print("=" * 72)

    cmds: list[list[str]] = [[py, "scripts/check_imports.py"]]
    if args.rebuild_theory:
        cmds.extend([
            [py, "scripts/verify_icml_theory.py"],
            [py, "scripts/verify_icml_cpu_mechanisms.py"],
            [py, "scripts/verify_icml_breakthrough_theory.py"],
            [py, "scripts/verify_icml_unified_metrics.py"],
        ])
    cmds.append([py, "scripts/generate_icml_figures.py"])

    for cmd in cmds:
        print(f"[RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    if args.run_students:
        student_cmds = [
            [py, "scripts/run_icml_confirmatory.py", "--stage", "teachers"],
            [py, "scripts/run_icml_confirmatory.py", "--stage", "stl10_confirm"],
            [py, "scripts/run_icml_confirmatory.py", "--stage", "cifar_r56_confirm"],
            [py, "scripts/run_icml_confirmatory.py", "--stage", "cifar_r32x4_confirm"],
        ]
        for cmd in student_cmds:
            print(f"[RUN] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

    print(f"\nCompleted in {(time.time() - t0) / 60.0:.2f} minutes.")


if __name__ == "__main__":
    main()
