"""Turnkey CPU Theory Verification, Figure Generation, and ICML Confirmatory Entry Point.

Usage:
    python main.py                  # Run zero-GPU theory verification + regenerate all paper figures
    python main.py --run-students   # Also launch the confirmatory CIFAR/STL-10/NLP student pipeline

Every stage is idempotent and skips any run whose tracked artifact or history already exists.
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

    cpu_cmds = [
        [py, "scripts/check_imports.py"],
        [py, "scripts/verify_icml_theory.py"],
        [py, "scripts/verify_icml_breakthrough_theory.py"],
        [py, "scripts/generate_icml_figures.py"],
    ]
    for cmd in cpu_cmds:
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
