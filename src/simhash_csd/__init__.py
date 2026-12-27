"""Former name of ``ctq_kd``. Every ``simhash_csd`` import resolves to the same module objects."""

import importlib
import sys

import ctq_kd as _pkg

for _m in ("config", "core", "data", "models", "plotting", "trainer", "utils"):
    sys.modules[f"{__name__}.{_m}"] = importlib.import_module(f"ctq_kd.{_m}")
sys.modules[__name__] = _pkg
