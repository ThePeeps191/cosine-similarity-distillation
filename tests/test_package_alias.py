import importlib
import subprocess
import sys


def test_old_package_name_resolves_to_the_same_modules():
    import ctq_kd.core
    import ctq_kd.trainer
    import simhash_csd
    from simhash_csd.core import logit_standardize

    assert simhash_csd is sys.modules["ctq_kd"]
    assert importlib.import_module("simhash_csd.trainer") is ctq_kd.trainer
    assert logit_standardize is ctq_kd.core.logit_standardize


def test_old_name_imports_first_in_a_fresh_process():
    code = "import sys; sys.path.insert(0, 'src'); import simhash_csd.core as a, ctq_kd.core as b; assert a is b"
    subprocess.run([sys.executable, "-c", code], check=True)
