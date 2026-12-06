"""Offline unit tests for script 24's additive-excess and Spearman helpers.

No model is loaded: the excess and the rank correlation are pure functions.

    python -I tests/test_24_gpt2_diagnostics.py
"""
import importlib.util
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load_script(filename, name):
    path = os.path.join(ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s24 = _load_script("24_gpt2_diagnostics.py", "gpt2_diagnostics")


def _close(a, b):
    return abs(a - b) < 1e-9


def test_additive_excess():
    assert _close(s24.additive_excess(0.50, 0.32), 0.18)
    assert _close(s24.additive_excess(0.10, 0.40), -0.30)


def test_spearman_perfect_monotonic():
    # Strictly increasing y vs x -> rho = 1.
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert _close(s24.spearman_rho(xs, ys), 1.0)
    # Strictly decreasing -> rho = -1.
    zs = [10.0, 8.0, 6.0, 4.0, 2.0]
    assert _close(s24.spearman_rho(xs, zs), -1.0)


def test_spearman_is_rank_based_not_value_based():
    # A monotonic but non-linear relation still gives rho = 1 (Spearman, not Pearson).
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [1.0, 4.0, 9.0, 16.0]
    assert _close(s24.spearman_rho(xs, ys), 1.0)


def test_spearman_handles_ties():
    # Tied x-values get averaged ranks; a constant variable yields NaN (undefined).
    xs = [1.0, 1.0, 2.0, 3.0]
    ys = [5.0, 6.0, 7.0, 8.0]
    rho = s24.spearman_rho(xs, ys)
    # Still a strong positive association despite the tie.
    assert rho == rho  # not NaN
    assert rho > 0.8
    constant = [2.0, 2.0, 2.0, 2.0]
    assert s24.spearman_rho(constant, ys) != s24.spearman_rho(constant, ys)  # NaN != NaN


def test_spearman_degenerate_inputs():
    assert s24.spearman_rho([1.0], [2.0]) != s24.spearman_rho([1.0], [2.0])  # too few -> NaN
    assert s24.spearman_rho([1.0, 2.0], [3.0]) != s24.spearman_rho([1.0, 2.0], [3.0])  # length mismatch -> NaN


def test_average_ranks_values():
    # 1-based ranks with tie averaging.
    ranks = s24._average_ranks([40.0, 10.0, 30.0, 20.0])
    assert ranks == [4.0, 1.0, 3.0, 2.0]
    tied = s24._average_ranks([10.0, 10.0, 20.0])
    assert tied == [1.5, 1.5, 3.0]


def _run_all():
    passed = 0
    failed = 0
    for name in sorted(dir(sys.modules[__name__])):
        if not name.startswith("test_"):
            continue
        try:
            getattr(sys.modules[__name__], name)()
            print("PASS %s" % name)
            passed = passed + 1
        except AssertionError as error:
            print("FAIL %s: %s" % (name, error))
            failed = failed + 1
    print("\n%d passed, %d failed" % (passed, failed))
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
