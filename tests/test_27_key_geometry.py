"""Offline unit tests for Leg 27's fused-QKV third slicing and the Spearman helper.

No model is loaded. The one representational-plumbing fact Leg 27 depends on is that the
fused query_key_value projection packs, per head, [query | key | value] along the last
dimension, so the KEY third is [d:2d] and the QUERY third is [0:d]. A constructed tensor
with distinct, known thirds verifies the slicer; the rank-correlation helper is checked too.

    python -I tests/test_27_key_geometry.py
"""
import importlib.util
import os
import sys

import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load_script(filename, name):
    path = os.path.join(ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s27 = _load_script("27_key_geometry.py", "key_geometry")


def _close(a, b):
    return abs(a - b) < 1e-9


def test_slice_qkv_thirds_picks_the_right_third():
    # head_dim = 3, two heads, one position. Build a [1, 1, 2, 9] tensor where, per head,
    # the query third is 100+, the key third is 200+, the value third is 300+.
    head_dim = 3
    per_head = [
        [100.0, 101.0, 102.0, 200.0, 201.0, 202.0, 300.0, 301.0, 302.0],  # head 0
        [110.0, 111.0, 112.0, 210.0, 211.0, 212.0, 310.0, 311.0, 312.0],  # head 1
    ]
    reshaped = torch.tensor([[per_head]])  # shape [1, 1, 2, 9]
    query, key, value = s27.slice_qkv_thirds(reshaped, head_dim)
    assert query.shape[-1] == head_dim and key.shape[-1] == head_dim and value.shape[-1] == head_dim
    # head 0
    assert _close(float(query[0, 0, 0, 0]), 100.0)
    assert _close(float(key[0, 0, 0, 0]), 200.0)
    assert _close(float(value[0, 0, 0, 0]), 300.0)
    # head 1
    assert _close(float(key[0, 0, 1, 2]), 212.0)
    assert _close(float(query[0, 0, 1, 1]), 111.0)


def test_slice_qkv_thirds_key_norm_is_the_key_third():
    # The key third's norm must come from the KEY slice, not query or value.
    head_dim = 2
    reshaped = torch.tensor([[[[3.0, 0.0, 4.0, 0.0, 99.0, 99.0]]]])  # q=(3,0) k=(4,0) v=(99,99)
    _q, key, _v = s27.slice_qkv_thirds(reshaped, head_dim)
    norm = float(torch.linalg.vector_norm(key[0, 0, 0, :]))
    assert _close(norm, 4.0)  # ||(4,0)|| = 4, not 3 (query) or ~140 (value)


def test_spearman_monotonic_and_inverse():
    assert _close(s27.spearman_rho([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]), 1.0)
    assert _close(s27.spearman_rho([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]), -1.0)


def test_spearman_degenerate():
    assert s27.spearman_rho([1.0], [2.0]) != s27.spearman_rho([1.0], [2.0])  # too few -> NaN
    # a constant variable has zero spread -> undefined (NaN)
    assert s27.spearman_rho([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) != s27.spearman_rho([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])


def test_cov_is_scale_relative():
    # CoV = |std / mean|; a flat series has ~0 CoV, a spread one is larger.
    flat = s27.coefficient_of_variation([5.0, 5.0, 5.0, 5.0])
    spread = s27.coefficient_of_variation([1.0, 5.0, 9.0, 13.0])
    assert _close(flat, 0.0)
    assert spread > flat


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
