"""Offline unit tests for script 21's GQA head-index bookkeeping.

No model is loaded: the mapping from query heads to KV groups, and the check that the
captured attention tensor's head axis is the full query-head axis, are pure functions.
A constructed attention tensor stands in for a real capture.

    python -I tests/test_21_second_model.py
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


s21 = _load_script("21_second_model.py", "second_model")


def test_query_heads_per_kv_group_divides():
    # Qwen2.5-0.5B shape: 14 query heads, 2 KV heads -> 7 query heads per KV head.
    assert s21.query_heads_per_kv_group(14, 2) == 7
    # Multi-head attention (no grouping) -> one query head per KV head.
    assert s21.query_heads_per_kv_group(16, 16) == 1


def test_query_heads_per_kv_group_rejects_non_multiple():
    # A query-head count that is not a multiple of the KV-head count is not standard GQA.
    raised = False
    try:
        s21.query_heads_per_kv_group(14, 3)
    except ValueError:
        raised = True
    assert raised is True
    # A non-positive KV-head count is rejected too.
    raised_zero = False
    try:
        s21.query_heads_per_kv_group(14, 0)
    except ValueError:
        raised_zero = True
    assert raised_zero is True


def test_kv_group_for_query_head_blocks_are_contiguous():
    # 14 query heads over 2 KV heads: heads 0..6 read KV 0, heads 7..13 read KV 1.
    expected = []
    for index in range(7):
        expected.append(0)
    for index in range(7):
        expected.append(1)
    got = []
    for query_head in range(14):
        got.append(s21.kv_group_for_query_head(query_head, 14, 2))
    assert got == expected
    # First head of the second block maps to KV 1, last head of the first block to KV 0.
    assert s21.kv_group_for_query_head(7, 14, 2) == 1
    assert s21.kv_group_for_query_head(6, 14, 2) == 0


def test_kv_group_for_query_head_out_of_range():
    raised = False
    try:
        s21.kv_group_for_query_head(14, 14, 2)
    except ValueError:
        raised = True
    assert raised is True


def test_attention_head_axis_matches_query_heads():
    # A constructed capture [L, Hq, n, n]: the head axis is the query-head count.
    n_layers = 3
    n_query_heads = 14
    n_tokens = 5
    constructed_shape = (n_layers, n_query_heads, n_tokens, n_tokens)
    assert s21.attention_head_dim_matches_query_heads(constructed_shape, 14) is True
    # If a tensor carried only the KV heads, the check must fail (that is the bug to catch).
    kv_only_shape = (n_layers, 2, n_tokens, n_tokens)
    assert s21.attention_head_dim_matches_query_heads(kv_only_shape, 14) is False
    # A non-4D shape is rejected.
    assert s21.attention_head_dim_matches_query_heads((14, 5, 5), 14) is False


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
