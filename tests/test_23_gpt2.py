"""Offline unit tests for script 23's GPT-2 outcome decision and head bookkeeping.

No model is loaded: the outcome decision is a pure function of the key ratios, and the
head bookkeeping (reused from script 21) is pure. GPT-2 is standard multi-head attention,
so the query-head -> KV-head mapping is the identity.

    python -I tests/test_23_gpt2.py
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


s23 = _load_script("23_gpt2.py", "gpt2_leg")


def test_inconclusive_when_underpowered_and_ordering_not_clean():
    # Qwen failure mode: positive weak AND the exposed byte-token falls BELOW the word
    # baseline (0.81x) -> the ordering is not clean -> inconclusive, no verdict.
    assert s23.decide_gpt2_outcome(1.37, 0.81, 0.588, 0.37, False, False) == "inconclusive"
    # NaN reference ratio is treated as not powered; ordering not clean -> inconclusive.
    assert s23.decide_gpt2_outcome(float("nan"), 0.90, 0.50, 0.40, True, False) == "inconclusive"


def test_weak_consistent_when_underpowered_but_ordering_clean():
    # GPT-2 case: positive misses the 2.0x bar (1.83x), but the exposed byte-token sits
    # clearly above the word baseline (1.57x), ASCII is flat (0.37x), byte near the
    # emoji positive (0.954) -> weak but directionally consistent.
    assert s23.decide_gpt2_outcome(1.83, 1.57, 0.954, 0.37, False, False) == "weak_consistent"


def test_weak_consistent_requires_ascii_flat():
    # Same weak positive and byte-token above word, but ASCII is NOT flat (1.0x) -> the
    # ordering is not clean, so it falls back to inconclusive, not weak_consistent.
    assert s23.decide_gpt2_outcome(1.83, 1.57, 0.954, 1.00, False, False) == "inconclusive"


def test_replicates_when_powered_and_byte_sinks_and_ascii_flat():
    # Powered positive, exposed byte-token meets shape, ASCII does not -> replicates.
    assert s23.decide_gpt2_outcome(4.00, 3.00, 0.80, 0.40, True, False) == "replicates"


def test_does_not_replicate_when_byte_flat_but_powered():
    # Powered positive, exposed byte-token flat (below FLAT_WORD_MULTIPLE), not meeting shape.
    assert s23.decide_gpt2_outcome(4.00, 1.10, 0.30, 0.40, False, False) == "does_not_replicate"


def test_partial_when_neither_clean():
    # Powered, byte-token above the flat bar but not meeting the full shape criterion,
    # and ASCII also elevated -> neither clean replication nor clean flat.
    assert s23.decide_gpt2_outcome(4.00, 1.80, 0.50, 1.20, False, True) == "partial"
    # Powered, byte-token meets shape but ASCII ALSO meets shape -> not a clean replication.
    assert s23.decide_gpt2_outcome(4.00, 3.00, 0.80, 2.50, True, True) == "partial"


def test_mha_head_bookkeeping_is_identity():
    # GPT-2 is multi-head attention: query heads == KV heads, one query head per group.
    assert s23.s21.query_heads_per_kv_group(16, 16) == 1
    got = []
    for query_head in range(16):
        got.append(s23.s21.kv_group_for_query_head(query_head, 16, 16))
    expected = []
    for index in range(16):
        expected.append(index)
    assert got == expected


def test_attention_head_axis_check_reused():
    # A captured GPT-2 tensor [L, H, n, n]: the head axis is the full head count.
    assert s23.s21.attention_head_dim_matches_query_heads((24, 16, 7, 7), 16) is True
    assert s23.s21.attention_head_dim_matches_query_heads((24, 8, 7, 7), 16) is False


def test_architecture_description_distinguishes_blocks():
    gpt2_text = s23.architecture_description("gpt2")
    neox_text = s23.architecture_description("gpt_neox")
    assert "SEQUENTIAL" in gpt2_text
    assert "PARALLEL" in neox_text
    assert gpt2_text != neox_text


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
