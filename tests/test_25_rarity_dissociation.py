"""Offline unit tests for script 25's mechanism verdict and frequency helper.

No model is loaded: the verdict is a pure function of two excess values and the bars.

    python -I tests/test_25_rarity_dissociation.py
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


s25 = _load_script("25_rarity_dissociation.py", "rarity_dissociation")

CLEAR = 0.05
LOW = 0.33
HIGH = 0.66


def test_byte_structure_when_rare_word_flat():
    # Byte-token sinks (excess 0.60); rare word barely moves (0.05 -> fraction 0.083 < 0.33).
    assert s25.classify_mechanism(0.60, 0.05, CLEAR, LOW, HIGH) == "byte_structure"


def test_rarity_when_rare_word_sinks_too():
    # Rare word sinks nearly as hard (0.50 of 0.60 -> fraction 0.83 >= 0.66).
    assert s25.classify_mechanism(0.60, 0.50, CLEAR, LOW, HIGH) == "rarity"


def test_partial_in_between():
    # Rare word sinks part way (0.30 of 0.60 -> fraction 0.50, between LOW and HIGH).
    assert s25.classify_mechanism(0.60, 0.30, CLEAR, LOW, HIGH) == "partial"


def test_inconclusive_when_byte_did_not_sink():
    # Byte excess below the clear bar -> the decisive cell cannot be read.
    assert s25.classify_mechanism(0.02, 0.00, CLEAR, LOW, HIGH) == "inconclusive"
    # NaN byte excess -> inconclusive.
    assert s25.classify_mechanism(float("nan"), 0.10, CLEAR, LOW, HIGH) == "inconclusive"
    # NaN rare excess (byte sank) -> inconclusive, not a false verdict.
    assert s25.classify_mechanism(0.60, float("nan"), CLEAR, LOW, HIGH) == "inconclusive"


def test_boundary_at_low_and_high():
    # Exactly at LOW is not "byte_structure" (strict <): fraction 0.33 -> partial.
    assert s25.classify_mechanism(1.00, 0.33, CLEAR, LOW, HIGH) == "partial"
    # Exactly at HIGH is "rarity" (>=).
    assert s25.classify_mechanism(1.00, 0.66, CLEAR, LOW, HIGH) == "rarity"
    # Just below LOW is byte_structure.
    assert s25.classify_mechanism(1.00, 0.32, CLEAR, LOW, HIGH) == "byte_structure"


def test_merge_rank_subtracts_base_offset():
    # merge rank = id - 256 (the byte-level base-byte offset).
    assert s25.merge_rank(14931) == 14931 - 256
    assert s25.merge_rank(256) == 0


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
