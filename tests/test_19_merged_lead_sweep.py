"""Offline unit tests for script 19's byte filter and exposure labeller.

No model is loaded: the merged-lead-token byte filter and the first-token exposure
label are checked on constructed bytes.

    python -I tests/test_19_merged_lead_sweep.py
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


mls = _load_script("19_merged_lead_sweep.py", "merged_lead_sweep")


def test_byte_filter_keeps_bare_multibyte_prefixes():
    # F0 9F (4-byte lead + continuation) and E2 80 (3-byte lead + continuation) pass.
    assert mls.is_merged_lead_bytes(bytes([0xF0, 0x9F])) is True
    assert mls.is_merged_lead_bytes(bytes([0xE2, 0x80])) is True
    assert mls.is_merged_lead_bytes(bytes([0xE3, 0x80])) is True


def test_byte_filter_rejects_non_prefixes():
    # A single bare byte is not a merged lead token.
    assert mls.is_merged_lead_bytes(bytes([0xF0])) is False
    # A complete 4-byte character is not a bare prefix.
    assert mls.is_merged_lead_bytes(bytes([0xF0, 0x9F, 0x98, 0x80])) is False
    # An ASCII pair (no multi-byte lead) is rejected.
    assert mls.is_merged_lead_bytes(bytes([0x61, 0x62])) is False
    # Lead byte, but the second byte is not a continuation byte.
    assert mls.is_merged_lead_bytes(bytes([0xF0, 0x41])) is False
    # A continuation byte in the lead position is rejected.
    assert mls.is_merged_lead_bytes(bytes([0x80, 0x80])) is False


def test_exposure_label_exposed_vs_merged():
    # An emoji that tokenises as [F0 9F, ...] exposes the lead.
    emoji_bytes = "\U0001F600".encode("utf-8")
    exposed = mls.label_first_token(bytes([0xF0, 0x9F]), bytes([0xF0, 0x9F]), emoji_bytes)
    assert exposed == "exposed", exposed
    # A punctuation mark that fuses into one whole-character token is fully merged.
    dash_bytes = "—".encode("utf-8")
    merged = mls.label_first_token(dash_bytes, bytes([0xE2, 0x80]), dash_bytes)
    assert merged == "merged", merged


def test_exposure_label_bare_and_other():
    # A lead that did not merge at all leaves a single bare byte first.
    bare = mls.label_first_token(bytes([0xF0]), bytes([0xF0, 0x90]), "\U00010000".encode("utf-8"))
    assert bare == "bare_byte", bare
    # Some other multi-byte token that is neither the expected lead nor the character.
    other = mls.label_first_token(bytes([0x20, 0xE2, 0x80]), bytes([0xE2, 0x80]), "—".encode("utf-8"))
    assert other == "other", other


def test_continuation_byte_entropy_spread_vs_single():
    # Three characters whose third bytes differ -> positive entropy.
    spread = [
        {"char": "–"},  # E2 80 93
        {"char": "—"},  # E2 80 94
        {"char": "…"},  # E2 80 A6
    ]
    entropy = mls.continuation_byte_entropy(spread)
    assert entropy > 0.0, entropy
    # A single exposing character -> zero entropy.
    single = [{"char": "、"}]  # E3 80 81
    assert mls.continuation_byte_entropy(single) == 0.0


def test_block_label_for_known_leads():
    assert mls.block_label_for_lead(0xE2, 0x80) == "General Punctuation"
    assert mls.block_label_for_lead(0xE3, 0x80) == "CJK Symbols and Punctuation"
    # F0 9F opens the pictographic planes.
    label = mls.block_label_for_lead(0xF0, 0x9F)
    assert "Pictographs" in label or "Mahjong" in label, label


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
