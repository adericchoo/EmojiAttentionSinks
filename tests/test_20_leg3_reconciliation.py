"""Offline unit tests for script 20's byte-fallback vs ASCII-text classifier.

No model is loaded: the classifier is a pure function of (raw bytes, decoded string).

    python -I tests/test_20_leg3_reconciliation.py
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


rec = _load_script("20_leg3_reconciliation.py", "leg3_reconciliation")


def test_bare_high_byte_is_fallback():
    # A lone 0xF0 byte decodes to the replacement character -> byte fallback.
    assert rec.classify_token_kind(bytes([0xF0]), "�") == "byte_fallback"
    # A lone high byte even if some decoder returns something odd is still a fallback.
    assert rec.classify_token_kind(bytes([0xE2]), "�") == "byte_fallback"


def test_ascii_characters_are_text():
    # The characters that spell leg-3's 'e2b1c4f0' control are ordinary text tokens.
    assert rec.classify_token_kind(b"e", "e") == "text"
    assert rec.classify_token_kind(b"2", "2") == "text"
    assert rec.classify_token_kind(b"f0", "f0") == "text"
    assert rec.classify_token_kind(b"e2", "e2") == "text"


def test_multibyte_complete_token_is_text():
    # A whole-character multi-byte token (e.g. a merged word piece) is text, not fallback.
    assert rec.classify_token_kind("paper".encode("utf-8"), "paper") == "text"


def test_leg3_ascii_verdict_helper():
    # No real fragments, one ASCII control -> leg-3 control judged ASCII text.
    assert rec.leg3_was_ascii(0, 1) is True
    # A real fragment present -> not purely ASCII.
    assert rec.leg3_was_ascii(1, 1) is False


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
