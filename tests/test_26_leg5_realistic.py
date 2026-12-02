"""Offline unit tests for the space-merged-lead span handling (Leg 5-realistic).

No model is loaded. The one property the realistic leg depends on is that the span
locator treats the leading space that byte-level BPE glues onto the emoji's first
token as PART of that lead token — not as a separate boundary that would split or
reject the span. Both halves of that (offset overlap, decode-validation after strip)
are pure functions of eas.span and are exercised here with synthetic offsets and a
tiny fake tokenizer.

    python -I tests/test_26_leg5_realistic.py
"""
import importlib.util
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eas.span import locate_span_by_offsets, validate_span, SpanNotFound


class _FakeTok:
    """Minimal tokenizer: decode(ids) concatenates each id's text piece."""

    def __init__(self, pieces):
        self._pieces = pieces

    def decode(self, ids):
        text = ""
        for token_id in ids:
            text = text + self._pieces[token_id]
        return text


# Toy sentence "go <emoji>x" where the emoji occupies a single character at index 3.
# Byte-level BPE fuses the preceding space (index 2) onto the emoji's lead token, so
# that token's offset begins at char 2, one character BEFORE the span's own text.
#   token 0  "go"        offset (0, 2)
#   token 1  " <emoji>"  offset (2, 4)   <- swallows the leading space
#   token 2  "x"         offset (4, 5)
_OFFSETS = [(0, 2), (2, 4), (4, 5)]
_EMOJI_CHAR_START, _EMOJI_CHAR_END = 3, 4
_INPUT_IDS = [101, 102, 103]
_FAKE = _FakeTok({101: "go", 102: " \U0001F600", 103: "x"})


def test_space_merged_lead_is_located():
    # The space-merged lead token overlaps the emoji's char range and must be selected,
    # even though its offset starts at the space one char earlier.
    idx = locate_span_by_offsets(_OFFSETS, _EMOJI_CHAR_START, _EMOJI_CHAR_END)
    assert idx == [1]


def test_space_merged_lead_validates_after_strip():
    # Decoding the selected token yields " <emoji>"; validation must strip the leading
    # space and accept it (not raise), i.e. the space is part of the lead, not a boundary.
    idx = locate_span_by_offsets(_OFFSETS, _EMOJI_CHAR_START, _EMOJI_CHAR_END)
    validate_span(_FAKE, _INPUT_IDS, idx, "\U0001F600")  # must not raise


def test_boundary_crossing_still_rejected():
    # A genuine boundary (the lead token also covers a non-space letter outside the span)
    # must still fail validation, so the guard is not simply disabled.
    offsets = [(0, 2), (1, 4), (4, 5)]  # token 1 covers "o <emoji>", pulling in a letter
    fake = _FakeTok({101: "go", 102: "o \U0001F600", 103: "x"})
    idx = locate_span_by_offsets(offsets, _EMOJI_CHAR_START, _EMOJI_CHAR_END)
    raised = False
    try:
        validate_span(fake, [101, 102, 103], idx, "\U0001F600")
    except SpanNotFound:
        raised = True
    assert raised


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
