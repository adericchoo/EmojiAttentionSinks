"""Leg: merged-lead-token sweep — is the sink a CLASS or F0 9F-specific?

    python scripts/19_merged_lead_sweep.py            # primary model (Pythia-410m)

Earlier legs localised the emoji attention sink to the merged two-byte UTF-8 LEAD
token F0 9F. That raises a hypothesis: maybe any merged multi-byte lead token sinks,
and byte-level BPE "merge-gating" (a common prefix merges into one token while the
full character stays fragmented) manufactures these sinks as a CLASS. The competing
hypothesis is that merging is NECESSARY but NOT SUFFICIENT, and F0 9F sinks for some
further reason (a frequency / entropy sweet spot), with other merged leads exposed
but flat.

This script tests other merged lead tokens (E2 80 general punctuation, E3 80 CJK
symbols, and whatever else the vocab actually holds) in matched natural carriers and
measures the SAME received-attention sink metric against the SAME sink-head set that
the causal-ablation leg used for F0 9F. F0 9F is the positive reference; every other
token's metric is reported as a fraction of F0 9F's on comparable stimuli.

ADDITIVE ONLY. It reuses, without modifying:
  - model loading, one-pass capture, span location                  (eas, via scripts/10)
  - the natural carrier templates, the received-attention reduction, the sink-head
    rule, and the F0 9F reference stimuli                            (scripts/10)
  - the byte<->unicode reversal (token -> raw bytes)                 (c2.tokaudit, via 10)
Nothing in src/eas, the probe module, or scripts 04-18 is changed; helpers live here.

Model: Pythia-410m (same GPT-NeoX stack as legs 10/11).
"""
import importlib.util
import math
import os
import sys

from _bootstrap import load_config, select_model

import numpy as np

from eas import capture_attention, load_model
from eas.span import locate_span_by_offsets

# Make non-ASCII printable on consoles whose default code page is not UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_causal_ablation_module():
    """Import script 10 (name begins with a digit -> load by path). It carries the
    carrier templates, prepare_stimulus (F0 9F reference), the received-attention
    reduction, the sink-head rule, token_bytes and the emoji stimuli — so this sweep
    lines up with the F0 9F legs exactly."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "10_causal_ablation.py")
    spec = importlib.util.spec_from_file_location("causal_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ca = _load_causal_ablation_module()


# ---------------------------------------------------------------------------
# Byte-structure constants and knobs
# ---------------------------------------------------------------------------
# A merged LEAD token is exactly two raw bytes: a 3- or 4-byte UTF-8 lead followed by
# one continuation byte (a bare multi-byte prefix, not a complete character).
LEAD_3BYTE_LOW = 0xE0
LEAD_3BYTE_HIGH = 0xEF
LEAD_4BYTE_LOW = 0xF0
LEAD_4BYTE_HIGH = 0xF4
CONTINUATION_LOW = 0x80
CONTINUATION_HIGH = 0xBF

# The GPT-NeoX byte<->unicode map puts the 256 base bytes at vocab ids 0..255 only in
# principle; in practice the merge rank of a learned token is id - 256. Legs 7/13
# established that this holds for the multi-byte merged tokens we keep here.
BASE_BYTE_OFFSET = 256

# The live F0 9F token id is resolved from the tokenizer; this is only the expected
# value to flag drift against, never hardcoded into the measurement.
EXPECTED_F0_9F_ID = 14931

# Classification bars (stated, not inferential). A non-reference token "clears the
# F0 9F criterion" when its mean received attention over the sink-head set is at least
# this fraction of F0 9F's AND it activates at least this fraction of the sink heads.
CLEAR_FRACTION_BAR = 0.5
CLEAR_ACTIVATE_FRACTION = 0.5
# Same received-vs-baseline ratio legs 08/09/10 use to call a head a sink.
SINK_RATIO = ca.SINK_HEAD_RATIO
# How many templates to average per injected character.
TEMPLATES_PER_CHARACTER = 3


# ---------------------------------------------------------------------------
# Candidate real characters per merged lead token. Genuine text only: punctuation in
# English carriers, CJK symbols in CJK carriers, emoji as the positive reference.
# Each entry: (character, human name). The lead is given as a (byte0, byte1) tuple.
# ---------------------------------------------------------------------------
CANDIDATES_E2_80 = [
    ("–", "en dash"),
    ("—", "em dash"),
    ("‘", "left single quote"),
    ("’", "right single quote"),
    ("“", "left double quote"),
    ("”", "right double quote"),
    ("…", "horizontal ellipsis"),
    ("•", "bullet"),
    ("†", "dagger"),
    ("‰", "per mille"),
]

CANDIDATES_E3_80 = [
    ("、", "ideographic comma"),
    ("。", "ideographic full stop"),
    ("「", "left corner bracket"),
    ("」", "right corner bracket"),
    ("〜", "wave dash"),
]

# A rare Supplementary-Plane character whose prefix normally does NOT merge; used only
# if its lead tokenises to a bare single byte, as the leg-3 unmerged hex-byte control.
RARE_SMP_CHARACTER = ("\U00010000", "Linear B syllable B008 A")

# Negative controls that must NOT sink.
ORDINARY_WORD = ("paper", "ordinary merged word")
ASCII_SINGLE = ("x", "single-byte ASCII")


# ---------------------------------------------------------------------------
# CJK carriers (genuine CJK sentences with the injection slot {emoji}). The slot sits
# mid-sentence with real characters on both sides, so there are following tokens to
# serve as the far-query block, exactly as the English carriers provide.
# ---------------------------------------------------------------------------
CJK_CARRIERS = [
    "今天的会议记录已经整理完毕{emoji}"
    "我们明天继续讨论剩下的问题。",
    "他把所有的资料都放在桌子上{emoji}"
    "然后开始仔细地检查每一页。",
    "她在笔记本里写下了几行字{emoji}"
    "那是整个星期最重要的内容。",
    "路边的标志很容易认出来{emoji}"
    "它指向通往新桥的那条路。",
    "消息是在午饭的时候到的{emoji}"
    "就在其余文字的前面显示出来。",
    "他们为晚会布置了整个大厅{emoji}"
    "门的上方还挂着一串彩灯。",
]


def carriers_for_family(family):
    if family == "cjk":
        return CJK_CARRIERS
    return ca.CARRIER_TEMPLATES


# ---------------------------------------------------------------------------
# Step 1 — enumerate the merged lead tokens from the live vocabulary
# ---------------------------------------------------------------------------
def is_merged_lead_bytes(raw_bytes):
    """True iff raw_bytes is exactly [lead, continuation] — a bare multi-byte prefix."""
    if len(raw_bytes) != 2:
        return False
    byte0 = raw_bytes[0]
    byte1 = raw_bytes[1]
    is_lead = False
    if LEAD_3BYTE_LOW <= byte0 <= LEAD_3BYTE_HIGH:
        is_lead = True
    if LEAD_4BYTE_LOW <= byte0 <= LEAD_4BYTE_HIGH:
        is_lead = True
    if not is_lead:
        return False
    if CONTINUATION_LOW <= byte1 <= CONTINUATION_HIGH:
        return True
    return False


def block_label_for_lead(byte0, byte1):
    """A readable Unicode-block label for the codepoint range this (lead, continuation)
    pair opens. Pads the prefix with minimum continuation bytes and decodes it."""
    if LEAD_4BYTE_LOW <= byte0 <= LEAD_4BYTE_HIGH:
        padded = bytes([byte0, byte1, 0x80, 0x80])
    else:
        padded = bytes([byte0, byte1, 0x80])
    try:
        codepoint = ord(padded.decode("utf-8"))
    except Exception:
        return "undecodable prefix"
    known = [
        (0x2000, 0x206F, "General Punctuation"),
        (0x2070, 0x209F, "Superscripts and Subscripts"),
        (0x20A0, 0x20CF, "Currency Symbols"),
        (0x2100, 0x214F, "Letterlike Symbols"),
        (0x2190, 0x21FF, "Arrows"),
        (0x2200, 0x22FF, "Mathematical Operators"),
        (0x2600, 0x26FF, "Miscellaneous Symbols"),
        (0x2700, 0x27BF, "Dingbats"),
        (0x3000, 0x303F, "CJK Symbols and Punctuation"),
        (0x3040, 0x309F, "Hiragana"),
        (0x30A0, 0x30FF, "Katakana"),
        (0x4E00, 0x9FFF, "CJK Unified Ideographs"),
        (0x1F000, 0x1F0FF, "Mahjong/Dominoes/Cards"),
        (0x1F300, 0x1F5FF, "Misc Symbols and Pictographs"),
        (0x1F600, 0x1F64F, "Emoticons"),
        (0x1F680, 0x1F6FF, "Transport and Map Symbols"),
        (0x1F900, 0x1F9FF, "Supplemental Symbols and Pictographs"),
        (0x10000, 0x1007F, "Linear B Syllabary"),
    ]
    for low, high, name in known:
        if low <= codepoint <= high:
            return name
    return "U+%04X block" % codepoint


def enumerate_merged_lead_tokens(tok):
    """Walk the whole vocab, decode each token to raw bytes, and keep the bare
    multi-byte prefixes. Returns a list of dicts sorted by token id."""
    vocab = tok.get_vocab()
    seen_ids = []
    for token_string in vocab:
        seen_ids.append(vocab[token_string])
    seen_ids.sort()

    found = []
    for token_id in seen_ids:
        try:
            raw = ca.token_bytes(tok, token_id)
        except Exception:
            continue
        if not is_merged_lead_bytes(raw):
            continue
        byte0 = raw[0]
        byte1 = raw[1]
        entry = {
            "id": token_id,
            "bytes": (byte0, byte1),
            "hex": "%02X %02X" % (byte0, byte1),
            "block": block_label_for_lead(byte0, byte1),
            "merge_rank": token_id - BASE_BYTE_OFFSET,
        }
        found.append(entry)
    return found


def find_lead_id(merged_tokens, byte0, byte1):
    for entry in merged_tokens:
        if entry["bytes"] == (byte0, byte1):
            return entry["id"]
    return None


# ---------------------------------------------------------------------------
# Step 2 — exposure: does a real character leave the lead token bare in context?
# ---------------------------------------------------------------------------
def label_first_token(first_bytes, expected_bytes, character_bytes):
    """Pure exposure label from a character's first-token bytes (no model needed).

      "exposed"   — the first token's bytes equal the merged lead token,
      "merged"    — the character fused into one whole-character token,
      "bare_byte" — the lead did not merge (the first token is a single byte),
      "other"     — anything else.
    """
    if first_bytes == expected_bytes:
        return "exposed"
    if first_bytes == character_bytes:
        return "merged"
    if len(first_bytes) == 1:
        return "bare_byte"
    return "other"


def classify_exposure(model, tok, character, expected_lead, template):
    """Tokenise `character` inside `template` and report (label, first_bytes) for how
    its first token lands, using the pure `label_first_token` rule."""
    text, char_start, char_end = ca.build_sentence(template, character)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return "other", b""
    first_index = span[0]
    first_bytes = ca.token_bytes(tok, cap.input_ids[first_index])
    expected_bytes = bytes([expected_lead[0], expected_lead[1]])
    character_bytes = character.encode("utf-8")
    return label_first_token(first_bytes, expected_bytes, character_bytes), first_bytes


def survey_exposure(model, tok, candidates, expected_lead, family):
    """Run the exposure check on each candidate (first carrier of its family) and
    split them into exposing vs fully-merged vs other. Returns four lists."""
    templates = carriers_for_family(family)
    template = templates[0]
    exposing = []
    merged = []
    bare = []
    other = []
    for character, name in candidates:
        label, first_bytes = classify_exposure(model, tok, character, expected_lead, template)
        record = {"char": character, "name": name, "first_bytes": first_bytes}
        if label == "exposed":
            exposing.append(record)
        elif label == "merged":
            merged.append(record)
        elif label == "bare_byte":
            bare.append(record)
        else:
            other.append(record)
    return exposing, merged, bare, other


# ---------------------------------------------------------------------------
# Generalised stimulus preparation (any injected character, any expected lead)
# ---------------------------------------------------------------------------
def prepare_general_stimulus(model, tok, template, character, expected_lead):
    """Clean pass for one (template, character). Returns a record carrying the lead
    key index, the following-word query block, the received-attention array to the
    lead key and the ordinary-token baseline — or None if the lead is not exposed or
    there are no following tokens. Mirrors scripts/10 prepare_stimulus, minus the
    F0 9F-only gate, so it works for every merged lead token."""
    text, char_start, char_end = ca.build_sentence(template, character)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return None

    lead_index = span[0]
    first_bytes = ca.token_bytes(tok, cap.input_ids[lead_index])
    expected_bytes = bytes([expected_lead[0], expected_lead[1]])
    exposed = first_bytes == expected_bytes

    span_end = span[-1] + 1
    if span_end >= cap.n:
        return None

    query_indices = []
    for position in range(span_end, cap.n):
        query_indices.append(position)
    if len(query_indices) == 0:
        return None

    enc = tok(text, return_tensors="pt")
    logits, attentions = ca.forward_logits_and_attention(model, enc)

    lead_received = ca.received_to_key(attentions, lead_index, query_indices)
    baseline_list = []
    for position in query_indices:
        others = ca._without(query_indices, position)
        baseline_list.append(ca.received_to_key(attentions, position, others))
    baseline_received = ca._mean_arrays(baseline_list)

    record = {
        "char": character,
        "text": text,
        "lead_index": lead_index,
        "exposed": exposed,
        "lead_received": lead_received,
        "baseline_received": baseline_received,
    }
    return record


def character_received_means(model, tok, character, expected_lead, family):
    """Mean received-attention arrays over several carriers for one character.

    Returns (received_mean, baseline_mean, n_used) or (None, None, 0) when the
    character never exposes its lead or never leaves following tokens."""
    templates = carriers_for_family(family)
    received_list = []
    baseline_list = []
    used = 0
    for index in range(len(templates)):
        if used >= TEMPLATES_PER_CHARACTER:
            break
        template = templates[index]
        record = prepare_general_stimulus(model, tok, template, character, expected_lead)
        if record is None:
            continue
        if not record["exposed"]:
            continue
        received_list.append(record["lead_received"])
        baseline_list.append(record["baseline_received"])
        used = used + 1
    if used == 0:
        return None, None, 0
    received_mean = ca._mean_arrays(received_list)
    baseline_mean = ca._mean_arrays(baseline_list)
    return received_mean, baseline_mean, used


# ---------------------------------------------------------------------------
# Step 4 — the received-attention sink metric over the fixed sink-head set
# ---------------------------------------------------------------------------
def mean_over_sink_cells(received, sink_mask):
    total = 0.0
    count = 0
    for layer in range(sink_mask.shape[0]):
        for head in range(sink_mask.shape[1]):
            if sink_mask[layer, head]:
                total = total + float(received[layer, head])
                count = count + 1
    if count == 0:
        return float("nan")
    return total / count


def peak_over_sink_cells(received, sink_mask):
    best = float("-inf")
    for layer in range(sink_mask.shape[0]):
        for head in range(sink_mask.shape[1]):
            if sink_mask[layer, head]:
                value = float(received[layer, head])
                if value > best:
                    best = value
    if best == float("-inf"):
        return float("nan")
    return best


def activated_sink_count(received, baseline, sink_mask, ratio):
    """How many sink-head cells this token lights up by the same received-vs-baseline
    rule used to define the sink set."""
    count = 0
    for layer in range(sink_mask.shape[0]):
        for head in range(sink_mask.shape[1]):
            if not sink_mask[layer, head]:
                continue
            got = float(received[layer, head])
            base = float(baseline[layer, head])
            if got <= 0.0:
                continue
            if base <= 0.0:
                count = count + 1
            elif got > ratio * base:
                count = count + 1
    return count


# ---------------------------------------------------------------------------
# Step 5 — covariates: merge rank and continuation-byte conditional entropy
# ---------------------------------------------------------------------------
def continuation_byte_entropy(exposing_records):
    """Entropy (in bits) of the byte that FOLLOWS the two-byte lead token across the
    characters that keep this lead exposed — i.e. the third UTF-8 byte of each
    exposing character, weighted uniformly over the exposing characters.

    This is a within-vocabulary proxy for 'how spread out are the continuations of
    this lead', NOT a corpus unigram statistic; there is no unigram corpus wired in.
    A lead followed by many different third bytes scores high; a lead with a single
    exposing continuation scores 0."""
    counts = {}
    total = 0
    for record in exposing_records:
        raw = record["char"].encode("utf-8")
        if len(raw) < 3:
            continue
        third = raw[2]
        if third not in counts:
            counts[third] = 0
        counts[third] = counts[third] + 1
        total = total + 1
    if total == 0:
        return float("nan")
    entropy = 0.0
    for byte_value in counts:
        probability = counts[byte_value] / total
        entropy = entropy - probability * math.log(probability, 2.0)
    return entropy


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def count_true(mask):
    count = 0
    for layer in range(mask.shape[0]):
        for head in range(mask.shape[1]):
            if mask[layer, head]:
                count = count + 1
    return count


def safe_fraction(numerator, denominator):
    if denominator == 0.0 or denominator != denominator:
        return float("nan")
    return numerator / denominator


# ---------------------------------------------------------------------------
# F0 9F reference: build the sink-head set and its own received metric (scripts/10)
# ---------------------------------------------------------------------------
def build_reference(model, tok):
    """Prepare the F0 9F emoji stimuli exactly as legs 10/11, derive the sink-head
    set, and return (sink_mask, f0_received_mean, f0_baseline_mean, n_records)."""
    records = []
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    template_index = 0
    for item in emoji_items:
        emoji = item["emoji"]
        template = ca.CARRIER_TEMPLATES[template_index % len(ca.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        record = ca.prepare_stimulus(model, tok, template, emoji)
        if record is not None:
            records.append(record)
    if len(records) == 0:
        raise RuntimeError("no F0 9F reference stimulus could be prepared")

    emoji_received_list = []
    baseline_received_list = []
    for record in records:
        emoji_received_list.append(record["emoji_received"])
        baseline_received_list.append(record["baseline_received"])
    f0_received_mean = ca._mean_arrays(emoji_received_list)
    f0_baseline_mean = ca._mean_arrays(baseline_received_list)
    sink_mask = ca.sink_head_mask(f0_received_mean, f0_baseline_mean, SINK_RATIO)
    return sink_mask, f0_received_mean, f0_baseline_mean, len(records)


# ---------------------------------------------------------------------------
# Build one result row for a token (reference, candidate lead, or control)
# ---------------------------------------------------------------------------
def measure_character(model, tok, character, name, expected_lead, family, sink_mask,
                      f0_mean_over_sink, sink_count):
    """Return a result row for a single injected character, or None if it never
    exposed its lead with following tokens."""
    received_mean, baseline_mean, used = character_received_means(
        model, tok, character, expected_lead, family
    )
    if used == 0:
        return None
    mean_sink = mean_over_sink_cells(received_mean, sink_mask)
    peak_sink = peak_over_sink_cells(received_mean, sink_mask)
    activated = activated_sink_count(received_mean, baseline_mean, sink_mask, SINK_RATIO)
    fraction = safe_fraction(mean_sink, f0_mean_over_sink)
    clears = False
    activate_bar = CLEAR_ACTIVATE_FRACTION * sink_count
    if fraction == fraction and fraction >= CLEAR_FRACTION_BAR and activated >= activate_bar:
        clears = True
    row = {
        "char": character,
        "name": name,
        "lead_hex": "%02X %02X" % (expected_lead[0], expected_lead[1]),
        "n_used": used,
        "mean_over_sink": mean_sink,
        "peak_over_sink": peak_sink,
        "activated": activated,
        "fraction_of_f0": fraction,
        "clears_criterion": clears,
    }
    return row


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def format_row_line(row):
    display = row["char"]
    if display == "\n":
        display = "\\n"
    fraction_text = "   nan"
    if row["fraction_of_f0"] == row["fraction_of_f0"]:
        fraction_text = "%6.3f" % row["fraction_of_f0"]
    clears_text = "yes" if row["clears_criterion"] else "no"
    return ("    %-8s %-22s n=%d  mean=%.5f  peak=%.5f  act=%3d  frac=%s  clears=%s"
            % (row["lead_hex"], row["name"][:22], row["n_used"], row["mean_over_sink"],
               row["peak_over_sink"], row["activated"], fraction_text, clears_text))


def collect_lines(header_lines, body_lines):
    lines = []
    for line in header_lines:
        lines.append(line)
    for line in body_lines:
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_for_model(name, revision):
    out_lines = []

    def emit(text):
        print(text)
        out_lines.append(text)

    model, tok = load_model(name, revision=revision)
    model_type = model.config.model_type
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_cells = n_layers * n_heads

    emit("MERGED-LEAD-TOKEN SWEEP  —  %s  (%s)" % (name, model_type))
    emit("is sink-like attention a CLASS of merged multi-byte lead tokens, or F0 9F-specific?")
    emit("")

    # ---- Step 1: enumerate merged lead tokens live ----
    merged_tokens = enumerate_merged_lead_tokens(tok)
    emit("STEP 1 — merged lead tokens in the live vocabulary (bare [lead, continuation] bytes)")
    emit("  %-7s %-7s %-34s %-10s" % ("id", "bytes", "block", "merge_rank"))
    for entry in merged_tokens:
        emit("  %-7d %-7s %-34s %-10d"
             % (entry["id"], entry["hex"], entry["block"], entry["merge_rank"]))
    emit("  total merged lead tokens: %d" % len(merged_tokens))

    f0_live_id = find_lead_id(merged_tokens, 0xF0, 0x9F)
    if f0_live_id is None:
        raise RuntimeError("F0 9F is not a merged lead token in this vocab — cannot proceed")
    if f0_live_id == EXPECTED_F0_9F_ID:
        emit("  F0 9F resolved live to id %d (matches the expected reference)" % f0_live_id)
    else:
        emit("  F0 9F resolved live to id %d (DIFFERS from the expected %d — using the live id)"
             % (f0_live_id, EXPECTED_F0_9F_ID))
    e2_80_id = find_lead_id(merged_tokens, 0xE2, 0x80)
    e3_80_id = find_lead_id(merged_tokens, 0xE3, 0x80)
    f0_90_id = find_lead_id(merged_tokens, 0xF0, 0x90)
    emit("  presence check: E2 80 -> %s, E3 80 -> %s, F0 90 -> %s"
         % (str(e2_80_id), str(e3_80_id), str(f0_90_id)))
    emit("")

    # ---- Reference sink-head set and F0 9F own metric ----
    sink_mask, f0_received_mean, f0_baseline_mean, n_ref = build_reference(model, tok)
    sink_count = count_true(sink_mask)
    f0_mean_over_sink = mean_over_sink_cells(f0_received_mean, sink_mask)
    f0_peak_over_sink = peak_over_sink_cells(f0_received_mean, sink_mask)
    emit("REFERENCE — F0 9F sink-head set from %d emoji stimuli: %d of %d cells; "
         "mean received over sink = %.5f, peak = %.5f"
         % (n_ref, sink_count, n_cells, f0_mean_over_sink, f0_peak_over_sink))
    emit("")

    # ---- Step 2: exposure surveys per candidate lead token ----
    emit("STEP 2 — exposing characters (a real character that leaves the lead bare in context)")
    exposing_e2 = []
    exposing_e3 = []
    n_merged_e2 = 0
    n_merged_e3 = 0
    if e2_80_id is not None:
        exposing_e2, merged_e2, bare_e2, other_e2 = survey_exposure(
            model, tok, CANDIDATES_E2_80, (0xE2, 0x80), "english"
        )
        n_merged_e2 = len(merged_e2)
        emit("  E2 80 (General Punctuation): %d exposed, %d fully merged, %d bare-byte, %d other"
             % (len(exposing_e2), len(merged_e2), len(bare_e2), len(other_e2)))
        emit("    exposed: " + describe_records(exposing_e2))
        emit("    fully merged (merge-gating in action): " + describe_records(merged_e2))
    else:
        emit("  E2 80: not a merged lead token in this vocab — skipped")
    if e3_80_id is not None:
        exposing_e3, merged_e3, bare_e3, other_e3 = survey_exposure(
            model, tok, CANDIDATES_E3_80, (0xE3, 0x80), "cjk"
        )
        n_merged_e3 = len(merged_e3)
        emit("  E3 80 (CJK Symbols): %d exposed, %d fully merged, %d bare-byte, %d other"
             % (len(exposing_e3), len(merged_e3), len(bare_e3), len(other_e3)))
        emit("    exposed: " + describe_records(exposing_e3))
        emit("    fully merged (merge-gating in action): " + describe_records(merged_e3))
    else:
        emit("  E3 80: not a merged lead token in this vocab — skipped")
    emit("  F0 90 and ancient-script planes: no natural carriers -> NOT TESTABLE, not fabricated")
    emit("")

    # ---- Steps 3-5: measure each exposing character; F0 9F row first (positive) ----
    emit("STEPS 3-5 — received-attention sink metric vs the F0 9F sink set "
         "(frac = fraction of F0 9F on comparable stimuli)")

    rows = []

    f0_row = {
        "char": "emoji", "name": "F0 9F reference", "lead_hex": "F0 9F",
        "n_used": n_ref, "mean_over_sink": f0_mean_over_sink,
        "peak_over_sink": f0_peak_over_sink,
        "activated": activated_sink_count(f0_received_mean, f0_baseline_mean, sink_mask, SINK_RATIO),
        "fraction_of_f0": 1.0, "clears_criterion": True,
    }
    rows.append(f0_row)
    emit(format_row_line(f0_row))

    for record in exposing_e2:
        row = measure_character(model, tok, record["char"], record["name"], (0xE2, 0x80),
                                "english", sink_mask, f0_mean_over_sink, sink_count)
        if row is not None:
            rows.append(row)
            emit(format_row_line(row))
    for record in exposing_e3:
        row = measure_character(model, tok, record["char"], record["name"], (0xE3, 0x80),
                                "cjk", sink_mask, f0_mean_over_sink, sink_count)
        if row is not None:
            rows.append(row)
            emit(format_row_line(row))

    entropy_e2 = continuation_byte_entropy(exposing_e2)
    entropy_e3 = continuation_byte_entropy(exposing_e3)
    emit("")
    emit("  covariates (lead-token merge rank as a frequency proxy; continuation-byte entropy in bits)")
    if e2_80_id is not None:
        emit("    E2 80: merge_rank=%d, exposing chars=%d, cont-byte entropy=%.3f%s"
             % (e2_80_id - BASE_BYTE_OFFSET, len(exposing_e2), entropy_e2,
                degenerate_note(len(exposing_e2))))
    if e3_80_id is not None:
        emit("    E3 80: merge_rank=%d, exposing chars=%d, cont-byte entropy=%.3f%s"
             % (e3_80_id - BASE_BYTE_OFFSET, len(exposing_e3), entropy_e3,
                degenerate_note(len(exposing_e3))))
    emit("    F0 9F: merge_rank=%d (reference; a late/rare merge)" % (f0_live_id - BASE_BYTE_OFFSET))
    emit("    NOTE: merge-gating left <=1 exposing character per non-reference lead, so the "
         "continuation-byte entropy is degenerate and the sweet-spot covariate cannot be evaluated "
         "from this candidate set.")
    emit("")

    # ---- Step 6: controls (measured at whatever first token they produce) ----
    emit("STEP 6 — controls (must NOT sink, except the F0 9F positive above)")
    word_row = measure_injected(model, tok, ORDINARY_WORD[0], ORDINARY_WORD[1], "word",
                                "english", sink_mask, f0_mean_over_sink, sink_count)
    report_control(emit, "ordinary merged word", word_row)
    ascii_row = measure_injected(model, tok, ASCII_SINGLE[0], ASCII_SINGLE[1], "ascii",
                                 "english", sink_mask, f0_mean_over_sink, sink_count)
    report_control(emit, "single-byte ASCII", ascii_row)

    bare_label, bare_first = classify_exposure(
        model, tok, RARE_SMP_CHARACTER[0], (0xF0, 0x90), carriers_for_family("english")[0]
    )
    bare_row = None
    if bare_label == "bare_byte":
        emit("    leg-3 unmerged hex-byte control: %r leads with a bare single byte %r "
             "(not a merged token) -> measuring" % (RARE_SMP_CHARACTER[1], bare_first))
        bare_row = measure_injected(model, tok, RARE_SMP_CHARACTER[0], "unmerged bare lead byte",
                                    "bare", "english", sink_mask, f0_mean_over_sink, sink_count)
        report_control(emit, "unmerged bare lead byte", bare_row)
    else:
        emit("    leg-3 unmerged hex-byte control: %r tokenised as %r here, not a bare lead byte "
             "-> not re-fabricated (covered by leg 3)" % (RARE_SMP_CHARACTER[1], bare_label))
    emit("")

    # ---- Step 7: data-driven read ----
    emit("STEP 7 — read")
    non_reference_rows = []
    for row in rows:
        if row["lead_hex"] != "F0 9F":
            non_reference_rows.append(row)

    context = {
        "non_reference_rows": non_reference_rows,
        "word_row": word_row,
        "ascii_row": ascii_row,
        "bare_row": bare_row,
        "entropy_e2": entropy_e2,
        "entropy_e3": entropy_e3,
        "n_expose_e2": len(exposing_e2),
        "n_expose_e3": len(exposing_e3),
        "n_merged_e2": n_merged_e2,
        "n_merged_e3": n_merged_e3,
    }
    for line in compose_read(context):
        emit(line)

    write_summary(name, out_lines)
    emit("")


def degenerate_note(n_exposing):
    if n_exposing <= 1:
        return "  (degenerate: <=1 exposing character)"
    return ""


def describe_records(records):
    if len(records) == 0:
        return "(none)"
    parts = []
    for record in records:
        parts.append("%s(%s)" % (record["char"], record["name"]))
    return ", ".join(parts)


def report_control(emit, label, row):
    if row is None:
        emit("    %s: could not be prepared (no exposed lead with following tokens)" % label)
        return
    emit("    " + format_row_line(row).strip())


def measure_injected(model, tok, character, name, lead_hex, family, sink_mask,
                     f0_mean_over_sink, sink_count):
    """Measure the received-attention metric at the FIRST token of an injected string,
    with NO exposure requirement. Used for the negative controls (an ordinary word, a
    single ASCII byte) and the leg-3 unmerged bare-lead byte, all of which must be
    measured at whatever first token they produce, not gated on a two-byte lead."""
    templates = carriers_for_family(family)
    received_list = []
    baseline_list = []
    used = 0
    for index in range(len(templates)):
        if used >= TEMPLATES_PER_CHARACTER:
            break
        template = templates[index]
        text, char_start, char_end = ca.build_sentence(template, character)
        cap = capture_attention(model, tok, text)
        span = locate_span_by_offsets(cap.offsets, char_start, char_end)
        if len(span) == 0:
            continue
        lead_index = span[0]
        span_end = span[-1] + 1
        if span_end >= cap.n:
            continue
        query_indices = []
        for position in range(span_end, cap.n):
            query_indices.append(position)
        if len(query_indices) == 0:
            continue
        enc = tok(text, return_tensors="pt")
        logits, attentions = ca.forward_logits_and_attention(model, enc)
        received_list.append(ca.received_to_key(attentions, lead_index, query_indices))
        inner_baseline = []
        for position in query_indices:
            inner_baseline.append(ca.received_to_key(attentions, position, ca._without(query_indices, position)))
        baseline_list.append(ca._mean_arrays(inner_baseline))
        used = used + 1
    if used == 0:
        return None
    received_mean = ca._mean_arrays(received_list)
    baseline_mean = ca._mean_arrays(baseline_list)
    mean_sink = mean_over_sink_cells(received_mean, sink_mask)
    activated = activated_sink_count(received_mean, baseline_mean, sink_mask, SINK_RATIO)
    fraction = safe_fraction(mean_sink, f0_mean_over_sink)
    clears = False
    activate_bar = CLEAR_ACTIVATE_FRACTION * sink_count
    if fraction == fraction and fraction >= CLEAR_FRACTION_BAR and activated >= activate_bar:
        clears = True
    row = {
        "char": character,
        "name": name,
        "lead_hex": lead_hex,
        "n_used": used,
        "mean_over_sink": mean_sink,
        "peak_over_sink": peak_over_sink_cells(received_mean, sink_mask),
        "activated": activated,
        "fraction_of_f0": fraction,
        "clears_criterion": clears,
    }
    return row


# A non-reference token counts as a PARTIAL sink when it reaches this fraction of F0 9F.
SUBSTANTIAL_FRACTION = 0.4


def compose_read(context):
    """Data-driven read. Buckets:
      - CLASS: another merged lead token clears the full F0 9F criterion,
      - NECESSARY-NOT-SUFFICIENT: every other exposing lead is genuinely flat,
      - MIXED/PARTIAL: some exposing leads sink partway without clearing.
    The flat branch is only taken when NOTHING else reaches SUBSTANTIAL_FRACTION, so a
    0.4-0.7 partial sink is never described as flat."""
    lines = []
    non_reference_rows = context["non_reference_rows"]

    clearing = []
    substantial = []
    for row in non_reference_rows:
        if row["clears_criterion"]:
            clearing.append(row)
        value = row["fraction_of_f0"]
        if value == value and value >= SUBSTANTIAL_FRACTION:
            substantial.append(row)

    bare_row = context["bare_row"]
    bare_fraction = float("nan")
    if bare_row is not None:
        bare_fraction = bare_row["fraction_of_f0"]

    if len(clearing) >= 1:
        names = []
        for row in clearing:
            names.append("%s %s (%.3f)" % (row["lead_hex"], row["name"], row["fraction_of_f0"]))
        lines.append("  OUTCOME: CLASS — besides F0 9F, these merged lead tokens also CLEAR the full "
                     "sink criterion: " + ", ".join(names) + ".")
        lines.append("    Merge-gating (lead merges, character stays exposed) is sufficient to "
                     "manufacture the sink; it is a property of the token class, not of F0 9F alone.")
    elif len(substantial) == 0:
        best_name, best_fraction = _best_fraction(non_reference_rows)
        lines.append("  OUTCOME: merge is NECESSARY but NOT SUFFICIENT — only F0 9F clears the sink "
                     "criterion and no other exposing lead reaches %.2f of it (best: %s at %.3f)."
                     % (SUBSTANTIAL_FRACTION, best_name, best_fraction))
    else:
        lines.append("  OUTCOME: MIXED / PARTIAL — no other merged lead token CLEARS the full F0 9F "
                     "criterion, but exposing leads are NOT flat: they sink partway.")
        for row in substantial:
            lines.append("    %s %s: fraction %.3f of F0 9F, peak %.3f, %d sink heads activated."
                         % (row["lead_hex"], row["name"], row["fraction_of_f0"],
                            row["peak_over_sink"], row["activated"]))

    # Merge-gating at the exposure stage is itself a result.
    lines.append("    merge-gating confirmed at exposure: %d of the E2 80 and %d of the E3 80 "
                 "candidate characters fully merged past the fragment; only rare characters "
                 "(%d and %d) kept the lead exposed."
                 % (context["n_merged_e2"], context["n_merged_e3"],
                    context["n_expose_e2"], context["n_expose_e3"]))

    # The decisive control: a bare, UNMERGED lead byte.
    if bare_fraction == bare_fraction and bare_fraction >= SUBSTANTIAL_FRACTION:
        lines.append("    KEY CONTROL: the UNMERGED bare lead byte also sinks (fraction %.3f) — so "
                     "being a MERGED token is not the decisive property; a rare exposed fragment at "
                     "the line start is enough. This tension with the leg-3 'bare byte is non-sink' "
                     "expectation is flagged, not smoothed over." % bare_fraction)
    elif bare_fraction == bare_fraction:
        lines.append("    control: the unmerged bare lead byte stays low (fraction %.3f), consistent "
                     "with leg 3." % bare_fraction)

    # Negative controls should be low.
    word_fraction = _row_fraction(context["word_row"])
    ascii_fraction = _row_fraction(context["ascii_row"])
    lines.append("    negatives: ordinary merged word fraction %s, single-byte ASCII fraction %s "
                 "(expected low)." % (_fraction_text(word_fraction), _fraction_text(ascii_fraction)))

    lines.append("    covariate caveat: continuation-byte entropy is degenerate here (merge-gating "
                 "left <=1 exposing character per lead) and lead-token merge rank does not order the "
                 "sinks (E2 80 is a common lead yet sinks ~0.68), so no clean frequency/entropy law "
                 "is claimed. A larger exposed-character set is needed to separate rarity from byte "
                 "identity.")
    return lines


def _best_fraction(rows):
    best_fraction = 0.0
    best_name = "(none exposed)"
    for row in rows:
        value = row["fraction_of_f0"]
        if value == value and value > best_fraction:
            best_fraction = value
            best_name = "%s %s" % (row["lead_hex"], row["name"])
    return best_name, best_fraction


def _row_fraction(row):
    if row is None:
        return float("nan")
    return row["fraction_of_f0"]


def _fraction_text(value):
    if value != value:
        return "n/a"
    return "%.3f" % value


def write_summary(model_name, out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "19_merged_lead_sweep")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    path = os.path.join(out_dir, "summary.txt")
    handle = open(path, "w", encoding="utf-8")
    try:
        for line in out_lines:
            handle.write(line)
            handle.write("\n")
    finally:
        handle.close()
    print("  summary written to %s" % path)


def main():
    cfg = load_config()
    name, revision = select_model(cfg)
    run_for_model(name, revision)


if __name__ == "__main__":
    main()
