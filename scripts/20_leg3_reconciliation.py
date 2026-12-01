"""Leg: leg-3 reconciliation — why does a bare F0 byte sink in script 19 but the
leg-3 "byte fragment" control did not?

    python scripts/20_leg3_reconciliation.py          # primary model (Pythia-410m)

Script 19 found that an UNMERGED bare 0xF0 byte sinks (~0.66 of F0 9F, 67 sink
heads), which sits uneasily with leg 3's report that a byte / hex-fragment control
does not sink. Two scenarios could explain the clash:

  S1  leg-3's negative control was never a real raw-byte fragment — it was ASCII
      characters spelling hex ("e2b1c4f0") — so EXPOSURE, not merge-hood, is the gate.
  S2  script 19's bare-F0 sank for a POSITION reason (it sat earlier / nearer the
      start than the mid-sentence F0 9F), so it is a position artifact, not a refuter
      of a merge requirement.

Part A inspects both constructions and prints what leg-3's control actually was and
where each token sits. Part B is the decider: a single fixed mid-sentence slot, six
injected conditions, everything else held constant, each scored against F0 9F. Part C
reads the scenario off the numbers.

ADDITIVE ONLY. It reuses, without modifying:
  - script 19's bare-byte construction, the received-attention sink metric, the
    sink-head set and the F0 9F reference        (scripts/19, and scripts/10 beneath it)
  - leg-3's stimulus config, token->bytes, byte-fragment test   (scripts/06, c2.tokaudit)
Nothing in src/eas, the probe module, or scripts 04-19 is changed; helpers live here.

Model: Pythia-410m.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config, select_model

from eas import capture_attention, load_model
from eas.span import locate_span_by_offsets

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_script(filename, name):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Script 19 carries measure_injected, build_reference, the sink metric and the F0 9F
# reference; script 10 (ca) sits beneath it with the carriers and token_bytes.
s19 = _load_script("19_merged_lead_sweep.py", "merged_lead_sweep")
ca = s19.ca


# ---------------------------------------------------------------------------
# Token-kind classifier (pure, so it is unit-testable without a tokenizer)
# ---------------------------------------------------------------------------
def classify_token_kind(raw_bytes, decoded):
    """Label a token as a single-byte BYTE-FALLBACK or an ordinary text token.

    A byte-fallback token is one raw byte that does not stand as a character on its
    own: either it decodes to the Unicode replacement character, or it is a high byte
    (>= 0x80) that only has meaning as part of a multi-byte sequence. An ASCII letter
    or digit token (e.g. 'e', '2', 'f0') decodes cleanly and is ordinary text."""
    if len(raw_bytes) == 1:
        if "�" in decoded:
            return "byte_fallback"
        if raw_bytes[0] >= 0x80:
            return "byte_fallback"
    return "text"


def token_kind(tok, token_id):
    raw = ca.token_bytes(tok, token_id)
    decoded = tok.decode([token_id])
    return classify_token_kind(raw, decoded)


def hex_of(raw_bytes):
    parts = []
    for value in raw_bytes:
        parts.append("%02X" % value)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Light injection inspection (capture only, no forward pass)
# ---------------------------------------------------------------------------
def inspect_injection(model, tok, template, inject_string):
    """Capture one filled template and report the injected span: its token ids, raw
    bytes, the lead token's position and bytes, and the per-token kinds."""
    text, char_start, char_end = ca.build_sentence(template, inject_string)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return None
    lead_index = span[0]
    span_ids = []
    span_kinds = []
    for index in span:
        token_id = cap.input_ids[index]
        span_ids.append(token_id)
        span_kinds.append(token_kind(tok, token_id))
    lead_bytes = ca.token_bytes(tok, cap.input_ids[lead_index])
    record = {
        "text": text,
        "lead_index": lead_index,
        "span_ids": span_ids,
        "span_kinds": span_kinds,
        "lead_bytes": lead_bytes,
        "lead_id": cap.input_ids[lead_index],
        "n_tokens_total": cap.n,
    }
    return record


# ---------------------------------------------------------------------------
# Part A — inspect leg-3's control and script 19's constructions
# ---------------------------------------------------------------------------
def part_a_leg3_controls(emit, model, tok):
    emit("PART A.1 — leg-3 negative controls (config/emoji_stimuli.yaml group R_reference)")
    groups = ca.bs06.load_stimuli()["groups"]
    reference = groups.get("R_reference", {})
    items = reference.get("items", [])
    real_fragment_count = 0
    ascii_text_count = 0
    for item in items:
        text_value = item.get("text", "")
        kind_label = item.get("kind", "?")
        raw = text_value.encode("utf-8")
        enc = tok(text_value, return_tensors=None, add_special_tokens=False)
        token_ids = enc["input_ids"]
        kinds = []
        any_fallback = False
        for token_id in token_ids:
            this_kind = token_kind(tok, token_id)
            kinds.append(this_kind)
            if this_kind == "byte_fallback":
                any_fallback = True
        verdict = "REAL raw byte fragment" if any_fallback else "ASCII characters (text), not a raw fragment"
        if any_fallback:
            real_fragment_count = real_fragment_count + 1
        else:
            ascii_text_count = ascii_text_count + 1
        emit("  item %-10r kind=%-12s bytes=[%s]" % (text_value, kind_label, hex_of(raw)))
        emit("    token ids=%s kinds=%s" % (str(token_ids), str(kinds)))
        emit("    -> %s" % verdict)
    emit("  SUMMARY A.1: %d real-fragment control(s), %d ASCII-text control(s)"
         % (real_fragment_count, ascii_text_count))
    emit("")
    return real_fragment_count, ascii_text_count


def part_a_positions(emit, model, tok):
    emit("PART A.2 — script 19 bare-unmerged-F0 stimuli (position and token identity)")
    bare_char = s19.RARE_SMP_CHARACTER[0]
    bare_positions = []
    template_index = 0
    for template in ca.CARRIER_TEMPLATES:
        record = inspect_injection(model, tok, template, bare_char)
        template_index = template_index + 1
        if record is None:
            continue
        is_bare_f0 = record["lead_bytes"] == b"\xf0" and record["lead_id"] != 14931
        bare_positions.append(record["lead_index"])
        emit("  carrier %d: bytes=[%s] span_ids=%s lead_pos=%d lead_bytes=%s id=%d bare_F0=%s"
             % (template_index, hex_of(bare_char.encode("utf-8")), str(record["span_ids"]),
                record["lead_index"], hex_of(record["lead_bytes"]), record["lead_id"],
                str(is_bare_f0)))
    emit("")

    emit("PART A.3 — script 19 F0 9F emoji stimuli (position of the F0 9F lead token)")
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    f0_positions = []
    template_index = 0
    for item in emoji_items:
        template = ca.CARRIER_TEMPLATES[template_index % len(ca.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        record = inspect_injection(model, tok, template, item["emoji"])
        if record is None:
            continue
        f0_positions.append(record["lead_index"])
    emit("  F0 9F lead positions: %s" % str(f0_positions))
    emit("")

    emit("PART A.4 — position comparison (bare-F0 vs F0 9F in script 19)")
    bare_mean = mean_of_ints(bare_positions)
    f0_mean = mean_of_ints(f0_positions)
    emit("  bare-F0 positions: %s (mean %.1f)" % (str(bare_positions), bare_mean))
    emit("  F0 9F  positions: %s (mean %.1f)" % (str(f0_positions), f0_mean))
    difference = bare_mean - f0_mean
    if abs(difference) <= 1.5:
        emit("  -> positions are MATCHED (mean difference %.1f token); script 19 did not place "
             "bare-F0 systematically earlier." % difference)
        matched = True
    else:
        emit("  -> positions DIFFER by %.1f tokens; bare-F0 sits %s, a possible position confound."
             % (difference, "earlier" if difference < 0 else "later"))
        matched = False
    emit("")
    return matched, bare_mean, f0_mean


def mean_of_ints(values):
    if len(values) == 0:
        return float("nan")
    total = 0
    for value in values:
        total = total + value
    return total / len(values)


# ---------------------------------------------------------------------------
# Part B — the position-matched re-test (one fixed slot, six conditions)
# ---------------------------------------------------------------------------
# Each condition: (name, injected string, note). The slot and everything else is held
# identical; only the injected string changes.
def part_b_conditions():
    conditions = []
    conditions.append(("1 F0 9F merged emoji", "\U0001F600", "positive reference"))
    conditions.append(("2 bare raw 0xF0", s19.RARE_SMP_CHARACTER[0], "script 19 construction"))
    conditions.append(("3 leg-3 control verbatim", "e2b1c4f0", "whatever Part A found it to be"))
    conditions.append(("4 ASCII text 'F0'", "F0", "explicit ASCII-hex condition"))
    conditions.append(("5 other raw fragment", "‰", "E2 80 per-mille lead cross-check"))
    conditions.append(("6 ordinary word", "paper", "negative"))
    return conditions


def part_b_lead_position(model, tok, template, inject_string):
    record = inspect_injection(model, tok, template, inject_string)
    if record is None:
        return None, None
    return record["lead_index"], record["lead_bytes"]


def run_part_b(emit, model, tok, sink_mask, f0_mean_over_sink, sink_count):
    emit("PART B — position-matched re-test (one fixed slot, all else held constant)")
    fixed_template = ca.CARRIER_TEMPLATES[0]
    conditions = part_b_conditions()

    rows = []
    for name, inject_string, note in conditions:
        lead_position, lead_bytes = part_b_lead_position(model, tok, fixed_template, inject_string)
        row = s19.measure_injected(model, tok, inject_string, name, "cond", "english",
                                   sink_mask, f0_mean_over_sink, sink_count)
        entry = {
            "name": name,
            "note": note,
            "inject": inject_string,
            "lead_position": lead_position,
            "lead_bytes": lead_bytes,
            "row": row,
        }
        rows.append(entry)

    emit("  fixed slot is the second-line start of carrier 1; lead position is identical across")
    emit("  conditions by construction (same prefix). per-condition metric vs F0 9F:")
    emit("    %-26s %-10s %-9s %-7s %-7s %s" % ("condition", "lead_pos", "lead", "frac", "act", "note"))
    for entry in rows:
        row = entry["row"]
        position_text = "n/a"
        if entry["lead_position"] is not None:
            position_text = str(entry["lead_position"])
        lead_text = "n/a"
        if entry["lead_bytes"] is not None:
            lead_text = hex_of(entry["lead_bytes"])
        if row is None:
            emit("    %-26s %-10s %-9s %-7s %-7s %s"
                 % (entry["name"], position_text, lead_text, "UNAVAIL", "-", entry["note"]))
        else:
            frac_text = "nan"
            if row["fraction_of_f0"] == row["fraction_of_f0"]:
                frac_text = "%.3f" % row["fraction_of_f0"]
            emit("    %-26s %-10s %-9s %-7s %-7d %s"
                 % (entry["name"], position_text, lead_text, frac_text, row["activated"], entry["note"]))
    emit("")
    return rows


# ---------------------------------------------------------------------------
# Part C — data-driven scenario read
# ---------------------------------------------------------------------------
SINK_FRACTION_BAR = 0.5
FLAT_FRACTION_BAR = 0.3


def fraction_by_prefix(rows, prefix):
    for entry in rows:
        if entry["name"].startswith(prefix):
            row = entry["row"]
            if row is None:
                return float("nan")
            return row["fraction_of_f0"]
    return float("nan")


def leg3_was_ascii(real_fragment_count, ascii_text_count):
    if ascii_text_count >= 1 and real_fragment_count == 0:
        return True
    return False


def run_part_c(emit, rows, real_fragment_count, ascii_text_count, positions_matched):
    emit("PART C — read")
    bare_fraction = fraction_by_prefix(rows, "2 ")
    leg3_fraction = fraction_by_prefix(rows, "3 ")
    ascii_fraction = fraction_by_prefix(rows, "4 ")
    other_fraction = fraction_by_prefix(rows, "5 ")
    word_fraction = fraction_by_prefix(rows, "6 ")

    bare_sinks = bare_fraction == bare_fraction and bare_fraction >= SINK_FRACTION_BAR
    bare_flat = bare_fraction == bare_fraction and bare_fraction < FLAT_FRACTION_BAR
    ascii_sinks = ascii_fraction == ascii_fraction and ascii_fraction >= SINK_FRACTION_BAR
    leg3_is_ascii = leg3_was_ascii(real_fragment_count, ascii_text_count)

    emit("  bare raw 0xF0 fraction = %s; ASCII-hex 'F0' fraction = %s; leg-3 control fraction = %s"
         % (_ftext(bare_fraction), _ftext(ascii_fraction), _ftext(leg3_fraction)))
    emit("  other raw fragment (per-mille) = %s; ordinary word = %s"
         % (_ftext(other_fraction), _ftext(word_fraction)))

    if bare_sinks and not ascii_sinks and leg3_is_ascii:
        emit("  SCENARIO S1 — EXPOSURE-GATED, NOT MERGE-GATED. Position-matched mid-sentence, the")
        emit("    bare raw 0xF0 byte still sinks (%s) while ASCII-hex 'F0' does not (%s), and Part A"
             % (_ftext(bare_fraction), _ftext(ascii_fraction)))
        emit("    showed leg-3's control was ASCII text ('e2b1c4f0'), never a raw fragment. leg-3's")
        emit("    'merge necessary' claim never held: merging only decides whether a fragment is")
        emit("    EXPOSED as a raw byte-token; an exposed raw byte sinks whether or not it was merged.")
    elif bare_flat:
        emit("  SCENARIO S2 — POSITION ARTIFACT. Once the bare raw 0xF0 byte is placed at the same")
        emit("    mid-sentence slot as F0 9F it no longer sinks (%s), so script 19's bare-F0 result"
             % _ftext(bare_fraction))
        emit("    was driven by position, not by the byte. A merge requirement may still stand; the")
        emit("    bad bare-byte control should be stripped from the story.")
    elif real_fragment_count >= 1 and not bare_flat:
        emit("  SCENARIO OTHER — leg-3's control included a REAL raw fragment that still did not sink,")
        emit("    while the position-matched bare 0xF0 does (%s). The two differ on something beyond"
             % _ftext(bare_fraction))
        emit("    exposure; the remaining live differences (which byte, which neighbours, which")
        emit("    position) are printed in Parts A and B above. No tidy scenario is forced.")
    else:
        emit("  SCENARIO MIXED — the numbers do not fall cleanly into S1 or S2. Reported as-is:")
        emit("    bare raw 0xF0 = %s, ASCII-hex = %s, leg-3 control ASCII = %s, positions matched = %s."
             % (_ftext(bare_fraction), _ftext(ascii_fraction), str(leg3_is_ascii), str(positions_matched)))
        emit("    See the Part A/B tables; no single-sentence law is claimed.")
    emit("")


def _ftext(value):
    if value != value:
        return "n/a"
    return "%.3f" % value


# ---------------------------------------------------------------------------
# Output capture + driver
# ---------------------------------------------------------------------------
def write_summary(out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "20_leg3_reconciliation")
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


def run_for_model(name, revision):
    out_lines = []

    def emit(text):
        print(text)
        out_lines.append(text)

    model, tok = load_model(name, revision=revision)
    model_type = model.config.model_type
    emit("LEG-3 RECONCILIATION  —  %s  (%s)" % (name, model_type))
    emit("why does a bare F0 byte sink in script 19 but leg-3's 'byte fragment' control did not?")
    emit("")

    real_fragment_count, ascii_text_count = part_a_leg3_controls(emit, model, tok)
    positions_matched, bare_mean, f0_mean = part_a_positions(emit, model, tok)

    sink_mask, f0_received_mean, f0_baseline_mean, n_ref = s19.build_reference(model, tok)
    sink_count = s19.count_true(sink_mask)
    f0_mean_over_sink = s19.mean_over_sink_cells(f0_received_mean, sink_mask)
    emit("REFERENCE — F0 9F sink-head set: %d cells; mean received over sink = %.5f (from %d stimuli)"
         % (sink_count, f0_mean_over_sink, n_ref))
    emit("")

    rows = run_part_b(emit, model, tok, sink_mask, f0_mean_over_sink, sink_count)
    run_part_c(emit, rows, real_fragment_count, ascii_text_count, positions_matched)

    write_summary(out_lines)
    emit("")


def main():
    cfg = load_config()
    name, revision = select_model(cfg)
    run_for_model(name, revision)


if __name__ == "__main__":
    main()
