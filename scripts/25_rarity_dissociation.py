"""Leg: rarity vs byte-structure — does a frequency-matched RARE COMPLETE token sink?

    python scripts/25_rarity_dissociation.py          # runs BOTH passes (Pythia, GPT-2)

Legs so far localised the sink to an EXPOSED raw byte-token (F0 9F and friends). Two
proximate mechanisms remain tangled:
  (A) BYTE-STRUCTURE — the sink attaches because the key is a raw multi-byte fragment,
  (B) RARITY        — the sink attaches because the key is a low-frequency outlier,
and every byte-token tested so far is BOTH (rare AND a byte fragment). Script 24's
check 3 even hinted rarity matters (a rare emoji lead out-sank a common quote lead).

The decisive cell is a RARE COMPLETE WORD — an ordinary whole-character token that is
low-frequency, FREQUENCY-MATCHED to the byte-token, placed at the SAME slot:
  - if it stays FLAT (like a common word) while the byte-token sinks -> BYTE-STRUCTURE,
  - if it SINKS too (like the byte-token) -> RARITY.

INDEPENDENCE. Two fully self-contained passes over a model argument. Each derives its OWN
sink/peak heads, its OWN complete-word frequency table, its OWN frequency-matched rare
word and common word, and its OWN slot — nothing is shared between the passes (no shared
word, frequency band, threshold or head set). The only cross-model step is an
observational side-by-side at the end that sets no shared threshold.

Pythia is the primary, POWERED pass (mean-over-sink metric). GPT-2 is a corroboration
pass read on its PEAK heads (script 24 showed GPT-2's mean metric is position-diluted,
so the mean is reported but the verdict is taken on the top sink heads).

ADDITIVE ONLY. Reuses, read-only: each model's sink-set derivation, exposure survey and
received metric (scripts 24/23/21/19/10). Nothing in src/eas, the probe module, or
scripts 04-24 is changed; helpers live here.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config

from eas import capture_attention, load_model
from eas.span import locate_span_by_offsets

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_script(filename, module_name):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Script 24 carries received_mean_over_carriers / scalar_over_sink / per_head_sink_contrast
# / mean_top_k_diff; beneath it are script 23 (GPT-2 basis), 21 (generic), 19, 10 (ca).
s24 = _load_script("24_gpt2_diagnostics.py", "gpt2_diagnostics")
s23 = s24.s23
s21 = s23.s21
s19 = s23.s19
ca = s23.ca


# ---------------------------------------------------------------------------
# Knobs (per-pass; never shared between models)
# ---------------------------------------------------------------------------
MIN_WORD_LEN = 4
HEADLINE_TEMPLATES = s19.TEMPLATES_PER_CHARACTER
# The byte-token must exceed the common word by at least this additive excess for the cell
# to be decidable (otherwise the byte-token did not sink and the test is inconclusive).
CLEAR_EXCESS_MEAN = 0.05
CLEAR_EXCESS_PEAK = 0.30
# The rare complete word's excess as a FRACTION of the byte-token's excess decides it:
#   below LOW  -> the rare word is flat  -> BYTE-STRUCTURE,
#   at/above HIGH -> the rare word sinks -> RARITY,
#   between    -> PARTIAL.
LOW_FRACTION = 0.33
HIGH_FRACTION = 0.66


# ---------------------------------------------------------------------------
# Pure verdict (unit-tested offline)
# ---------------------------------------------------------------------------
def classify_mechanism(byte_excess, rare_excess, clear_excess, low_fraction, high_fraction):
    """From the byte-token excess and the rare-complete-word excess (both over the common
    word, in the pass's chosen metric), return the proximate-mechanism verdict.

      "inconclusive"   -- the byte-token itself did not sink (excess below clear_excess),
      "byte_structure" -- the rare complete word is flat (fraction of byte excess < low),
      "rarity"         -- the rare complete word sinks too (fraction >= high),
      "partial"        -- in between.
    """
    if byte_excess != byte_excess or byte_excess < clear_excess:
        return "inconclusive"
    if rare_excess != rare_excess:
        return "inconclusive"
    fraction = rare_excess / byte_excess
    if fraction < low_fraction:
        return "byte_structure"
    if fraction >= high_fraction:
        return "rarity"
    return "partial"


def merge_rank(token_id):
    return token_id - s19.BASE_BYTE_OFFSET


# ---------------------------------------------------------------------------
# Complete-word enumeration + frequency-matched selection (per model, live)
# ---------------------------------------------------------------------------
def enumerate_complete_words(tok, min_len):
    """Every vocabulary token that is a clean, WORD-INITIAL, LOWERCASE complete word:
    decodes to a leading space followed by letters only, at least `min_len` of them. The
    leading space marks a word-initial (whole-word) token rather than a mid-word
    continuation piece; requiring lowercase removes the capitalization / proper-noun
    confound (capitalised and content words attract attention for reasons unrelated to
    frequency or byte-structure). Returns a list of (token_id, decoded_text)."""
    vocab = tok.get_vocab()
    results = []
    for token_string in vocab:
        token_id = vocab[token_string]
        decoded = tok.decode([token_id])
        if "�" in decoded:
            continue
        if not decoded.startswith(" "):
            continue
        stripped = decoded.strip()
        if len(stripped) < min_len:
            continue
        if not stripped.isalpha():
            continue
        if not stripped.islower():
            continue
        results.append((token_id, decoded))
    return results


def inject_first_token(model, tok, inject_string, template):
    """Tokenise `inject_string` at the slot and report (span_length, first_token_id,
    is_fragment) for its first token, or None if it does not land."""
    text, char_start, char_end = ca.build_sentence(template, inject_string)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return None
    first_id = cap.input_ids[span[0]]
    decoded = tok.decode([first_id])
    is_fragment = "�" in decoded
    return {"span_length": len(span), "first_id": first_id, "is_fragment": is_fragment}


def word_lands_as_single_token(model, tok, inject_string, template):
    """True iff the injected word is ONE whole-character token at the slot (span length 1,
    not a byte fragment). Returns (ok, actual_first_id)."""
    info = inject_first_token(model, tok, inject_string, template)
    if info is None:
        return False, None
    if info["span_length"] != 1:
        return False, None
    if info["is_fragment"]:
        return False, None
    return True, info["first_id"]


def _abs_distance(token_id, target_id):
    difference = token_id - target_id
    if difference < 0:
        return -difference
    return difference


def pick_rare_word(model, tok, complete_words, target_id, template):
    """The complete word whose token id is CLOSEST to `target_id` (frequency-matched to the
    byte-token) that lands as a single whole-character token at the slot. Returns
    (inject_text, actual_id) or (None, None)."""
    ranked = []
    for token_id, decoded in complete_words:
        ranked.append((_abs_distance(token_id, target_id), token_id, decoded))
    ranked.sort()
    for distance, token_id, decoded in ranked:
        ok, actual_id = word_lands_as_single_token(model, tok, decoded, template)
        if ok:
            return decoded, actual_id
    return None, None


def pick_common_word(model, tok, complete_words, template):
    """The most frequent complete word (smallest token id) that lands as a single
    whole-character token at the slot. Returns (inject_text, actual_id) or (None, None)."""
    ranked = []
    for token_id, decoded in complete_words:
        ranked.append((token_id, decoded))
    ranked.sort()
    for token_id, decoded in ranked:
        ok, actual_id = word_lands_as_single_token(model, tok, decoded, template)
        if ok:
            return decoded, actual_id
    return None, None


# ---------------------------------------------------------------------------
# Condition measurement (both mean-over-sink and peak-head excess vs the common word)
# ---------------------------------------------------------------------------
def measure_condition(model, tok, inject_string, sink_mask, common_received):
    """Return {received, mean_sink, peak3_vs_common, full_vs_common} for one injected
    string, measured over the headline carriers. peak3/full are contrasts against the
    common-word received array (so the common condition itself reads ~0)."""
    received, lead_position, used = s24.received_mean_over_carriers(
        model, tok, inject_string, ca.CARRIER_TEMPLATES, HEADLINE_TEMPLATES
    )
    if received is None:
        return None
    mean_sink = s24.scalar_over_sink(received, sink_mask)
    peak3 = float("nan")
    full = float("nan")
    if common_received is not None:
        rows_sorted, full_mean_diff, share = s24.per_head_sink_contrast(
            received, common_received, sink_mask
        )
        peak3 = s24.mean_top_k_diff(rows_sorted, 3)
        full = full_mean_diff
    record = {
        "received": received,
        "mean_sink": mean_sink,
        "peak3_vs_common": peak3,
        "full_vs_common": full,
        "lead_position": lead_position,
    }
    return record


# ---------------------------------------------------------------------------
# One self-contained pass over a single model
# ---------------------------------------------------------------------------
def run_pass(model_key, metric_kind, emit):
    """A fully independent pass. metric_kind is "mean" (Pythia, powered) or "peak" (GPT-2,
    corroboration). Returns a result dict for the final side-by-side, or None on failure."""
    cfg = load_config()
    if model_key not in cfg:
        emit("  [%s] not in config/models.yaml -> pass skipped" % model_key)
        return None
    name = cfg[model_key]["name"]
    revision = cfg[model_key].get("revision")

    model, tok = load_model(name, revision=revision)
    model_type = model.config.model_type
    n_query_heads = int(model.config.num_attention_heads)
    n_layers = int(model.config.num_hidden_layers)
    n_cells = n_layers * n_query_heads
    vocab_size = len(tok)

    emit("")
    emit("================ PASS: %s (%s), metric=%s ================" % (name, model_type, metric_kind))

    # ---- own sink set + own exposed byte-token ----
    sink_context = s21.derive_sink_set(model, tok)
    sink_mask = sink_context["sink_mask"]
    sink_count = sink_context["sink_count"]
    emit("  sink-head set = %d of %d cells; emoji reference mean over sink = %.5f"
         % (sink_count, n_cells, sink_context["emoji_mean_over_sink"]))
    if sink_count == 0:
        emit("  no sink heads -> pass cannot run")
        return None

    fixed_template = ca.CARRIER_TEMPLATES[0]
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    emoji_candidates = []
    for item in emoji_items:
        emoji_candidates.append((item["emoji"], "emoji"))
    emoji_records = s21.survey_candidate_exposure(model, tok, emoji_candidates, fixed_template)
    emoji_exposed_record = None
    for record in emoji_records:
        if record["label"] == "exposed" and emoji_exposed_record is None:
            emoji_exposed_record = record

    candidate_list = []
    for pair in s19.CANDIDATES_E2_80:
        candidate_list.append(pair)
    for pair in s19.CANDIDATES_E3_80:
        candidate_list.append(pair)
    candidate_records = s21.survey_candidate_exposure(model, tok, candidate_list, fixed_template)
    exposed_choice = s21.choose_exposed_byte_token(emoji_exposed_record, candidate_records)
    if exposed_choice is None:
        emit("  no exposed byte-token in this vocab -> pass cannot run")
        return None
    byte_char = exposed_choice["char"]
    byte_id = exposed_choice["token_id"]
    byte_percentile = _percentile(merge_rank(byte_id), vocab_size)
    emit("  exposed byte-token: %r (lead %s, id %d, merge rank %d; ~%.0f%% into the merge order, "
         "lower = more frequent)"
         % (byte_char, _hex_of(exposed_choice["first_bytes"]), byte_id, merge_rank(byte_id),
            byte_percentile))
    emit("    NOTE: this byte-token is MID-frequency, not an extreme rarity (F0 9F is the lead shared "
         "by every emoji); the complete word below is matched to THIS frequency, so the test is "
         "'does a frequency-matched complete token sink', not 'does an ultra-rare token sink'.")

    # ---- own complete-word frequency table; own rare (matched) + common words ----
    complete_words = enumerate_complete_words(tok, MIN_WORD_LEN)
    emit("  complete-word vocabulary tokens (clean, alphabetic, >= %d letters): %d"
         % (MIN_WORD_LEN, len(complete_words)))
    rare_text, rare_id = pick_rare_word(model, tok, complete_words, byte_id, fixed_template)
    common_text, common_id = pick_common_word(model, tok, complete_words, fixed_template)
    if rare_text is None or common_text is None:
        emit("  could not select a rare/common complete word that lands as a single token -> skip")
        return None
    emit("  frequency-matched RARE complete word: %r (id %d, merge rank %d; byte id %d)"
         % (rare_text, rare_id, merge_rank(rare_id), byte_id))
    emit("  COMMON complete word (negative): %r (id %d, merge rank %d)"
         % (common_text, common_id, merge_rank(common_id)))
    emit("  frequency check: |rare id - byte id| = %d   (common id is %d, far more frequent)"
         % (_abs_distance(rare_id, byte_id), common_id))

    # ---- measure common first (baseline for the peak contrast), then the rest ----
    common_record = measure_condition(model, tok, common_text, sink_mask, None)
    if common_record is None:
        emit("  common word could not be measured -> skip")
        return None
    common_received = common_record["received"]
    byte_record = measure_condition(model, tok, byte_char, sink_mask, common_received)
    rare_record = measure_condition(model, tok, rare_text, sink_mask, common_received)
    emoji_record = measure_condition(model, tok, emoji_candidates[0][0], sink_mask, common_received)

    common_mean = common_record["mean_sink"]
    emit("")
    emit("  CONDITION TABLE (mean over sink; and top-3 peak-head excess vs the common word)")
    emit("    %-22s %-10s %-12s %-12s" % ("condition", "mean_sink", "mean_excess", "peak3_excess"))
    _emit_condition(emit, "emoji reference", emoji_record, common_mean)
    _emit_condition(emit, "exposed byte-token", byte_record, common_mean)
    _emit_condition(emit, "RARE complete word", rare_record, common_mean)
    _emit_condition(emit, "common word (base)", common_record, common_mean)

    # ---- verdict on the pass's chosen metric ----
    if metric_kind == "mean":
        byte_excess = byte_record["mean_sink"] - common_mean
        rare_excess = rare_record["mean_sink"] - common_mean
        clear = CLEAR_EXCESS_MEAN
    else:
        byte_excess = byte_record["peak3_vs_common"]
        rare_excess = rare_record["peak3_vs_common"]
        clear = CLEAR_EXCESS_PEAK
    verdict = classify_mechanism(byte_excess, rare_excess, clear, LOW_FRACTION, HIGH_FRACTION)
    rare_fraction = float("nan")
    if byte_excess == byte_excess and byte_excess != 0.0:
        rare_fraction = rare_excess / byte_excess

    emit("")
    emit("  READ [%s metric]: byte excess = %s, rare-word excess = %s, rare/byte = %s"
         % (metric_kind, _ftext(byte_excess), _ftext(rare_excess), _ftext(rare_fraction)))
    for line in _verdict_lines(verdict, metric_kind, byte_excess, rare_excess, rare_fraction):
        emit(line)
    if metric_kind == "peak":
        emit("    CAVEAT: the peak-head metric is position-diluted on this model (see leg 24) and the "
             "common-word baseline is a function word, so a PARTIAL / RARITY reading here may be inflated "
             "by a content-vs-function-word difference, not frequency alone.")
    elif verdict == "byte_structure":
        emit("    (the matched word is itself a lowercase content word yet stays flat on this powered "
             "metric -> a generic content-word or capitalisation attraction is ruled out, isolating "
             "byte-structure.)")

    result = {
        "name": name,
        "model_type": model_type,
        "metric_kind": metric_kind,
        "byte_id": byte_id,
        "rare_id": rare_id,
        "common_id": common_id,
        "byte_excess": byte_excess,
        "rare_excess": rare_excess,
        "rare_fraction": rare_fraction,
        "verdict": verdict,
        "rare_text": rare_text,
        "common_text": common_text,
    }
    return result


def _emit_condition(emit, label, record, common_mean):
    if record is None:
        emit("    %-22s %-10s %-12s %-12s" % (label, "n/a", "n/a", "n/a"))
        return
    mean_excess = record["mean_sink"] - common_mean
    emit("    %-22s %-10s %-12s %-12s"
         % (label, _ftext(record["mean_sink"]), _ftext(mean_excess), _ftext(record["peak3_vs_common"])))


def _verdict_lines(verdict, metric_kind, byte_excess, rare_excess, rare_fraction):
    lines = []
    if verdict == "inconclusive":
        lines.append("    VERDICT: INCONCLUSIVE — the byte-token did not sink above the common word on "
                     "this metric (excess %s), so the decisive cell cannot be read." % _ftext(byte_excess))
    elif verdict == "byte_structure":
        lines.append("    VERDICT: BYTE-STRUCTURE — the frequency-matched RARE COMPLETE word stays flat "
                     "(only %s of the byte-token's excess) while the byte-token sinks. Rarity ALONE does "
                     "not make a sink; the raw byte-fragment structure is what the sink attaches to."
                     % _ftext(rare_fraction))
    elif verdict == "rarity":
        lines.append("    VERDICT: RARITY — the frequency-matched RARE COMPLETE word SINKS too (%s of the "
                     "byte-token's excess), though it is an ordinary whole-character token. A low-frequency "
                     "key is enough; byte-structure is not required." % _ftext(rare_fraction))
    else:
        lines.append("    VERDICT: PARTIAL — the rare complete word sinks part way (%s of the byte-token's "
                     "excess): rarity contributes but does not fully account for the byte-token sink. "
                     "Reported as-is." % _ftext(rare_fraction))
    return lines


# ---------------------------------------------------------------------------
# Cross-model side-by-side (observational; sets no shared threshold)
# ---------------------------------------------------------------------------
def side_by_side(emit, results):
    emit("")
    emit("================ CROSS-MODEL SIDE-BY-SIDE (observational) ================")
    emit("  each pass used its OWN sink heads, OWN frequency table, OWN rare/common word, OWN slot.")
    emit("  %-18s %-8s %-12s %-12s %-10s %-s" % ("model", "metric", "byte_excess", "rare_excess",
                                                 "rare/byte", "verdict"))
    live = []
    for result in results:
        if result is None:
            continue
        live.append(result)
        emit("  %-18s %-8s %-12s %-12s %-10s %-s"
             % (result["name"], result["metric_kind"], _ftext(result["byte_excess"]),
                _ftext(result["rare_excess"]), _ftext(result["rare_fraction"]), result["verdict"]))
    if len(live) < 2:
        emit("  (only one pass produced a result; no cross-model read)")
        return
    verdicts = {}
    primary = None
    corroboration = None
    for result in live:
        verdicts[result["verdict"]] = True
        if result["metric_kind"] == "mean":
            primary = result
        else:
            corroboration = result
    if len(verdicts) == 1 and "byte_structure" in verdicts:
        emit("  COMBINED: BOTH models independently say BYTE-STRUCTURE — a frequency-matched complete word "
             "stays flat in each, so the sink is driven by the raw byte-fragment, NOT by matched frequency. "
             "Agreement across a parallel and a sequential architecture makes this robust.")
    elif len(verdicts) == 1 and "rarity" in verdicts:
        emit("  COMBINED: BOTH models independently say RARITY — a frequency-matched complete word sinks in "
             "each, so the sink is a low-frequency key-norm phenomenon, not specific to byte-fragments.")
    elif (primary is not None and primary["verdict"] == "byte_structure"
          and corroboration is not None and corroboration["verdict"] in ("partial", "rarity")):
        emit("  COMBINED: the POWERED primary pass (%s, mean) decisively favours BYTE-STRUCTURE — a "
             "frequency-matched lowercase content word stays flat (rare/byte %s), so on the clean metric "
             "neither matched frequency nor content-ness produces the sink."
             % (primary["name"], _ftext(primary["rare_fraction"])))
        emit("  The corroboration pass (%s, peak-head) shows a %s frequency contribution (rare/byte %s), "
             "but on a position-diluted metric with a function-word baseline, so it is suggestive and "
             "confounded, not decisive."
             % (corroboration["name"], corroboration["verdict"], _ftext(corroboration["rare_fraction"])))
        emit("  NET: byte-structure is the primary driver (clean, powered pass); a secondary frequency / "
             "key-norm contribution in the sequential model is possible but not cleanly isolated here.")
    else:
        emit("  COMBINED: the passes DISAGREE or are partial (see each verdict above). No single mechanism "
             "is asserted across models; the per-pass numbers stand on their own.")


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _percentile(rank, vocab_size):
    if vocab_size <= 0:
        return float("nan")
    return 100.0 * rank / vocab_size


def _ftext(value):
    if value != value:
        return "n/a"
    return "%.4f" % value


def _hex_of(raw_bytes):
    parts = []
    for value in raw_bytes:
        parts.append("%02X" % value)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def write_summary(out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "25_rarity_dissociation")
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
    out_lines = []

    def emit(text):
        print(text)
        out_lines.append(text)

    emit("RARITY vs BYTE-STRUCTURE — does a frequency-matched RARE COMPLETE token sink?")
    emit("two independent passes; Pythia primary (powered, mean), GPT-2 corroboration (peak-head)")

    results = []
    results.append(run_pass("primary", "mean", emit))
    results.append(run_pass("gpt2-medium", "peak", emit))
    side_by_side(emit, results)

    write_summary(out_lines)
    emit("")


if __name__ == "__main__":
    main()
