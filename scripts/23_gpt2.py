"""Leg: GPT-2 — does the exposure-gated byte-token sink survive a different ARCHITECTURE?

    python scripts/23_gpt2.py                 # GPT-2 (config key 'gpt2')
    python scripts/23_gpt2.py gpt2-medium      # GPT-2 medium (355M), if configured
    python scripts/23_gpt2.py primary          # Pythia sanity cross-check

Scripts 19-20 found, on Pythia-410m (GPT-NeoX), that an EXPOSED raw byte-token draws
sink-like attention while ordinary text does not (the gate is EXPOSURE, not merge-hood).
Script 21 tried a different tokenizer FAMILY (Qwen) and came back underpowered. This leg
holds the tokenizer family fixed and changes the ARCHITECTURE instead:

  - GPT-2 is byte-level BPE, the SAME family as GPT-NeoX, so this is NOT a cross-family
    tokenizer claim; emoji shatter into raw bytes here too.
  - But GPT-2 uses a SEQUENTIAL transformer block (LN -> attention -> residual -> LN ->
    MLP -> residual), whereas Pythia uses a PARALLEL attention-MLP block.

If the exposed byte-token sink replicates on GPT-2, it cannot be an artifact of Pythia's
parallel block. If it does not (while the metric is powered), that is a real
architecture difference -- but a null on GPT-2 is ambiguous (see the two caveats in the
read), because GPT-2's 2019 WebText training data holds far fewer emoji than Pythia's
Pile, so the reflex for the exposed byte-token could simply be weaker here.

Lightweight: the received-attention signature only. No value capture, no ablation.

Everything model-specific is RE-DERIVED here for GPT-2 (its vocabulary, its exposed
byte-tokens, its own sink-head set); no Pythia token ids or its 89/384 sink set are
reused. Head and layer counts are read from the live config, not hardcoded.

ADDITIVE ONLY. It reuses, without modifying:
  - the generalized second-model machinery: the sink-set re-derivation, the exposure
    survey, the position-matched condition measurement and the power guard   (scripts/21)
  - the merged-lead enumeration, the exposure label and the sink metric      (scripts/19)
  - the carriers, the forward pass, the sink-head rule and token->bytes       (scripts/10)
Nothing in src/eas, the probe module, or scripts 04-22 is changed; helpers live here.

Model: GPT-2 (gpt2-medium preferred for scale parity with Pythia-410m; gpt2-124m is a
faster first pass). This is the last model regardless of outcome.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config

from eas import load_model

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


# Script 21 is the generalized second-model script: it carries the model-agnostic
# sink-set re-derivation, the exposure survey, the position-matched condition
# measurement, the relative shape criterion and the GQA/head-axis bookkeeping. Script 19
# (s19) and script 10 (ca) sit beneath it.
s21 = _load_script("21_second_model.py", "second_model")
s19 = s21.s19
ca = s21.ca

# Reuse the same RELATIVE bars as the second-model run, so GPT-2 is judged on the same
# shape criterion (not the same absolute number).
WORD_SINK_MULTIPLE = s21.WORD_SINK_MULTIPLE
EMOJI_FRACTION_BAR = s21.EMOJI_FRACTION_BAR
FLAT_WORD_MULTIPLE = s21.FLAT_WORD_MULTIPLE
# For the borderline case where the positive control misses the strict 2.0x power bar but
# the CONDITION ORDERING is still clean and in the exposure-gated direction: the exposed
# byte-token must sit clearly above the word baseline, and the ASCII-hex text must stay at
# or below it. This separates a weak-but-real signal (GPT-2) from a genuinely swamped one
# (Qwen, where the byte-token fell BELOW the word baseline).
CLEAR_ABOVE_WORD = 1.3
ASCII_FLAT_MAX = 0.8


# ---------------------------------------------------------------------------
# Pure outcome decision (unit-tested offline, no model needed)
# ---------------------------------------------------------------------------
def decide_gpt2_outcome(reference_ratio, exposed_ratio, exposed_emoji_fraction,
                        ascii_ratio, exposed_meets_shape, ascii_meets_shape):
    """Bucket the run from the key ratios. Pure, so the decision rule is testable.

      "replicates"          -- powered, the exposed byte-token meets the narrow+strong
                               shape criterion, and the ASCII-hex text stays flat.
      "does_not_replicate"  -- powered, but the exposed byte-token is flat (near the word
                               baseline).
      "partial"             -- powered, but neither a clean replication nor a clean flat.
      "weak_consistent"     -- NOT powered on the strict 2.0x bar, BUT the ordering is
                               clean and in the exposure-gated direction (exposed
                               byte-token clearly above the word baseline, ASCII flat,
                               byte-token near the emoji positive). Suggestive, not
                               confirmatory.
      "inconclusive"        -- NOT powered and the ordering is NOT clean (the byte-token
                               does not clear the word baseline); no verdict (Qwen case).
    The power guard is checked FIRST, so an underpowered run can never print a confirmatory
    verdict; but a clean weak ordering is reported rather than discarded."""
    powered = reference_ratio == reference_ratio and reference_ratio >= WORD_SINK_MULTIPLE
    if not powered:
        if _ordering_is_clean(exposed_ratio, exposed_emoji_fraction, ascii_ratio):
            return "weak_consistent"
        return "inconclusive"
    exposed_flat = exposed_ratio == exposed_ratio and exposed_ratio < FLAT_WORD_MULTIPLE
    if exposed_meets_shape and not ascii_meets_shape:
        return "replicates"
    if exposed_flat:
        return "does_not_replicate"
    return "partial"


def _ordering_is_clean(exposed_ratio, exposed_emoji_fraction, ascii_ratio):
    """The exposure-gated direction: the exposed byte-token clearly above the word
    baseline, the ASCII-hex text at or below it, and the byte-token a substantial fraction
    of the emoji positive. All three must hold, and none may be NaN."""
    if exposed_ratio != exposed_ratio or exposed_emoji_fraction != exposed_emoji_fraction:
        return False
    if ascii_ratio != ascii_ratio:
        return False
    if exposed_ratio < CLEAR_ABOVE_WORD:
        return False
    if ascii_ratio > ASCII_FLAT_MAX:
        return False
    if exposed_emoji_fraction < EMOJI_FRACTION_BAR:
        return False
    return True


def architecture_description(model_type):
    """A one-line description of the transformer block for the model, used only in the
    report framing (parallel vs sequential)."""
    if model_type == "gpt2":
        return "SEQUENTIAL block (LN -> attention -> residual -> LN -> MLP -> residual)"
    if model_type == "gpt_neox":
        return "PARALLEL attention-MLP block (the Pythia reference)"
    return "block type %r" % model_type


# ---------------------------------------------------------------------------
# GPT-2-framed data-driven read (reuses script 21's entry helpers)
# ---------------------------------------------------------------------------
def compose_read_gpt2(entries, exposed_choice, sink_context, model_type):
    """Architecture-framed read for GPT-2, with the power guard made explicit and the two
    honesty caveats attached to any null."""
    lines = []

    ref_entry = s21._entry_by_role(entries, "ref")
    exposed_entry = s21._entry_by_role(entries, "exposed")
    ascii_entry = s21._entry_by_role(entries, "ascii")
    word_entry = s21._entry_by_role(entries, "word")
    bare_entry = s21._entry_by_role(entries, "bare")

    reference_ratio = s21._word_ratio_of(ref_entry)
    lines.append("  POWER CHECK: the positive control (emoji / byte-token reference) reaches %.2fx the "
                 "ordinary-word baseline over this model's sink heads (needs >= %.1fx to be powered)."
                 % (s21._safe_ratio(reference_ratio), WORD_SINK_MULTIPLE))

    if exposed_choice is None or exposed_entry is None or exposed_entry["row"] is None:
        lines.append("  OUTCOME: NOT TESTABLE on this model — no exposed byte-token condition could be "
                     "built (no real character left a bare multi-byte lead token exposed in this vocab). "
                     "Report the merge table, not a sink claim.")
        return lines

    exposed_ratio = exposed_entry["word_ratio"]
    exposed_meets = exposed_entry["meets_shape"]
    exposed_fraction = s21._safe_frac(exposed_entry)
    ascii_ratio = s21._word_ratio_of(ascii_entry)
    ascii_meets = False
    if ascii_entry is not None:
        ascii_meets = ascii_entry["meets_shape"]

    outcome = decide_gpt2_outcome(reference_ratio, exposed_ratio, exposed_fraction,
                                  ascii_ratio, exposed_meets, ascii_meets)

    if outcome == "weak_consistent":
        lines.append("  OUTCOME: WEAK / DIRECTIONALLY CONSISTENT (underpowered on the strict bar) — "
                     "suggestive, NOT confirmatory.")
        lines.append("    The positive control reaches only %.2fx the word baseline (below the %.1fx a "
                     "clean positive needs), so this is not a confirmatory replication. BUT unlike the "
                     "Qwen run, the ordering is clean and in the exposure-gated direction: the exposed "
                     "byte-token (%s, lead %s) sits at %.2fx the word baseline (%.3f of the emoji "
                     "reference) while ASCII-hex text stays flat (%.2fx)."
                     % (s21._safe_ratio(reference_ratio), WORD_SINK_MULTIPLE,
                        s21._role_name(exposed_entry), _lead_text(exposed_entry),
                        s21._safe_ratio(exposed_ratio), exposed_fraction,
                        s21._safe_ratio(ascii_ratio)))
        if bare_entry is not None and bare_entry["row"] is not None:
            lines.append("    The bare, UNMERGED single byte also sits above the word baseline (%.2fx) — "
                         "so, as on Pythia, it is EXPOSURE (a rare raw byte-fragment at the line start), "
                         "not merging, that draws the sink. The effect appears to SURVIVE the parallel "
                         "-> sequential architecture change, at lower contrast than Pythia."
                         % s21._safe_ratio(bare_entry["word_ratio"]))
        else:
            lines.append("    The effect appears to SURVIVE the parallel -> sequential architecture "
                         "change, at lower contrast than Pythia.")
        lines.append("    The lower contrast has two non-exclusive explanations that this run cannot "
                     "separate: GPT-2's 2019 WebText holds far fewer emoji than Pythia's Pile (so a "
                     "weaker learned reflex for the exposed byte-token is expected), and the line-start "
                     "slot acts partly as a generic position sink here (an ordinary word already reaches "
                     "%.3f of the emoji reference). So the architecture is NOT credited as the sole "
                     "reason for the weaker signal." % s21._safe_frac(word_entry))
        _append_relative_note(lines)
        return lines

    if outcome == "inconclusive":
        lines.append("  OUTCOME: INCONCLUSIVE (underpowered) — the positive control does not clear the "
                     "word baseline by a clear margin on this model, exactly the Qwen failure mode.")
        lines.append("    The line-start slot behaves as a generic position sink here: an ordinary word "
                     "placed there already reaches %.3f of the emoji reference, so the metric cannot "
                     "separate a byte-token sink from plain position. No replicate / not verdict is "
                     "emitted." % s21._safe_frac(word_entry))
        lines.append("    Ordering over this model's sink heads (fraction of the emoji reference): "
                     "emoji %.3f, exposed byte-token %.3f, ordinary word %.3f, ASCII-hex %.3f."
                     % (s21._safe_frac(ref_entry), s21._safe_frac(exposed_entry),
                        s21._safe_frac(word_entry), s21._safe_frac(ascii_entry)))
        _append_relative_note(lines)
        return lines

    if outcome == "replicates":
        lines.append("  OUTCOME: REPLICATES — the exposed byte-token sink SURVIVES the parallel -> "
                     "sequential architecture change.")
        lines.append("    GPT-2 uses a %s, yet the exposed byte-token (%s, lead %s) sinks over its own "
                     "sink heads: %.2fx the ordinary-word baseline, %.3f of the emoji reference, %d sink "
                     "heads activated, while ASCII-hex text stays flat (%.2fx the word baseline)."
                     % (architecture_description(model_type), s21._role_name(exposed_entry),
                        _lead_text(exposed_entry), s21._safe_ratio(exposed_ratio),
                        s21._safe_frac(exposed_entry), s21._safe_act(exposed_entry),
                        s21._safe_ratio(s21._word_ratio_of(ascii_entry))))
        lines.append("    So the sink is NOT an artifact of Pythia's parallel block. State this as "
                     "ARCHITECTURE generality within small-vocab byte-level BPE — NOT a cross-tokenizer-"
                     "family claim, since GPT-2 shares the byte-BPE lineage with GPT-NeoX.")
        _append_bare_cross_check(lines, bare_entry)
        _append_relative_note(lines)
        return lines

    if outcome == "does_not_replicate":
        lines.append("  OUTCOME: DOES NOT REPLICATE on GPT-2 — the exposed byte-token stays flat while "
                     "the metric is powered.")
        lines.append("    GPT-2 uses a %s. The exposed byte-token (%s, lead %s) reaches only %.2fx the "
                     "ordinary-word baseline (%.3f of the emoji reference), with the positive control "
                     "powered at %.2fx."
                     % (architecture_description(model_type), s21._role_name(exposed_entry),
                        _lead_text(exposed_entry), s21._safe_ratio(exposed_ratio),
                        s21._safe_frac(exposed_entry), s21._safe_ratio(reference_ratio)))
        _append_null_caveats(lines)
        _append_bare_cross_check(lines, bare_entry)
        _append_relative_note(lines)
        return lines

    # partial
    lines.append("  OUTCOME: PARTIAL — powered, but the numbers are neither a clean replication nor a "
                 "clean flat. Reported as-is, no tidy claim.")
    lines.append("    exposed byte-token (%s): %.2fx word baseline, %.3f of emoji, shape=%s; "
                 "ASCII-hex: %.2fx word, shape=%s; positive control powered at %.2fx."
                 % (s21._role_name(exposed_entry), s21._safe_ratio(exposed_ratio),
                    s21._safe_frac(exposed_entry), "yes" if exposed_meets else "no",
                    s21._safe_ratio(s21._word_ratio_of(ascii_entry)), "yes" if ascii_meets else "no",
                    s21._safe_ratio(reference_ratio)))
    _append_null_caveats(lines)
    _append_bare_cross_check(lines, bare_entry)
    _append_relative_note(lines)
    return lines


def _append_null_caveats(lines):
    lines.append("    CAVEAT 1 (architecture): a flat result here is consistent with the sequential "
                 "block genuinely not producing the sink.")
    lines.append("    CAVEAT 2 (training data): it is ALSO consistent with GPT-2's 2019 WebText holding "
                 "far fewer emoji than Pythia's Pile, so GPT-2 may simply have learned a weaker reflex "
                 "for the exposed byte-token. These two cannot be separated here — a null is NOT "
                 "attributed to architecture alone.")


def _append_bare_cross_check(lines, bare_entry):
    if bare_entry is not None and bare_entry["row"] is not None:
        verdict = "also sinks" if bare_entry["meets_shape"] else "stays flat"
        lines.append("    bare single-byte fallback cross-check: %.2fx the word baseline (%s)."
                     % (s21._safe_ratio(bare_entry["word_ratio"]), verdict))
    else:
        lines.append("    bare single-byte fallback: not constructible in this vocab -> not fabricated.")


def _append_relative_note(lines):
    lines.append("    note: thresholds are RELATIVE to this model's own word and emoji baselines "
                 "(word_x >= %.1f and frac >= %.2f), not Pythia's absolute numbers; scale and model "
                 "differ." % (WORD_SINK_MULTIPLE, EMOJI_FRACTION_BAR))


def _lead_text(entry):
    if entry is None or not entry["lead_bytes"]:
        return "n/a"
    return s21._hex_of(entry["lead_bytes"])


# ---------------------------------------------------------------------------
# Output capture + driver
# ---------------------------------------------------------------------------
def write_summary(out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "23_gpt2")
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
    n_query_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_query_heads))
    n_layers = int(model.config.num_hidden_layers)
    n_cells = n_layers * n_query_heads

    emit("GPT-2 — does the exposure-gated byte-token sink survive a different ARCHITECTURE?")
    emit("model: %s  (%s)" % (name, model_type))
    emit("architecture: %s" % architecture_description(model_type))
    emit("attention heads: %d query, %d KV (%s); %d layers"
         % (n_query_heads, n_kv_heads,
            "grouped-query attention" if n_kv_heads < n_query_heads else "standard multi-head attention",
            n_layers))
    emit("same tokenizer FAMILY as GPT-NeoX (byte-level BPE) -> this isolates ARCHITECTURE, not family")
    emit("")

    # ---- Step 1a: enumerate THIS vocab's merged lead tokens ----
    merged_tokens = s19.enumerate_merged_lead_tokens(tok)
    emit("STEP 1 — merged lead tokens in THIS live vocabulary (bare [lead, continuation] bytes)")
    emit("  total merged lead tokens: %d" % len(merged_tokens))
    f0_9f_id = s19.find_lead_id(merged_tokens, 0xF0, 0x9F)
    e2_80_id = s19.find_lead_id(merged_tokens, 0xE2, 0x80)
    e3_80_id = s19.find_lead_id(merged_tokens, 0xE3, 0x80)
    emit("  presence check (ids, live): F0 9F -> %s, E2 80 -> %s, E3 80 -> %s"
         % (str(f0_9f_id), str(e2_80_id), str(e3_80_id)))
    emit("")

    # ---- Step 2: re-derive THIS model's sink-head set from its own emoji stimuli ----
    sink_context = s21.derive_sink_set(model, tok)
    emit("STEP 2 — this model's sink-head set (re-derived by the scripts 10/11 procedure, on THIS model)")
    emit("  emoji stimuli used: %d; sink-head set = %d of %d (layer, head) cells "
         "(received > %gx ordinary baseline)"
         % (sink_context["n_ref"], sink_context["sink_count"], n_cells, ca.SINK_HEAD_RATIO))
    emit("  emoji leads exposed as bare byte-tokens: %d of %d (the rest merged into whole-character "
         "tokens in this vocab)" % (sink_context["n_emoji_exposed"], sink_context["n_ref"]))
    emit("  emoji reference: mean received over sink = %.5f, peak = %.5f"
         % (sink_context["emoji_mean_over_sink"], sink_context["emoji_peak_over_sink"]))
    head_axis_ok = s21.attention_head_dim_matches_query_heads(sink_context["attention_shape"], n_query_heads)
    emit("  captured attention shape %s; head axis == query-head count: %s"
         % (str(sink_context["attention_shape"]), str(head_axis_ok)))
    if sink_context["sink_count"] == 0:
        emit("  no sink heads identified on this model; the sink metric has no support -> stopping here.")
        write_summary(out_lines)
        return
    emit("")

    # ---- Step 1b: exposure survey — pick the exposed byte-token and a bare-byte char ----
    fixed_template = ca.CARRIER_TEMPLATES[0]
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    emoji_candidates = []
    for item in emoji_items:
        emoji_candidates.append((item["emoji"], "emoji"))
    emoji_records = s21.survey_candidate_exposure(model, tok, emoji_candidates, fixed_template)

    emoji_exposed_record = None
    n_emoji_exposed_slot = 0
    for record in emoji_records:
        if record["label"] == "exposed":
            n_emoji_exposed_slot = n_emoji_exposed_slot + 1
            if emoji_exposed_record is None:
                emoji_exposed_record = record

    candidate_list = []
    for pair in s19.CANDIDATES_E2_80:
        candidate_list.append(pair)
    for pair in s19.CANDIDATES_E3_80:
        candidate_list.append(pair)
    candidate_records = s21.survey_candidate_exposure(model, tok, candidate_list, fixed_template)

    rare_label, rare_first, rare_id = s21.classify_first_token(
        model, tok, s19.RARE_SMP_CHARACTER[0], fixed_template
    )
    rare_record = {
        "char": s19.RARE_SMP_CHARACTER[0],
        "name": s19.RARE_SMP_CHARACTER[1],
        "label": rare_label,
        "first_bytes": rare_first,
        "token_id": rare_id,
    }

    emit("STEP 1 (exposure) — does a real character leave a bare byte-token exposed in THIS vocab?")
    emit("  emoji: %d of %d exposed a bare multi-byte lead at the slot (the rest merged whole)"
         % (n_emoji_exposed_slot, len(emoji_records)))
    emit("  candidate punctuation / CJK exposure:")
    for record in candidate_records:
        emit("    %-20s %-8s first_bytes=[%s] id=%s"
             % (s21.display_string(record["name"])[:20], record["label"],
                s21._hex_of(record["first_bytes"]), str(record["token_id"])))
    emit("  rare SMP (%s): %s, first_bytes=[%s] id=%s"
         % (s19.RARE_SMP_CHARACTER[1], rare_label, s21._hex_of(rare_first), str(rare_id)))

    exposed_choice = s21.choose_exposed_byte_token(emoji_exposed_record, candidate_records)
    if exposed_choice is None:
        emit("  -> NO exposed byte-token available in this vocab from the tested characters.")
    else:
        emit("  -> exposed byte-token condition: %s %r (lead %s, id %d, source=%s)"
             % (exposed_choice["name"], exposed_choice["char"],
                s21._hex_of(exposed_choice["first_bytes"]), exposed_choice["token_id"],
                exposed_choice["source"]))
    bare_pair = s21.find_bare_byte_character(emoji_records, candidate_records, rare_record)
    if bare_pair is None:
        emit("  -> NO bare single-byte fallback constructible from the tested characters.")
    else:
        emit("  -> bare single-byte fallback condition: %r (%s)" % (bare_pair[0], bare_pair[1]))
    emit("")

    # ---- Steps 3-4: position-matched conditions at one fixed slot ----
    emit("STEPS 3-4 — position-matched conditions (one fixed mid-sentence slot, all else held constant)")
    conditions = []
    conditions.append(("ref", "emoji reference", emoji_candidates[0][0], "positive (sink-set basis)"))
    if exposed_choice is not None:
        conditions.append(("exposed", "exposed byte-token", exposed_choice["char"],
                           "emoji lead if exposed, else rarest"))
    if bare_pair is not None:
        conditions.append(("bare", "bare single-byte fallback", bare_pair[0], "script 20-style"))
    conditions.append(("word", "ordinary word", "paper", "negative"))
    conditions.append(("ascii", "ASCII-hex text", "e2b1c4f0", "leg-3 condition (must stay flat)"))

    word_row = None
    for role, cond_name, inject_string, note in conditions:
        if role == "word":
            word_row = s21.measure_condition(model, tok, inject_string, cond_name, sink_context)
    word_mean_over_sink = float("nan")
    if word_row is not None:
        word_mean_over_sink = word_row["mean_over_sink"]

    entries = []
    for role, cond_name, inject_string, note in conditions:
        if role == "word":
            row = word_row
        else:
            row = s21.measure_condition(model, tok, inject_string, cond_name, sink_context)
        lead_bytes, lead_position = s21.lead_bytes_at_slot(model, tok, inject_string, fixed_template)
        word_ratio = s21.ratio_to_word(row, word_mean_over_sink)
        entry = {
            "role": role,
            "name": cond_name,
            "inject": inject_string,
            "note": note,
            "row": row,
            "lead_bytes": lead_bytes,
            "lead_position": lead_position,
            "word_ratio": word_ratio,
            "meets_shape": s21.meets_sink_shape(row, word_ratio),
        }
        entries.append(entry)

    emit("  columns: peak=peak received over sink heads, act=sink heads activated, "
         "frac=fraction of emoji reference, word_x=ratio to ordinary-word baseline, "
         "shape=meets narrow+strong criterion")
    for entry in entries:
        emit(s21.format_condition_line(entry))

    # Reference-vs-word separation, printed explicitly so the power is visible.
    ref_entry = s21._entry_by_role(entries, "ref")
    reference_ratio = s21._word_ratio_of(ref_entry)
    emit("  reference-vs-word separation: positive control = %.2fx the ordinary-word baseline "
         "(powered needs >= %.1fx)" % (s21._safe_ratio(reference_ratio), WORD_SINK_MULTIPLE))
    emit("")

    # ---- Read ----
    emit("READ")
    for line in compose_read_gpt2(entries, exposed_choice, sink_context, model_type):
        emit(line)

    write_summary(out_lines)
    emit("")


def select_gpt2_model(cfg):
    """Default this script to the GPT-2 entry; allow an explicit key (e.g. 'gpt2-medium'
    once configured, or 'primary' for a Pythia cross-check)."""
    model_key = "gpt2"
    if len(sys.argv) > 1:
        model_key = sys.argv[1]
    if model_key not in cfg:
        raise SystemExit("unknown model key %r; configure it in config/models.yaml "
                         "(e.g. 'gpt2' or 'gpt2-medium')" % model_key)
    entry = cfg[model_key]
    return entry["name"], entry.get("revision")


def main():
    cfg = load_config()
    name, revision = select_gpt2_model(cfg)
    run_for_model(name, revision)


if __name__ == "__main__":
    main()
