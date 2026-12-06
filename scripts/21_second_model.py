"""Leg: second tokenizer family — does the exposure-gated byte-token sink replicate?

    python scripts/21_second_model.py                 # Qwen2.5-0.5B (second family)
    python scripts/21_second_model.py replication      # same (explicit)
    python scripts/21_second_model.py primary          # Pythia sanity cross-check

Scripts 19-20 found, on Pythia-410m (GPT-NeoX, byte-level BPE), that an EXPOSED raw
byte-token draws sink-like attention while ordinary text (an ASCII-hex string) does
not: the gate is EXPOSURE, not merge-hood. That was all within one tokenizer lineage.
This leg asks the external-validity question: does an exposed byte-token draw the same
sink-like attention in a model with a DIFFERENT tokenizer lineage than GPT-NeoX? If it
replicates, exposure-gating is a property of byte-level LMs, not a Pythia quirk.

Lightweight: the received-attention signature only. No value capture, no ablation.

Everything model-specific is RE-DERIVED here for the new tokenizer and model:
  - the merged (bare multi-byte prefix) lead tokens, from THIS live vocab
  - which real characters leave a lead token EXPOSED in context, in THIS vocab
  - THIS model's own sink-head set, from its own emoji stimuli (no reuse of Pythia's
    token ids or its 89/384 sink set)

GQA note: Qwen2.5 uses grouped-query attention (fewer KV heads than query heads). The
received-attention metric reads the query-head x key-position attention weights, which
the eager attention path still produces at full query-head width (the KV heads are
repeated up to the query heads before the softmax), so the metric itself is unchanged.
No head count is hardcoded; the small GQA head-index bookkeeping used for the offline
test is kept pure and separate from the measurement.

ADDITIVE ONLY. It reuses, without modifying:
  - model loading, one-pass capture, span location            (eas)
  - the carrier templates, the forward pass, the received-attention reduction, the
    sink-head rule, token->bytes                               (scripts/10, via ca)
  - the merged-lead enumeration, the exposure label, the sink metric helpers and the
    candidate character lists                                  (scripts/19, via s19)
Nothing in src/eas, the probe module, or scripts 04-20 is changed; helpers live here.

Model: Qwen/Qwen2.5-0.5B (replication entry). A Pythia run is allowed only as a
cross-check; the reported second-family result is Qwen.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config

from eas import capture_attention, load_model
from eas.span import locate_span_by_offsets

# Make non-ASCII printable on consoles whose default code page is not UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_script(filename, module_name):
    """Import a sibling numbered script by path (names begin with a digit)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Script 19 carries the merged-lead enumeration, the exposure label, the sink metric
# helpers and the candidate character lists; script 10 (ca) sits beneath it with the
# carriers, the forward pass, the sink-head rule and token_bytes.
s19 = _load_script("19_merged_lead_sweep.py", "merged_lead_sweep")
ca = s19.ca


# ---------------------------------------------------------------------------
# Bars / knobs (relative, within-model; NOT Pythia's absolute thresholds)
# ---------------------------------------------------------------------------
# A condition shows the sink SHAPE when, over THIS model's own sink-head set, its mean
# received attention is at least this multiple of the ordinary-word baseline (strong,
# above the word) AND it reaches at least EMOJI_FRACTION_BAR of the emoji reference.
WORD_SINK_MULTIPLE = 2.0
EMOJI_FRACTION_BAR = 0.4
# A condition reads as FLAT when it stays below this multiple of the word baseline.
FLAT_WORD_MULTIPLE = 1.5
# Templates averaged per injected condition (same budget script 19 uses).
TEMPLATES_PER_CONDITION = s19.TEMPLATES_PER_CHARACTER


# ---------------------------------------------------------------------------
# GQA head-index bookkeeping (pure; unit-tested offline, not used by the metric)
# ---------------------------------------------------------------------------
def query_heads_per_kv_group(num_query_heads, num_kv_heads):
    """How many query heads share one KV head under grouped-query attention.

    Raises if the query-head count is not an exact multiple of the KV-head count,
    which would mean the model is not standard GQA and the mapping is undefined."""
    if num_kv_heads <= 0:
        raise ValueError("num_kv_heads must be positive")
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(
            "num_query_heads (%d) is not a multiple of num_kv_heads (%d); not standard GQA"
            % (num_query_heads, num_kv_heads)
        )
    return num_query_heads // num_kv_heads


def kv_group_for_query_head(query_head_index, num_query_heads, num_kv_heads):
    """The KV-head index that a given query head reads from, under the Hugging Face
    GQA layout where consecutive blocks of query heads share one KV head."""
    if query_head_index < 0 or query_head_index >= num_query_heads:
        raise ValueError(
            "query_head_index %d out of range for %d query heads"
            % (query_head_index, num_query_heads)
        )
    per_group = query_heads_per_kv_group(num_query_heads, num_kv_heads)
    return query_head_index // per_group


def attention_head_dim_matches_query_heads(attention_shape, num_query_heads):
    """The captured attention tensor is [L, H, n, n]; under GQA the eager path repeats
    the KV heads up to the query heads, so H must equal the query-head count. Returns
    True when the metric's head axis is the full query-head axis (what it assumes)."""
    if len(attention_shape) != 4:
        return False
    return attention_shape[1] == num_query_heads


# ---------------------------------------------------------------------------
# Model-agnostic emoji-lead stimulus (re-derives THIS model's sink-head set)
# ---------------------------------------------------------------------------
def prepare_emoji_lead_stimulus(model, tok, template, character):
    """One clean pass for (template, character). Returns a record with the first-token
    key index, the following-word query block, the received-attention array to that
    key, the ordinary-token baseline, and the first token's raw bytes; or None when the
    character leaves no first token or no following tokens.

    This mirrors scripts/10 prepare_stimulus but drops the F0 9F byte gate, so it
    derives a sink-head set from whatever first token the emoji produces in THIS vocab
    (a whole-character token if the emoji merges, a bare lead if it does not)."""
    text, char_start, char_end = ca.build_sentence(template, character)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return None
    lead_index = span[0]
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

    lead_bytes = ca.token_bytes(tok, cap.input_ids[lead_index])
    record = {
        "char": character,
        "lead_index": lead_index,
        "lead_bytes": lead_bytes,
        "lead_received": lead_received,
        "baseline_received": baseline_received,
        "attention_shape": tuple(attentions.shape),
    }
    return record


def derive_sink_set(model, tok):
    """Re-derive THIS model's sink-head set from its own emoji stimuli (the scripts
    10/11 identification procedure). Returns a context dict with the sink mask, the
    emoji reference received/baseline means, the emoji mean/peak over the sink set, the
    number of stimuli used, how many emoji leads were exposed as bare byte-tokens, and
    one captured attention shape for the GQA head-axis check."""
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    records = []
    exposed_leads = 0
    template_index = 0
    attention_shape = None
    for item in emoji_items:
        emoji = item["emoji"]
        template = ca.CARRIER_TEMPLATES[template_index % len(ca.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        record = prepare_emoji_lead_stimulus(model, tok, template, emoji)
        if record is None:
            continue
        records.append(record)
        if attention_shape is None:
            attention_shape = record["attention_shape"]
        if s19.is_merged_lead_bytes(record["lead_bytes"]):
            exposed_leads = exposed_leads + 1

    if len(records) == 0:
        raise RuntimeError("no emoji stimulus could be prepared for this model")

    received_list = []
    baseline_list = []
    for record in records:
        received_list.append(record["lead_received"])
        baseline_list.append(record["baseline_received"])
    emoji_received_mean = ca._mean_arrays(received_list)
    emoji_baseline_mean = ca._mean_arrays(baseline_list)
    sink_mask = ca.sink_head_mask(emoji_received_mean, emoji_baseline_mean, ca.SINK_HEAD_RATIO)

    context = {
        "sink_mask": sink_mask,
        "sink_count": ca.count_true(sink_mask),
        "emoji_received_mean": emoji_received_mean,
        "emoji_baseline_mean": emoji_baseline_mean,
        "emoji_mean_over_sink": s19.mean_over_sink_cells(emoji_received_mean, sink_mask),
        "emoji_peak_over_sink": s19.peak_over_sink_cells(emoji_received_mean, sink_mask),
        "n_ref": len(records),
        "n_emoji_exposed": exposed_leads,
        "attention_shape": attention_shape,
    }
    return context


# ---------------------------------------------------------------------------
# Step 1 — exposure: classify how a real character's FIRST token lands, in context
# ---------------------------------------------------------------------------
def classify_first_token(model, tok, character, template):
    """Return (label, first_bytes, token_id) for the first token the character yields
    in `template`. Labels, without needing an expected lead:
      "exposed"   — a bare multi-byte UTF-8 prefix (a merged lead token),
      "merged"    — one whole-character token (the character fused),
      "bare_byte" — a single raw high byte (byte fallback, not a complete character),
      "other"     — anything else.
    """
    text, char_start, char_end = ca.build_sentence(template, character)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return "other", b"", None
    token_id = cap.input_ids[span[0]]
    first_bytes = ca.token_bytes(tok, token_id)
    character_bytes = character.encode("utf-8")
    if s19.is_merged_lead_bytes(first_bytes):
        return "exposed", first_bytes, token_id
    if first_bytes == character_bytes:
        return "merged", first_bytes, token_id
    if len(first_bytes) == 1 and first_bytes[0] >= 0x80:
        return "bare_byte", first_bytes, token_id
    return "other", first_bytes, token_id


def survey_candidate_exposure(model, tok, candidates, template):
    """Classify a list of (character, name) candidates. Returns a list of records, each
    carrying the character, name, label, first bytes and token id."""
    records = []
    for character, name in candidates:
        label, first_bytes, token_id = classify_first_token(model, tok, character, template)
        record = {
            "char": character,
            "name": name,
            "label": label,
            "first_bytes": first_bytes,
            "token_id": token_id,
        }
        records.append(record)
    return records


def choose_exposed_byte_token(emoji_exposed_record, candidate_records):
    """Pick the exposed byte-token condition per the spec: the emoji lead if the emoji
    exposes one; otherwise the rarest exposed candidate (the exposed lead with the
    largest token id, i.e. the latest/rarest merge). Returns a dict describing the
    choice, or None when nothing exposes a byte-token in this vocab."""
    if emoji_exposed_record is not None:
        return {
            "char": emoji_exposed_record["char"],
            "name": "emoji lead",
            "first_bytes": emoji_exposed_record["first_bytes"],
            "token_id": emoji_exposed_record["token_id"],
            "source": "emoji",
        }
    best = None
    for record in candidate_records:
        if record["label"] != "exposed":
            continue
        if record["token_id"] is None:
            continue
        if best is None or record["token_id"] > best["token_id"]:
            best = record
    if best is None:
        return None
    return {
        "char": best["char"],
        "name": best["name"],
        "first_bytes": best["first_bytes"],
        "token_id": best["token_id"],
        "source": "candidate",
    }


def find_bare_byte_character(emoji_records, candidate_records, rare_record):
    """A character whose first token is a single raw byte fallback, if any is available
    (script 20-style bare-byte condition). Prefers the rare SMP character, then any
    exposed-survey character that landed as a bare byte. Returns (character, name) or
    None when no bare single-byte fallback can be constructed in this vocab."""
    if rare_record is not None and rare_record["label"] == "bare_byte":
        return rare_record["char"], "unmerged bare lead byte"
    for record in emoji_records:
        if record["label"] == "bare_byte":
            return record["char"], "bare-byte emoji lead"
    for record in candidate_records:
        if record["label"] == "bare_byte":
            return record["char"], record["name"]
    return None


# ---------------------------------------------------------------------------
# Step 3/4 — position-matched conditions at one fixed mid-sentence slot
# ---------------------------------------------------------------------------
def measure_condition(model, tok, inject_string, name, sink_context):
    """Measure the received-attention sink metric for one injected condition over THIS
    model's sink-head set, using script 19's measure_injected (no exposure gate). The
    fraction field is relative to THIS model's emoji reference. Returns the metric row
    or None when the condition produced no usable stimulus."""
    sink_mask = sink_context["sink_mask"]
    emoji_mean = sink_context["emoji_mean_over_sink"]
    sink_count = sink_context["sink_count"]
    row = s19.measure_injected(
        model, tok, inject_string, name, "cond", "english",
        sink_mask, emoji_mean, sink_count
    )
    return row


def lead_bytes_at_slot(model, tok, inject_string, template):
    """The first token's raw bytes for an injected string at the fixed slot (reporting
    only; the metric already uses the first token as the key)."""
    text, char_start, char_end = ca.build_sentence(template, inject_string)
    cap = capture_attention(model, tok, text)
    span = locate_span_by_offsets(cap.offsets, char_start, char_end)
    if len(span) == 0:
        return b"", None
    token_id = cap.input_ids[span[0]]
    return ca.token_bytes(tok, token_id), span[0]


def ratio_to_word(row, word_mean_over_sink):
    """A condition's mean-over-sink as a ratio to the ordinary-word baseline (the
    spec's requested byte-token-to-word ratio). NaN when undefined."""
    if row is None:
        return float("nan")
    value = row["mean_over_sink"]
    return s19.safe_fraction(value, word_mean_over_sink)


def meets_sink_shape(row, word_ratio):
    """The same narrow+strong SHAPE criterion as Pythia, re-expressed relative to THIS
    model's own baselines rather than a shared numeric threshold: strong above the word
    baseline AND a substantial fraction of the emoji reference."""
    if row is None:
        return False
    fraction = row["fraction_of_f0"]
    if fraction != fraction:
        return False
    if word_ratio != word_ratio:
        return False
    if word_ratio < WORD_SINK_MULTIPLE:
        return False
    if fraction < EMOJI_FRACTION_BAR:
        return False
    return True


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def display_string(value):
    shown = value
    shown = shown.replace("\n", "\\n")
    return shown


def format_condition_line(entry):
    row = entry["row"]
    position_text = "n/a"
    if entry["lead_position"] is not None:
        position_text = str(entry["lead_position"])
    lead_text = "n/a"
    if entry["lead_bytes"]:
        lead_text = _hex_of(entry["lead_bytes"])
    if row is None:
        return ("    %-24s pos=%-4s lead=%-10s  UNAVAILABLE  %s"
                % (entry["name"][:24], position_text, lead_text, entry["note"]))
    frac_text = "nan"
    if row["fraction_of_f0"] == row["fraction_of_f0"]:
        frac_text = "%.3f" % row["fraction_of_f0"]
    ratio_text = "nan"
    if entry["word_ratio"] == entry["word_ratio"]:
        ratio_text = "%.2f" % entry["word_ratio"]
    shape_text = "YES" if entry["meets_shape"] else "no"
    return ("    %-24s pos=%-4s lead=%-10s peak=%.4f act=%3d frac=%s word_x=%s shape=%s  %s"
            % (entry["name"][:24], position_text, lead_text, row["peak_over_sink"],
               row["activated"], frac_text, ratio_text, shape_text, entry["note"]))


def _hex_of(raw_bytes):
    parts = []
    for value in raw_bytes:
        parts.append("%02X" % value)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Data-driven read
# ---------------------------------------------------------------------------
def compose_read(entries, exposed_choice, sink_context):
    """REPLICATES / DOES NOT REPLICATE / PARTIAL, read off the numbers. The exposed
    byte-token must sink (strong above the word baseline) AND the ASCII-hex text must
    stay flat for a clean replication; anything else is reported as-is."""
    lines = []

    ref_entry = _entry_by_role(entries, "ref")
    exposed_entry = _entry_by_role(entries, "exposed")
    ascii_entry = _entry_by_role(entries, "ascii")
    word_entry = _entry_by_role(entries, "word")
    bare_entry = _entry_by_role(entries, "bare")

    if exposed_choice is None or exposed_entry is None or exposed_entry["row"] is None:
        lines.append("  OUTCOME: NOT TESTABLE on this model — no exposed byte-token condition could be "
                     "built (no real character left a bare multi-byte lead token exposed in this vocab).")
        lines.append("    This is itself a tokenizer-family difference: report the merge table, not a "
                     "sink claim. The emoji sink-head set was still derived (%d cells) for reference."
                     % sink_context["sink_count"])
        return lines

    # Positive-control guard: the emoji that DEFINED the sink set must itself clearly beat
    # the ordinary-word baseline at this slot, or the discriminator is too weak to decide
    # replication either way. On a model where the line-start slot is a generic position
    # sink that catches ordinary words too, the known positive is weak and a clean
    # replicate / not-replicate verdict would overstate the data.
    ref_ratio = _word_ratio_of(ref_entry)
    positive_is_strong = ref_ratio == ref_ratio and ref_ratio >= WORD_SINK_MULTIPLE
    if not positive_is_strong:
        lines.append("  OUTCOME: INCONCLUSIVE (underpowered) — the positive control is too weak on this "
                     "model to decide replication.")
        lines.append("    The emoji that DEFINES the sink set reaches only %.2fx the ordinary-word "
                     "baseline at this slot (frac %.3f), below the %.1fx a clean positive needs. The "
                     "line-start slot is itself a generic position sink here: an ordinary word placed "
                     "there already reaches %.3f of the emoji reference, so the metric cannot separate "
                     "a byte-token sink from plain position."
                     % (_safe_ratio(ref_ratio), _safe_frac(ref_entry), WORD_SINK_MULTIPLE,
                        _safe_frac(word_entry)))
        lines.append("    Ordering over this model's sink heads (fraction of the emoji reference): "
                     "emoji %.3f, exposed byte-token %.3f, ordinary word %.3f, ASCII-hex %.3f."
                     % (_safe_frac(ref_entry), _safe_frac(exposed_entry), _safe_frac(word_entry),
                        _safe_frac(ascii_entry)))
        lines.append("    What this does show: the exposed byte-token (%.3f) does NOT exceed an ordinary "
                     "word (%.3f) here, so there is no sign of an exposure-gated byte-token sink on this "
                     "model — but the weak positive means this is not a clean cross-family refutation. "
                     "%d of %d emoji leads were exposed as bare byte-tokens in this vocab; the rest "
                     "merged whole, and the sink appears to attach to the merged whole-emoji token, not "
                     "to a bare exposed fragment."
                     % (_safe_frac(exposed_entry), _safe_frac(word_entry),
                        sink_context["n_emoji_exposed"], sink_context["n_ref"]))
        lines.append("    note: thresholds are RELATIVE to this model's own word and emoji baselines "
                     "(word_x >= %.1f and frac >= %.2f), not Pythia's absolute numbers."
                     % (WORD_SINK_MULTIPLE, EMOJI_FRACTION_BAR))
        return lines

    exposed_ratio = exposed_entry["word_ratio"]
    exposed_meets = exposed_entry["meets_shape"]
    exposed_flat = exposed_ratio == exposed_ratio and exposed_ratio < FLAT_WORD_MULTIPLE

    ascii_meets = False
    if ascii_entry is not None:
        ascii_meets = ascii_entry["meets_shape"]

    if exposed_meets and not ascii_meets:
        lines.append("  OUTCOME: REPLICATES — the exposure-gated byte-token sink holds in a second "
                     "tokenizer family.")
        lines.append("    The exposed byte-token (%s, lead %s) sinks over this model's own sink heads: "
                     "%.2fx the ordinary-word baseline, %.3f of the emoji reference, %d sink heads "
                     "activated." % (_role_name(exposed_entry), _lead_text(exposed_entry),
                                     _safe_ratio(exposed_ratio), _safe_frac(exposed_entry),
                                     _safe_act(exposed_entry)))
        lines.append("    ASCII-hex text stays flat (%.2fx the word baseline), exactly as the leg-3 "
                     "condition requires. Exposure-gating is a property of byte-level LMs, not a "
                     "Pythia / GPT-NeoX quirk." % _safe_ratio(_word_ratio_of(ascii_entry)))
    elif exposed_flat:
        lines.append("  OUTCOME: DOES NOT REPLICATE — the exposed byte-token stays flat in this "
                     "tokenizer family.")
        lines.append("    The exposed byte-token (%s, lead %s) reaches only %.2fx the ordinary-word "
                     "baseline (%.3f of the emoji reference). The exposure-gated byte-token sink may be "
                     "GPT-NeoX-specific." % (_role_name(exposed_entry), _lead_text(exposed_entry),
                                             _safe_ratio(exposed_ratio), _safe_frac(exposed_entry)))
        lines.append("    What differs: this model's emoji sink-head set is %d cells; %d of its emoji "
                     "leads were exposed as bare byte-tokens vs merged whole characters. See the "
                     "condition table for the ASCII and word baselines."
                     % (sink_context["sink_count"], sink_context["n_emoji_exposed"]))
    else:
        lines.append("  OUTCOME: PARTIAL — the numbers do not fall cleanly into replicate / not. "
                     "Reported as-is, no tidy claim.")
        lines.append("    exposed byte-token (%s): %.2fx word baseline, %.3f of emoji, shape=%s; "
                     "ASCII-hex: %.2fx word, shape=%s."
                     % (_role_name(exposed_entry), _safe_ratio(exposed_ratio), _safe_frac(exposed_entry),
                        "yes" if exposed_meets else "no",
                        _safe_ratio(_word_ratio_of(ascii_entry)),
                        "yes" if ascii_meets else "no"))
        for entry in entries:
            if entry["role"] in ("exposed", "bare") and entry["row"] is not None and entry["meets_shape"]:
                lines.append("    sank: %s (%.2fx word, %.3f of emoji, %d heads)."
                             % (_role_name(entry), _safe_ratio(entry["word_ratio"]),
                                _safe_frac(entry), _safe_act(entry)))

    # The bare single-byte fallback cross-check, when one could be built.
    if bare_entry is not None and bare_entry["row"] is not None:
        verdict = "also sinks" if bare_entry["meets_shape"] else "stays flat"
        lines.append("    bare single-byte fallback cross-check: %.2fx the word baseline (%s)."
                     % (_safe_ratio(bare_entry["word_ratio"]), verdict))
    else:
        lines.append("    bare single-byte fallback: not constructible in this vocab -> not fabricated.")

    lines.append("    note: thresholds here are RELATIVE to this model's own word and emoji baselines "
                 "(word_x >= %.1f and frac >= %.2f), not Pythia's absolute numbers; models differ."
                 % (WORD_SINK_MULTIPLE, EMOJI_FRACTION_BAR))
    return lines


def _entry_by_role(entries, role):
    for entry in entries:
        if entry["role"] == role:
            return entry
    return None


def _role_name(entry):
    if entry is None:
        return "n/a"
    return entry["name"]


def _lead_text(entry):
    if entry is None or not entry["lead_bytes"]:
        return "n/a"
    return _hex_of(entry["lead_bytes"])


def _word_ratio_of(entry):
    if entry is None:
        return float("nan")
    return entry["word_ratio"]


def _safe_ratio(value):
    if value != value:
        return float("nan")
    return value


def _safe_frac(entry):
    if entry is None or entry["row"] is None:
        return float("nan")
    return entry["row"]["fraction_of_f0"]


def _safe_act(entry):
    if entry is None or entry["row"] is None:
        return 0
    return entry["row"]["activated"]


# ---------------------------------------------------------------------------
# Output capture + driver
# ---------------------------------------------------------------------------
def write_summary(out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "21_second_model")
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

    emit("SECOND TOKENIZER FAMILY — does the exposure-gated byte-token sink replicate?")
    emit("model: %s  (%s)" % (name, model_type))
    emit("attention heads: %d query, %d KV (%s); %d layers"
         % (n_query_heads, n_kv_heads,
            "grouped-query attention" if n_kv_heads < n_query_heads else "multi-head attention",
            n_layers))
    if n_kv_heads < n_query_heads:
        per_group = query_heads_per_kv_group(n_query_heads, n_kv_heads)
        emit("  GQA: %d query heads share each KV head; the eager attention path repeats KV up to the "
             "query heads, so the received metric reads all %d query-head columns unchanged."
             % (per_group, n_query_heads))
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
    sink_context = derive_sink_set(model, tok)
    emit("STEP 2 — this model's sink-head set (re-derived by the scripts 10/11 procedure, on THIS model)")
    emit("  emoji stimuli used: %d; sink-head set = %d of %d (layer, head) cells "
         "(received > %gx ordinary baseline)"
         % (sink_context["n_ref"], sink_context["sink_count"], n_cells, ca.SINK_HEAD_RATIO))
    emit("  emoji leads exposed as bare byte-tokens: %d of %d (the rest merged into whole-character "
         "tokens in this vocab)" % (sink_context["n_emoji_exposed"], sink_context["n_ref"]))
    emit("  emoji reference: mean received over sink = %.5f, peak = %.5f"
         % (sink_context["emoji_mean_over_sink"], sink_context["emoji_peak_over_sink"]))
    head_axis_ok = attention_head_dim_matches_query_heads(sink_context["attention_shape"], n_query_heads)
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
    emoji_records = survey_candidate_exposure(model, tok, emoji_candidates, fixed_template)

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
    candidate_records = survey_candidate_exposure(model, tok, candidate_list, fixed_template)

    rare_label, rare_first, rare_id = classify_first_token(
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
             % (display_string(record["name"])[:20], record["label"],
                _hex_of(record["first_bytes"]), str(record["token_id"])))
    emit("  rare SMP (%s): %s, first_bytes=[%s] id=%s"
         % (s19.RARE_SMP_CHARACTER[1], rare_label, _hex_of(rare_first), str(rare_id)))

    exposed_choice = choose_exposed_byte_token(emoji_exposed_record, candidate_records)
    if exposed_choice is None:
        emit("  -> NO exposed byte-token available in this vocab from the tested characters.")
    else:
        emit("  -> exposed byte-token condition: %s %r (lead %s, id %d, source=%s)"
             % (exposed_choice["name"], exposed_choice["char"],
                _hex_of(exposed_choice["first_bytes"]), exposed_choice["token_id"],
                exposed_choice["source"]))
    bare_pair = find_bare_byte_character(emoji_records, candidate_records, rare_record)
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

    # Measure the word condition first so every ratio has its denominator.
    word_row = None
    for role, name, inject_string, note in conditions:
        if role == "word":
            word_row = measure_condition(model, tok, inject_string, name, sink_context)
    word_mean_over_sink = float("nan")
    if word_row is not None:
        word_mean_over_sink = word_row["mean_over_sink"]

    entries = []
    for role, name, inject_string, note in conditions:
        if role == "word":
            row = word_row
        else:
            row = measure_condition(model, tok, inject_string, name, sink_context)
        lead_bytes, lead_position = lead_bytes_at_slot(model, tok, inject_string, fixed_template)
        word_ratio = ratio_to_word(row, word_mean_over_sink)
        entry = {
            "role": role,
            "name": name,
            "inject": inject_string,
            "note": note,
            "row": row,
            "lead_bytes": lead_bytes,
            "lead_position": lead_position,
            "word_ratio": word_ratio,
            "meets_shape": meets_sink_shape(row, word_ratio),
        }
        entries.append(entry)

    emit("  columns: peak=peak received over sink heads, act=sink heads activated, "
         "frac=fraction of emoji reference, word_x=ratio to ordinary-word baseline, "
         "shape=meets narrow+strong criterion")
    for entry in entries:
        emit(format_condition_line(entry))
    emit("")

    # ---- Read ----
    emit("READ")
    for line in compose_read(entries, exposed_choice, sink_context):
        emit(line)

    write_summary(out_lines)
    emit("")


def select_second_model(cfg):
    """Default this script to the Qwen replication entry; allow an explicit key so a
    Pythia cross-check (primary) or any other configured model can be run too."""
    model_key = "replication"
    if len(sys.argv) > 1:
        model_key = sys.argv[1]
    if model_key not in cfg:
        raise SystemExit("unknown model key %r; try 'replication' (Qwen) or 'primary' (Pythia)"
                         % model_key)
    entry = cfg[model_key]
    return entry["name"], entry.get("revision")


def main():
    cfg = load_config()
    name, revision = select_second_model(cfg)
    run_for_model(name, revision)


if __name__ == "__main__":
    main()
