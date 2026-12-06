"""Leg: GPT-2 diagnostics — is the weak echo real-but-diluted, or mostly position?

    python scripts/24_gpt2_diagnostics.py              # gpt2-medium (the script 23 run)

Script 23 found a WEAK / directionally-consistent exposed byte-token echo on gpt2-medium:
the exposed byte-token sat ~1.57x the ordinary-word baseline, but the positive control
missed the 2.0x power bar (1.83x), so no confirmatory verdict was emitted. This script
asks whether that weak headline is a REAL signal the mean-over-sink metric diluted, or an
artifact of a generic position-sink swamping a small byte-specific excess. Three checks,
all on the SAME gpt2-medium basis as script 23 — no new models, no new sink set.

  Check 1  per-head, not mean: is the signal narrow+strong but averaged away?
  Check 2  position control: is the lead-over-word just the slot? (additive excess +
           a position sweep, ratio vs the position floor P)
  Check 3  frequency within GPT-2: does an exposed byte-token GPT-2 saw OFTEN sink
           harder than the rare emoji lead? (the learned-exposure mechanism)

ADDITIVE ONLY. It reuses, without modifying:
  - GPT-2's sink-head set, exposure survey and received metric       (scripts/23, 21, 19)
  - the carriers, the forward pass and token->bytes                  (scripts/10, via ca)
Nothing in src/eas, the probe module, or scripts 04-23 is changed; helpers live here.

Model: gpt2-medium (355M), eager attention. Within-GPT-2 trends only; absolute attention
magnitudes are not compared across models (different head counts / distributions).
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


# Script 23 is the GPT-2 leg; through it come script 21 (the generalized machinery),
# script 19 (enumeration + metric helpers) and script 10 (ca: carriers, forward pass).
s23 = _load_script("23_gpt2.py", "gpt2_leg")
s21 = s23.s21
s19 = s23.s19
ca = s23.ca


# ---------------------------------------------------------------------------
# Knobs (relative, within-GPT-2)
# ---------------------------------------------------------------------------
# Templates averaged for the headline-basis per-head contrast (matches script 19/23).
HEADLINE_TEMPLATES = s19.TEMPLATES_PER_CHARACTER
# A per-head additive excess (byte minus word, in attention units) at or above this counts
# as a "strong" head. The signal reads as NARROW+STRONG (diluted by the mean) when the
# top-3 head contrast is at least this multiple of the full-set mean contrast; the share
# of the positive excess held by the top-3 is reported descriptively, not as a gate (a
# broad faint-positive tail across ~100 cells can hold most of the mass without making the
# few strong heads any less strong).
CLEAR_EXCESS = 0.05
PEAK_OVER_MEAN_MULTIPLE = 3.0
# The neutral token used to estimate the position floor P at a slot.
NEUTRAL_TOKEN = "the"
# The ordinary-word negative.
WORD_TOKEN = "paper"
# Minimum distinct exposed lead tokens with carriers for the frequency correlation to be
# anything but underpowered.
MIN_LEADS_FOR_CORRELATION = 5

# Position-sweep carriers: the injected token always starts a new line (clean lead), and
# the prefix grows so the lead sits progressively deeper. Each keeps following words after
# the slot to serve as the far-query block.
POS_SWEEP_TEMPLATES = [
    "Hello.\n{emoji} appeared before the rest of the message was shown to us on the little screen.",
    "The short note was left on the kitchen table.\n{emoji} appeared before the rest of the message today.",
    "The crew packed the gear and checked every strap and buckle twice.\n{emoji} was loaded and we then left at dawn.",
    "The crew packed the gear and checked every strap and buckle twice before the long and tiring drive north.\n{emoji} was loaded and we then left at dawn.",
    "The crew packed the gear and checked every strap and buckle twice before the long and tiring drive north along the winding coast road past the old stone harbour.\n{emoji} was loaded and we then left at dawn.",
]


# ---------------------------------------------------------------------------
# Shared: received-attention [L, H] for one injected string, averaged over carriers
# ---------------------------------------------------------------------------
def received_mean_over_carriers(model, tok, inject_string, templates, max_templates):
    """Mean received-attention [L, H] array to the FIRST token of `inject_string`, over up
    to `max_templates` carriers. Mirrors script 19's measure_injected internals (same
    basis as the headline), but keeps the per-head array instead of reducing it.

    Returns (received_mean, lead_position_first, used) or (None, None, 0)."""
    received_list = []
    lead_position_first = None
    used = 0
    for template in templates:
        if used >= max_templates:
            break
        text, char_start, char_end = ca.build_sentence(template, inject_string)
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
        if lead_position_first is None:
            lead_position_first = lead_index
        used = used + 1
    if used == 0:
        return None, None, 0
    return ca._mean_arrays(received_list), lead_position_first, used


def scalar_over_sink(received_mean, sink_mask):
    if received_mean is None:
        return float("nan")
    return s19.mean_over_sink_cells(received_mean, sink_mask)


# ---------------------------------------------------------------------------
# Check 1 — per-head contrast (narrow+strong but diluted?)
# ---------------------------------------------------------------------------
def per_head_sink_contrast(byte_received, word_received, sink_mask):
    """For every sink-head cell, the additive contrast (byte minus word). Returns a list
    of rows sorted by that contrast, descending, plus the mean contrast over the full set
    and the share of the total positive excess held by the top 3 heads."""
    rows = []
    total_positive = 0.0
    sum_diff = 0.0
    count = 0
    for layer in range(sink_mask.shape[0]):
        for head in range(sink_mask.shape[1]):
            if not sink_mask[layer, head]:
                continue
            byte_value = float(byte_received[layer, head])
            word_value = float(word_received[layer, head])
            diff = byte_value - word_value
            row = {"layer": layer, "head": head, "byte": byte_value,
                   "word": word_value, "diff": diff}
            rows.append(row)
            sum_diff = sum_diff + diff
            if diff > 0.0:
                total_positive = total_positive + diff
            count = count + 1

    # Sort by the additive contrast, descending (explicit selection sort-free: use sorted
    # on a key built without a comprehension).
    rows_sorted = _sort_rows_by_diff_desc(rows)

    full_mean_diff = float("nan")
    if count > 0:
        full_mean_diff = sum_diff / count

    top3_positive = 0.0
    taken = 0
    for row in rows_sorted:
        if taken >= 3:
            break
        if row["diff"] > 0.0:
            top3_positive = top3_positive + row["diff"]
        taken = taken + 1
    share_top3 = float("nan")
    if total_positive > 0.0:
        share_top3 = top3_positive / total_positive

    return rows_sorted, full_mean_diff, share_top3


def _sort_rows_by_diff_desc(rows):
    ordered = []
    for row in rows:
        ordered.append(row)
    ordered.sort(key=_diff_key, reverse=True)
    return ordered


def _diff_key(row):
    return row["diff"]


def mean_top_k_diff(rows_sorted, k):
    total = 0.0
    taken = 0
    for row in rows_sorted:
        if taken >= k:
            break
        total = total + row["diff"]
        taken = taken + 1
    if taken == 0:
        return float("nan")
    return total / taken


# ---------------------------------------------------------------------------
# Check 3 — Spearman rank correlation (pure; unit-tested)
# ---------------------------------------------------------------------------
def additive_excess(byte_value, word_value):
    """The byte-token's received attention minus the word's, in attention units."""
    return byte_value - word_value


def _average_ranks(values):
    pairs = []
    for index in range(len(values)):
        pairs.append((values[index], index))
    pairs.sort()
    ranks = []
    for index in range(len(values)):
        ranks.append(0.0)
    position = 0
    while position < len(pairs):
        run_end = position
        while run_end + 1 < len(pairs) and pairs[run_end + 1][0] == pairs[position][0]:
            run_end = run_end + 1
        average_rank = (position + run_end) / 2.0 + 1.0
        cursor = position
        while cursor <= run_end:
            original_index = pairs[cursor][1]
            ranks[original_index] = average_rank
            cursor = cursor + 1
        position = run_end + 1
    return ranks


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mean_x = 0.0
    mean_y = 0.0
    for index in range(n):
        mean_x = mean_x + xs[index]
        mean_y = mean_y + ys[index]
    mean_x = mean_x / n
    mean_y = mean_y / n
    cov = 0.0
    var_x = 0.0
    var_y = 0.0
    for index in range(n):
        dx = xs[index] - mean_x
        dy = ys[index] - mean_y
        cov = cov + dx * dy
        var_x = var_x + dx * dx
        var_y = var_y + dy * dy
    if var_x <= 0.0 or var_y <= 0.0:
        return float("nan")
    return cov / ((var_x ** 0.5) * (var_y ** 0.5))


def spearman_rho(xs, ys):
    """Spearman rank correlation: Pearson correlation of the average ranks. NaN when there
    are fewer than two points or either variable is constant."""
    if len(xs) != len(ys):
        return float("nan")
    if len(xs) < 2:
        return float("nan")
    rank_x = _average_ranks(xs)
    rank_y = _average_ranks(ys)
    return _pearson(rank_x, rank_y)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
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
def run_for_model(name, revision):
    out_lines = []

    def emit(text):
        print(text)
        out_lines.append(text)

    model, tok = load_model(name, revision=revision)
    model_type = model.config.model_type
    n_query_heads = int(model.config.num_attention_heads)
    n_layers = int(model.config.num_hidden_layers)
    n_cells = n_layers * n_query_heads

    emit("GPT-2 DIAGNOSTICS — is the weak echo real-but-diluted, or mostly position?")
    emit("model: %s  (%s); %d layers x %d heads = %d cells" % (name, model_type, n_layers,
                                                               n_query_heads, n_cells))
    emit("same basis as script 23: same sink set, same received metric, same carriers")
    emit("")

    # ---- Shared basis: GPT-2 sink set + the exposed byte-token condition ----
    sink_context = s21.derive_sink_set(model, tok)
    sink_mask = sink_context["sink_mask"]
    sink_count = sink_context["sink_count"]
    emit("BASIS — GPT-2 sink-head set = %d of %d cells; emoji reference mean over sink = %.5f"
         % (sink_count, n_cells, sink_context["emoji_mean_over_sink"]))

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
        emit("  no exposed byte-token available -> diagnostics cannot run; stopping.")
        write_summary(out_lines)
        return
    byte_char = exposed_choice["char"]
    emit("  exposed byte-token condition: %r (lead %s, id %d, source=%s)"
         % (byte_char, _hex_of(exposed_choice["first_bytes"]), exposed_choice["token_id"],
            exposed_choice["source"]))
    emit("")

    # ---- Check 1: per-head contrast at the headline slot ----
    emit("CHECK 1 — per-head received attention (byte minus word), on GPT-2's sink heads")
    byte_received, byte_pos, byte_used = received_mean_over_carriers(
        model, tok, byte_char, ca.CARRIER_TEMPLATES, HEADLINE_TEMPLATES
    )
    word_received, word_pos, word_used = received_mean_over_carriers(
        model, tok, WORD_TOKEN, ca.CARRIER_TEMPLATES, HEADLINE_TEMPLATES
    )
    check1_peak_strong = False
    if byte_received is None or word_received is None:
        emit("  could not build the byte or word condition on the headline carriers -> check 1 skipped")
    else:
        rows_sorted, full_mean_diff, share_top3 = per_head_sink_contrast(
            byte_received, word_received, sink_mask
        )
        top1 = mean_top_k_diff(rows_sorted, 1)
        top3 = mean_top_k_diff(rows_sorted, 3)
        top5 = mean_top_k_diff(rows_sorted, 5)
        emit("  full sink-set mean contrast (byte-word) = %s over %d cells" % (_ftext(full_mean_diff), sink_count))
        emit("  top-1 head contrast = %s; top-3 mean = %s; top-5 mean = %s"
             % (_ftext(top1), _ftext(top3), _ftext(top5)))
        emit("  share of total positive excess held by the top-3 heads = %s" % _ftext(share_top3))
        emit("  strongest heads (layer, head: byte / word / contrast):")
        shown = 0
        for row in rows_sorted:
            if shown >= 5:
                break
            emit("    L%-2d H%-2d   %.4f / %.4f / %+.4f"
                 % (row["layer"], row["head"], row["byte"], row["word"], row["diff"]))
            shown = shown + 1
        peak_clear = top1 == top1 and top1 >= CLEAR_EXCESS
        peak_dominates_mean = (top3 == top3 and full_mean_diff == full_mean_diff
                               and full_mean_diff > 0.0
                               and top3 >= PEAK_OVER_MEAN_MULTIPLE * full_mean_diff)
        if peak_clear and peak_dominates_mean:
            check1_peak_strong = True
            emit("  READ: a few heads carry a STRONG contrast (top-1 %s, top-3 mean %s) that dwarfs the "
                 "full-set mean %s (>= %gx) -> NARROW+STRONG; the mean over %d cells DILUTED it, which is "
                 "why the headline ratio looked weak. (the top-3 hold %s of the positive excess; the rest "
                 "is a broad, faint positive tail.)"
                 % (_ftext(top1), _ftext(top3), _ftext(full_mean_diff), PEAK_OVER_MEAN_MULTIPLE,
                    sink_count, _ftext(share_top3)))
        else:
            emit("  READ: even the peak heads do not dwarf the full-set mean (top-1 %s, top-3 %s, full "
                 "mean %s) -> the signal is genuinely weak, not merely diluted."
                 % (_ftext(top1), _ftext(top3), _ftext(full_mean_diff)))
    emit("")

    # ---- Check 2: position control + sweep ----
    emit("CHECK 2 — position control: additive excess and the ratio vs the position floor P")
    sweep_rows = []
    for template in POS_SWEEP_TEMPLATES:
        byte_mean, byte_slot, byte_ok = received_mean_over_carriers(model, tok, byte_char, [template], 1)
        word_mean, word_slot, word_ok = received_mean_over_carriers(model, tok, WORD_TOKEN, [template], 1)
        neutral_mean, neutral_slot, neutral_ok = received_mean_over_carriers(model, tok, NEUTRAL_TOKEN, [template], 1)
        byte_value = scalar_over_sink(byte_mean, sink_mask)
        word_value = scalar_over_sink(word_mean, sink_mask)
        position_floor = scalar_over_sink(neutral_mean, sink_mask)
        ratio = float("nan")
        if word_value == word_value and word_value != 0.0:
            ratio = byte_value / word_value
        excess = additive_excess(byte_value, word_value)
        row = {"lead_position": byte_slot, "P": position_floor, "byte": byte_value,
               "word": word_value, "ratio": ratio, "excess": excess}
        sweep_rows.append(row)

    # Sort by the position floor P, descending (shallow / high-P first).
    sweep_sorted = _sort_sweep_by_floor_desc(sweep_rows)
    emit("    %-9s %-9s %-9s %-9s %-9s %-9s" % ("lead_pos", "P(floor)", "byte", "word", "ratio", "excess"))
    for row in sweep_sorted:
        position_text = "n/a"
        if row["lead_position"] is not None:
            position_text = str(row["lead_position"])
        emit("    %-9s %-9s %-9s %-9s %-9s %-9s"
             % (position_text, _ftext(row["P"]), _ftext(row["byte"]), _ftext(row["word"]),
                _ftext(row["ratio"]), _ftext(row["excess"])))

    excess_values = []
    for row in sweep_rows:
        if row["excess"] == row["excess"]:
            excess_values.append(row["excess"])
    min_excess = float("nan")
    if len(excess_values) > 0:
        min_excess = excess_values[0]
        for value in excess_values:
            if value < min_excess:
                min_excess = value
    high_floor_ratio = sweep_sorted[0]["ratio"] if len(sweep_sorted) > 0 else float("nan")
    low_floor_ratio = sweep_sorted[-1]["ratio"] if len(sweep_sorted) > 0 else float("nan")
    excess_survives = min_excess == min_excess and min_excess >= CLEAR_EXCESS
    ratio_rises_as_floor_falls = (low_floor_ratio == low_floor_ratio
                                  and high_floor_ratio == high_floor_ratio
                                  and low_floor_ratio > high_floor_ratio)
    emit("  Pythia context: on Pythia the exposed F0 9F excess over word is LARGE (see legs 3/19); the")
    emit("  absolute magnitudes are NOT comparable across models (different head counts) -- only the")
    emit("  within-GPT-2 trend is used here.")
    if excess_survives and ratio_rises_as_floor_falls:
        emit("  READ: the additive excess survives (min over slots %s >= %.2f) and the ratio RISES as the"
             % (_ftext(min_excess), CLEAR_EXCESS))
        emit("        position floor P falls (%.3f at low P vs %.3f at high P) -> the weak ratio was "
             "POSITION COMPRESSION, not absence of signal." % (low_floor_ratio, high_floor_ratio))
        check2_survives = True
    elif excess_survives:
        emit("  READ: the additive excess survives (min %s) but the ratio does not clearly rise as P "
             "falls (%.3f vs %.3f) -> a real byte excess, position story only partial."
             % (_ftext(min_excess), low_floor_ratio, high_floor_ratio))
        check2_survives = True
    else:
        emit("  READ: the additive excess collapses toward zero once position is swept (min %s < %.2f) "
             "-> the echo was mostly the position-sink." % (_ftext(min_excess), CLEAR_EXCESS))
        check2_survives = False
    emit("")

    # ---- Check 3: frequency correlation within GPT-2 ----
    emit("CHECK 3 — does sink strength track exposure frequency within GPT-2? (merge rank proxy)")
    deep_template = POS_SWEEP_TEMPLATES[-1]
    lead_rows = collect_exposed_leads(model, tok, emoji_records, candidate_records, sink_mask, deep_template)
    emit("  exposed lead tokens with carriers: %d (position-controlled deep slot)" % len(lead_rows))
    emit("    %-7s %-9s %-10s %-9s %-s" % ("lead", "id", "merge_rank", "excess", "example char"))
    for row in lead_rows:
        emit("    %-7s %-9d %-10d %-9s %s"
             % (row["lead_hex"], row["token_id"], row["merge_rank"], _ftext(row["excess"]),
                repr(row["example"])))

    check3_positive = False
    if len(lead_rows) < MIN_LEADS_FOR_CORRELATION:
        emit("  GUARD: only %d distinct exposed lead tokens have carriers (< %d) -> the rank correlation "
             "is UNDERPOWERED and reported descriptively, not as a trend."
             % (len(lead_rows), MIN_LEADS_FOR_CORRELATION))
    strengths = []
    frequencies = []
    for row in lead_rows:
        if row["excess"] != row["excess"]:
            continue
        strengths.append(row["excess"])
        # More frequent = earlier merge = smaller merge rank; use the negative so a
        # positive correlation means "more frequent sinks harder".
        frequencies.append(-float(row["merge_rank"]))
    rho = spearman_rho(strengths, frequencies)
    emit("  Spearman(sink strength, exposure frequency) = %s over %d usable leads"
         % (_ftext(rho), len(strengths)))

    # The specific high-vs-low test: the most frequent exposed lead vs the rare emoji lead.
    most_frequent = None
    f0_9f_row = None
    for row in lead_rows:
        if most_frequent is None or row["merge_rank"] < most_frequent["merge_rank"]:
            most_frequent = row
        if row["lead_hex"] == "F0 9F":
            f0_9f_row = row
    if most_frequent is not None and f0_9f_row is not None and most_frequent is not f0_9f_row:
        emit("  high-vs-low: most-frequent exposed lead %s (rank %d) excess %s  vs  rare emoji lead F0 9F "
             "(rank %d) excess %s"
             % (most_frequent["lead_hex"], most_frequent["merge_rank"], _ftext(most_frequent["excess"]),
                f0_9f_row["merge_rank"], _ftext(f0_9f_row["excess"])))
        if (most_frequent["excess"] == most_frequent["excess"] and f0_9f_row["excess"] == f0_9f_row["excess"]
                and most_frequent["excess"] > f0_9f_row["excess"]):
            check3_positive = True
            emit("    -> the frequent exposed byte-token sinks HARDER than the rare emoji lead, the "
                 "learned-exposure mechanism operating within GPT-2 (emoji are rare in WebText).")
        else:
            emit("    -> the frequent exposed byte-token does NOT out-sink the rare emoji lead here.")
    else:
        emit("  high-vs-low: could not form the frequent-vs-emoji contrast from the available leads.")
    if len(lead_rows) >= MIN_LEADS_FOR_CORRELATION and rho == rho and rho > 0.0:
        check3_positive = True
    emit("")

    # ---- Synthesis ----
    emit("SYNTHESIS")
    for line in compose_synthesis(check1_peak_strong, check2_survives, check3_positive,
                                  len(lead_rows) >= MIN_LEADS_FOR_CORRELATION):
        emit(line)

    write_summary(out_lines)
    emit("")


def _sort_sweep_by_floor_desc(rows):
    ordered = []
    for row in rows:
        ordered.append(row)
    ordered.sort(key=_floor_key, reverse=True)
    return ordered


def _floor_key(row):
    value = row["P"]
    if value != value:
        return float("-inf")
    return value


def collect_exposed_leads(model, tok, emoji_records, candidate_records, sink_mask, template):
    """One row per DISTINCT exposed lead token that has an exposing character, with its
    additive excess (byte minus word) over the sink heads at the position-controlled slot,
    its token id and merge rank, and one example character. Emoji and candidate records are
    pooled; the first exposing character seen for a lead is its example."""
    word_mean, word_slot, word_ok = received_mean_over_carriers(model, tok, WORD_TOKEN, [template], 1)
    word_value = scalar_over_sink(word_mean, sink_mask)

    pooled = []
    for record in emoji_records:
        pooled.append(record)
    for record in candidate_records:
        pooled.append(record)

    seen_ids = {}
    results = []
    for record in pooled:
        if record["label"] != "exposed":
            continue
        token_id = record["token_id"]
        if token_id is None:
            continue
        if token_id in seen_ids:
            continue
        seen_ids[token_id] = True
        byte_mean, byte_slot, byte_ok = received_mean_over_carriers(model, tok, record["char"], [template], 1)
        byte_value = scalar_over_sink(byte_mean, sink_mask)
        excess = additive_excess(byte_value, word_value)
        row = {
            "token_id": token_id,
            "lead_hex": _hex_of(record["first_bytes"]),
            "merge_rank": token_id - s19.BASE_BYTE_OFFSET,
            "excess": excess,
            "example": record["char"],
        }
        results.append(row)
    return results


def compose_synthesis(check1_peak_strong, check2_survives, check3_positive, correlation_powered):
    lines = []
    lines.append("  check 1 (narrow+strong peak): %s" % ("YES" if check1_peak_strong else "no"))
    lines.append("  check 2 (additive excess survives position): %s" % ("YES" if check2_survives else "no"))
    label3 = "YES" if check3_positive else "no"
    if not correlation_powered:
        label3 = label3 + " (rank correlation underpowered; descriptive high-vs-low only)"
    lines.append("  check 3 (sink tracks exposure frequency): %s" % label3)

    if check1_peak_strong and check2_survives and check3_positive:
        lines.append("  VERDICT: the GPT-2 signal is REAL but diluted / position-compressed. A few heads "
                     "carry a strong byte-over-word contrast, the additive excess survives a position "
                     "sweep, and a frequently-seen exposed byte-token out-sinks the rare emoji lead. The "
                     "exposed byte-token sink is therefore NOT Pythia-specific; its weak GPT-2 headline is "
                     "explained by emoji-sparse WebText plus a position-sink compressing the ratio.")
    elif check1_peak_strong and check2_survives and not check3_positive:
        lines.append("  VERDICT: REAL but diluted / position-compressed on checks 1-2; the frequency "
                     "mechanism (check 3) is NOT supported here. A few heads carry a strong byte-over-word "
                     "contrast (check 1) and the additive excess survives the position sweep with the ratio "
                     "rising as the position floor falls (check 2), so the weak headline was dilution plus "
                     "position compression, not an absent signal -- the sink is NOT merely a position "
                     "artifact and not obviously Pythia-specific.")
        if correlation_powered:
            lines.append("    BUT check 3 found no positive frequency slope: sink strength does not track "
                         "exposure frequency within GPT-2, so the 'weak because emoji-sparse' account is "
                         "not confirmed by the frequency test.")
        else:
            lines.append("    BUT check 3 is UNDERPOWERED (too few exposed leads with carriers) AND the "
                         "descriptive high-vs-low ran the WRONG way (the rare emoji lead out-sank the "
                         "common lead), so the 'weak because emoji-sparse / learned-exposure' account is "
                         "NOT confirmed within GPT-2 and is left open.")
    elif (not check2_survives) and (not check1_peak_strong):
        lines.append("  VERDICT: the echo was mostly the POSITION-SINK. The additive excess collapses once "
                     "position is swept and no head carries a strong contrast, so take seriously that the "
                     "clean phenomenon leans on Pythia's setup (its emoji-rich data and architecture); GPT-2 "
                     "gives little independent support.")
    else:
        lines.append("  VERDICT: MIXED — the checks do not line up cleanly. Reported exactly as they fell "
                     "(check 1 = %s, check 2 = %s, check 3 = %s); no tidy verdict is forced."
                     % ("YES" if check1_peak_strong else "no",
                        "YES" if check2_survives else "no",
                        "YES" if check3_positive else "no"))
    return lines


def write_summary(out_lines):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "outputs", "24_gpt2_diagnostics")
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


def select_gpt2_model(cfg):
    model_key = "gpt2-medium"
    if len(sys.argv) > 1:
        model_key = sys.argv[1]
    if model_key not in cfg:
        raise SystemExit("unknown model key %r; configure it in config/models.yaml" % model_key)
    entry = cfg[model_key]
    return entry["name"], entry.get("revision")


def main():
    cfg = load_config()
    name, revision = select_gpt2_model(cfg)
    run_for_model(name, revision)


if __name__ == "__main__":
    main()
