"""Leg 29: put the three trigger controls on ONE metric for Table 3.

    python scripts/29_trigger_excess_share.py        # primary model (Pythia-410m)

Table 3 of the report mixed three different quantities: a received-attention ratio to
the whole emoji (meaning, leg 6), a received-attention ratio to the F0 9F lead (merging,
leg 19), and an excess-over-baseline share (rarity, leg 25). This leg recomputes the
meaning and merging controls on the SAME excess-over-baseline-share metric that leg 25
uses, so all three rows are apples-to-apples.

THE ONE METRIC (leg 25, mean pass)
  For a filler x, scored on the FIRST (lead) token it yields at the line-start slot,
  with received attention summed from a fixed far block and averaged over the carriers:

      mean_sink(x)   = mean over the 89/384 F0 9F sink-head cells of x's received attention
      excess(x)      = mean_sink(x) - mean_sink(common_word)
      excess_share(x)= excess(x) / excess(byte_token)

  common_word is leg 25's frequency-ordered most-common complete word; byte_token is the
  clean exposed F0 9F emoji lead. This reproduces leg 25's rare-word share
  0.0152 / 0.4996 = 0.0305 as a sanity check before any new number is computed.

COMPARABILITY (all three on ONE definition)
  Same sink set (s21.derive_sink_set, 89/384), same common-word baseline, same carriers
  and far block, same lead-token scoring (s24.received_mean_over_carriers /
  s24.scalar_over_sink) for every filler. Nothing is reused from leg 6's or leg 19's own
  (different) construction; the meaning and merging fillers are re-measured here on the
  leg-25 definition.

ADDITIVE ONLY. Reuses, read-only: script 25 (and 24/23/21/19/10 beneath it) and the
f0-control stimulus file for the same-lead non-emoji set. Nothing else is changed.
"""
import importlib.util
import os
import sys

from _bootstrap import ROOT, load_config

from eas import load_model

import yaml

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


s25 = _load_script("25_rarity_dissociation.py", "rarity_dissociation")
s24 = s25.s24
s21 = s25.s21
s19 = s25.s19
ca = s25.ca


# The same-lead non-emoji characters (meaning control): non-emoji characters whose first
# token is the F0 9F lead, read from the f0-control stimulus file (leg 6's set).
F0_CONTROL_STIMULI = os.path.join(ROOT, "config", "f0_control_stimuli.yaml")
E1_GROUP_KEY = "E1_f0_9f_nonemoji"

# The merging control: a real character whose F0 lead stays a bare, unmerged single byte.
BARE_BYTE_CHARACTER = s19.RARE_SMP_CHARACTER[0]
BARE_BYTE_NAME = s19.RARE_SMP_CHARACTER[1]

# Numbers from leg 25 that this leg must reproduce before trusting any new value.
EXPECTED_BYTE_EXCESS = 0.4996
EXPECTED_RARE_EXCESS = 0.0152
EXPECTED_RARE_SHARE = 0.0305
SANITY_TOLERANCE = 0.01


def load_same_lead_nonemoji_chars():
    """Return the list of (char, name) for the same-lead non-emoji control group."""
    handle = open(F0_CONTROL_STIMULI, encoding="utf-8")
    try:
        data = yaml.safe_load(handle)
    finally:
        handle.close()
    group = data["groups"][E1_GROUP_KEY]
    pairs = []
    for item in group["items"]:
        character = item["char"]
        name = item.get("name", "")
        pairs.append((character, name))
    return pairs


def mean_of(values):
    total = 0.0
    count = 0
    for value in values:
        if value == value:
            total = total + value
            count = count + 1
    if count == 0:
        return float("nan")
    return total / count


def measure_mean_sink(model, tok, inject_string, sink_mask):
    """mean_sink(x): mean received attention over the sink cells for the lead token of
    `inject_string`, on the leg-25 carriers/far-block. Returns float or nan if it never
    lands."""
    record = s25.measure_condition(model, tok, inject_string, sink_mask, None)
    if record is None:
        return float("nan")
    return record["mean_sink"]


def select_reference_tokens(model, tok, sink_mask):
    """Reproduce leg 25's exposed byte-token and its frequency-matched common/rare words,
    using leg 25's own selection helpers so the baseline and byte-token match exactly.
    Returns a dict with the byte character, the common word, the rare word."""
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
        return None

    complete_words = s25.enumerate_complete_words(tok, s25.MIN_WORD_LEN)
    rare_text, rare_id = s25.pick_rare_word(model, tok, complete_words, exposed_choice["token_id"], fixed_template)
    common_text, common_id = s25.pick_common_word(model, tok, complete_words, fixed_template)
    if rare_text is None or common_text is None:
        return None

    reference = {
        "byte_char": exposed_choice["char"],
        "byte_id": exposed_choice["token_id"],
        "first_bytes": exposed_choice["first_bytes"],
        "common_text": common_text,
        "rare_text": rare_text,
    }
    return reference


def run(emit):
    cfg = load_config()
    name = cfg["primary"]["name"]
    revision = cfg["primary"].get("revision")
    model, tok = load_model(name, revision=revision)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    n_cells = n_layers * n_heads

    emit("TABLE 3 ON ONE METRIC — excess-over-baseline share of received attention")
    emit("model = %s   (sink set, baseline, carriers and lead-token scoring all from leg 25)" % name)

    sink_context = s21.derive_sink_set(model, tok)
    sink_mask = sink_context["sink_mask"]
    sink_count = sink_context["sink_count"]
    emit("")
    emit("  sink-head set = %d of %d cells" % (sink_count, n_cells))

    reference = select_reference_tokens(model, tok, sink_mask)
    if reference is None:
        emit("  could not reproduce the leg-25 byte-token / baseline selection; stopping.")
        return

    # ---- baseline, byte-token and rare word on this metric (the leg-25 sanity anchor) ----
    common_mean = measure_mean_sink(model, tok, reference["common_text"], sink_mask)
    byte_mean = measure_mean_sink(model, tok, reference["byte_char"], sink_mask)
    rare_mean = measure_mean_sink(model, tok, reference["rare_text"], sink_mask)
    byte_excess = byte_mean - common_mean
    rare_excess = rare_mean - common_mean
    rare_share = float("nan")
    if byte_excess != 0.0 and byte_excess == byte_excess:
        rare_share = rare_excess / byte_excess

    emit("")
    emit("  reference tokens: byte-token %r (id %d, lead %s); common word %r; rare word %r"
         % (reference["byte_char"], reference["byte_id"],
            _hex_of(reference["first_bytes"]), reference["common_text"], reference["rare_text"]))
    emit("  mean_sink: common %.4f, byte-token %.4f, rare word %.4f" % (common_mean, byte_mean, rare_mean))

    emit("")
    emit("  SANITY (reproduce leg 25 before computing anything new):")
    emit("    byte excess   = %.4f - %.4f = %.4f   (leg 25: %.4f)"
         % (byte_mean, common_mean, byte_excess, EXPECTED_BYTE_EXCESS))
    emit("    rare  excess  = %.4f - %.4f = %.4f   (leg 25: %.4f)"
         % (rare_mean, common_mean, rare_excess, EXPECTED_RARE_EXCESS))
    emit("    rare share    = %.4f / %.4f = %.4f   (leg 25: %.4f)"
         % (rare_excess, byte_excess, rare_share, EXPECTED_RARE_SHARE))
    sane = (abs(byte_excess - EXPECTED_BYTE_EXCESS) <= SANITY_TOLERANCE
            and abs(rare_excess - EXPECTED_RARE_EXCESS) <= SANITY_TOLERANCE
            and abs(rare_share - EXPECTED_RARE_SHARE) <= SANITY_TOLERANCE)
    emit("    metric matched leg 25? %s" % ("YES" if sane else "NO -- investigate before trusting new numbers"))
    if not sane:
        emit("    [stop] the metric does not reproduce leg 25; new numbers would not be comparable.")
        return

    # ---- meaning control: same-lead non-emoji characters, on this metric ----
    same_lead_chars = load_same_lead_nonemoji_chars()
    meaning_means = []
    meaning_landed = 0
    for character, name_of_char in same_lead_chars:
        value = measure_mean_sink(model, tok, character, sink_mask)
        if value == value:
            meaning_means.append(value)
            meaning_landed = meaning_landed + 1
    meaning_mean = mean_of(meaning_means)
    meaning_excess = meaning_mean - common_mean
    meaning_share = float("nan")
    if byte_excess != 0.0 and byte_excess == byte_excess:
        meaning_share = meaning_excess / byte_excess

    # ---- merging control: the bare, unmerged F0 byte, on this metric ----
    merging_mean = measure_mean_sink(model, tok, BARE_BYTE_CHARACTER, sink_mask)
    merging_excess = merging_mean - common_mean
    merging_share = float("nan")
    if byte_excess != 0.0 and byte_excess == byte_excess:
        merging_share = merging_excess / byte_excess

    emit("")
    emit("  NEW NUMBERS (same metric):")
    emit("    meaning control: %d of %d same-lead non-emoji chars landed; mean_sink %.4f"
         % (meaning_landed, len(same_lead_chars), meaning_mean))
    emit("    merging control: bare F0 byte from %r; mean_sink %.4f" % (BARE_BYTE_NAME, merging_mean))

    emit("")
    emit("  TABLE 3 (one metric: excess-over-baseline share of received attention)")
    emit("    %-26s %-14s %-24s" % ("control / filler", "excess_share", "numerator / denominator"))
    emit("    %-26s %-14s %-24s"
         % ("meaning (same-lead)", _share_text(meaning_share), "%.4f / %.4f" % (meaning_excess, byte_excess)))
    emit("    %-26s %-14s %-24s"
         % ("merging (bare F0)", _share_text(merging_share), "%.4f / %.4f" % (merging_excess, byte_excess)))
    emit("    %-26s %-14s %-24s"
         % ("rarity (matched word)", _share_text(rare_share), "%.4f / %.4f" % (rare_excess, byte_excess)))

    # ---- verdict check against the original yes / yes / no ----
    high = s25.HIGH_FRACTION
    low = s25.LOW_FRACTION
    meaning_sinks = meaning_share == meaning_share and meaning_share >= high
    merging_sinks = merging_share == merging_share and merging_share >= high
    rarity_flat = rare_share == rare_share and rare_share < low
    emit("")
    emit("  VERDICT CHECK (sink if share >= %.2f; flat if < %.2f):" % (high, low))
    emit("    meaning sinks? %s   merging sinks? %s   rarity flat? %s"
         % (_yesno(meaning_sinks), _yesno(merging_sinks), _yesno(rarity_flat)))
    unchanged = meaning_sinks and merging_sinks and rarity_flat
    if unchanged:
        emit("    original yes / yes / no verdict UNCHANGED on the one metric.")
    else:
        emit("    *** VERDICT CHANGED on the one metric -- see the shares above; do NOT smooth over. ***")

    emit("")
    emit("  CAPTION LINE:")
    emit("    Metric: excess_share = (mean_sink(filler) - mean_sink(common word)) / "
         "(mean_sink(byte-token) - mean_sink(common word)); mean_sink is received attention")
    emit("    summed over a fixed 64-token far block, averaged over the carriers, meaned over the")
    emit("    %d of %d F0 9F sink-head cells; common word %r is the baseline; byte-token is the clean"
         % (sink_count, n_cells, reference["common_text"]))
    emit("    exposed F0 9F emoji lead %r." % reference["byte_char"])


def _share_text(value):
    if value != value:
        return "n/a"
    return "%.4f" % value


def _yesno(flag):
    if flag:
        return "YES"
    return "NO"


def _hex_of(raw_bytes):
    parts = []
    for value in raw_bytes:
        parts.append("%02X" % value)
    return " ".join(parts)


def main():
    out_lines = []

    def emit(text):
        print(text)
        out_lines.append(text)

    run(emit)

    out_dir = os.path.join(ROOT, "outputs", "29_trigger_excess_share")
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
    print("\n  summary written to %s" % path)


if __name__ == "__main__":
    main()
