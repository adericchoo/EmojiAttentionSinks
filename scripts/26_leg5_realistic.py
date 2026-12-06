"""Leg: Leg-5-realistic — does causal idleness hold on the SPACE-MERGED emoji lead?

    python scripts/26_leg5_realistic.py              # primary model (Pythia-410m)

Leg 5 (script 10) measured "sink-head attention to the emoji lead is causally idle" on
the clean NEWLINE-initial token (id 14931, bytes `F0 9F`). Real text puts an emoji after a
SPACE, mid-line, which byte-level BPE fuses into a different lead token — id 22692
(`␣F0 9F`, the lead for most group-A emoji) or id 49042 (`␣F0 9F 98`, for a few). A quick
probe already showed id 22692 IS a sink (NARROW, ~14% weaker than the clean lead). This
leg asks whether the CAUSAL result replicates: block sink-head attention to the
space-merged lead and see whether it is idle, like the clean lead.

CONSTRUCTION
  - Carriers place the emoji after a SPACE, MID-LINE, with real following words after it
    (no leading newline). The lead token is therefore the space-merged fragment.
  - The emoji's lead token id is read from each clean capture and the stimuli are GROUPED
    by it: the primary pass is the largest group (expected id 22692, 8 emoji); any other
    lead id (expected 49042, the 😀/😤 family) is a SECONDARY, separately-reported pass.
    The two are never mixed.

METHOD (reuses script 10 / src/eas READ-ONLY; nothing there is modified)
  - ADDITIVE: this new file imports script 10 (`ca`) and reuses its EdgeController, the
    patched GPT-NeoX `_attn`, the value-overwrite hook, the loss split, sink_head_mask,
    the random/ordinary-key controls, and the intervention validation unchanged.
  - A local `prepare_stimulus_space` replaces ONLY script 10's F0-9F-only lead guard with
    a space-merged guard (lead bytes must be `20 F0 9F...`); the record it returns has the
    SAME shape script 10's helpers expect, with "f0_index" = the space-merged lead index.
  - The sink-head set is RE-DERIVED on the space-merged lead per group, using the same
    > SINK_HEAD_RATIO received-attention rule — NOT the 89/384 set from the clean lead.
  - Four conditions per stimulus, ΔL split by continuation bytes vs following words:
      1. edge-ablate the space-merged lead in its sink heads   (the main test — idle?)
      2. random non-sink control (matched count, RANDOM_DRAWS draws)
      3. ordinary-key control (an ordinary following-word key in the same sink heads)
      4. value-ablation (overwrite the lead's value with the ordinary-token mean)

Model: Pythia-410m (GPT-NeoX). The edge patch is NeoX-specific; other families print
"unsupported", exactly as script 10 does.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config, select_model

import numpy as np

from eas import capture_attention, load_model
from eas.span import SpanNotFound

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_causal_ablation_module():
    """Import script 10 by path (its name begins with a digit). Through it come script
    06 (byte tagging), c2.tokaudit (token_bytes), and eas — the exact leg-5 machinery."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "10_causal_ablation.py")
    spec = importlib.util.spec_from_file_location("causal_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ca = _load_causal_ablation_module()


# ---------------------------------------------------------------------------
# Realistic carriers: the emoji sits MID-LINE after a space (no newline), with real
# following words after it, so byte-level BPE fuses the space onto the emoji's lead.
# {emoji} is the only slot; a space always precedes it.
# ---------------------------------------------------------------------------
CARRIER_TEMPLATES_SPACE = [
    "The crew finished packing the gear and {emoji} was loaded onto the truck by dawn.",
    "My sister wrote a short note on the card and {emoji} meant we should call her soon.",
    "The teacher paused by the board and {emoji} was the answer the whole class had missed.",
    "He opened the box and looked inside and {emoji} sat on top of the folded old papers.",
    "The message arrived during lunch and {emoji} appeared right before the rest of the text.",
    "She sketched a few shapes in her notebook and {emoji} stood out among the plain drawings.",
    "The sign by the road was easy to read and {emoji} marked the turn toward the new bridge.",
    "They decorated the hall for the party and {emoji} hung above the door for all to see.",
    "I scrolled back through the old chat log and {emoji} was the first thing he sent that week.",
    "The report had a small mark in the margin and {emoji} flagged the line the editor fixed.",
]

# The clean-lead Leg-5 reference (continuation-byte mean Δ-loss, from the saved
# outputs/logs/leg5_causal_ablation_pythia410m.txt) — printed beside the realistic numbers.
LEG5_CLEAN_REFERENCE = {
    "sink": -0.1640,
    "random": +1.0319,
    "ordinary": +0.0000,
    "value": +3.8529,
}


# ---------------------------------------------------------------------------
# Output buffer: everything emitted is both printed and saved to summary.txt
# ---------------------------------------------------------------------------
class Emit:
    def __init__(self):
        self.lines = []

    def __call__(self, line=""):
        print(line)
        self.lines.append(line)

    def write(self, path):
        directory = os.path.dirname(path)
        if not os.path.isdir(directory):
            os.makedirs(directory)
        with open(path, "w", encoding="utf-8") as handle:
            for line in self.lines:
                handle.write(line + "\n")


# ---------------------------------------------------------------------------
# One realistic (space-merged) stimulus. Mirrors ca.prepare_stimulus but swaps the
# F0-9F-only lead guard for a space-merged guard; the record shape is identical, so
# every reused script-10 helper (delta_loss_for_condition, mean_ablation_delta,
# validate_intervention) works unchanged with "f0_index" = the space-merged lead.
# ---------------------------------------------------------------------------
def prepare_stimulus_space(model, tok, template, emoji):
    text, char_start, char_end = ca.build_sentence(template, emoji)
    cap = capture_attention(model, tok, text)

    try:
        span = ca.locate_emoji_span(tok, cap, char_start, char_end, emoji)
    except SpanNotFound as error:
        print(f"  [skip] {emoji!r}: {error}")
        return None

    lead_index = span.token_indices[0]
    lead_id = int(cap.input_ids[lead_index])
    raw_bytes = ca.token_bytes(tok, lead_id)
    # The realistic lead must be the space-merged F0 9F fragment: bytes 20 F0 9F...
    if len(raw_bytes) < 3 or raw_bytes[0] != 0x20 or raw_bytes[1] != 0xF0 or raw_bytes[2] != 0x9F:
        printable = " ".join("%02X" % b for b in raw_bytes)
        print(f"  [skip] {emoji!r}: lead bytes '{printable}' are not '20 F0 9F...' "
              "(not a space-merged F0 9F lead)")
        return None

    if span.end >= cap.n:
        print(f"  [skip] {emoji!r}: no following-word tokens after the emoji span")
        return None

    classes = ca.position_classes(cap, span, lead_index)
    following_key = span.end
    query_indices = []
    for position in range(span.end, cap.n):
        query_indices.append(position)

    enc = tok(text, return_tensors="pt")
    logits, attentions = ca.forward_logits_and_attention(model, enc)
    clean_loss = ca.per_token_loss(logits, cap.input_ids)

    emoji_received = ca.received_to_key(attentions, lead_index, query_indices)
    baseline_list = []
    for position in query_indices:
        baseline_list.append(
            ca.received_to_key(attentions, position, ca._without(query_indices, position))
        )
    baseline_received = ca._mean_arrays(baseline_list)

    record = {
        "emoji": emoji,
        "text": text,
        "enc": enc,
        "input_ids": cap.input_ids,
        "f0_index": lead_index,
        "following_key": following_key,
        "query_indices": query_indices,
        "classes": classes,
        "clean_loss": clean_loss,
        "clean_attentions": attentions,
        "emoji_received": emoji_received,
        "baseline_received": baseline_received,
        "n_continuation": ca._class_count(classes, ca.CLASS_CONTINUATION),
        "n_following": ca._class_count(classes, ca.CLASS_FOLLOWING),
        "lead_id": lead_id,
        "lead_bytes": raw_bytes,
    }
    return record


def _lead_label(raw_bytes):
    """'20 F0 9F' etc., the readable byte string of a space-merged lead."""
    return " ".join("%02X" % b for b in raw_bytes)


# ---------------------------------------------------------------------------
# Run the four conditions for ONE group (one space-merged lead id), re-deriving the
# sink-head set on that group. Returns a result dict (or an error dict).
# ---------------------------------------------------------------------------
def run_group(model, tok, arch, controller, records):
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch
    n_cells = n_layers * n_heads

    emoji_received_list = []
    baseline_received_list = []
    for record in records:
        emoji_received_list.append(record["emoji_received"])
        baseline_received_list.append(record["baseline_received"])
    emoji_received_mean = ca._mean_arrays(emoji_received_list)
    baseline_received_mean = ca._mean_arrays(baseline_received_list)
    sink_mask = ca.sink_head_mask(emoji_received_mean, baseline_received_mean, ca.SINK_HEAD_RATIO)
    sink_count = ca.count_true(sink_mask)
    if sink_count == 0:
        return {"error": "no sink heads identified on this lead", "sink_count": 0, "n_cells": n_cells}

    random_masks = []
    for draw in range(ca.RANDOM_DRAWS):
        random_masks.append(ca.random_nonsink_mask(sink_mask, sink_count, ca.RANDOM_SEED + draw))

    sink_deltas = []
    random_deltas = []
    ordinary_deltas = []
    mean_deltas = []
    validation_summary = None

    for record in records:
        sink_delta, ablated_attentions = ca.delta_loss_for_condition(
            model, record, controller, record["f0_index"], sink_mask
        )
        sink_deltas.append(sink_delta)
        if validation_summary is None:
            validation_summary = ca.validate_intervention(
                record, record["clean_attentions"], ablated_attentions, sink_mask
            )

        random_deltas.append(ca._mean_random_delta(model, record, controller, random_masks))

        ordinary_delta, _ = ca.delta_loss_for_condition(
            model, record, controller, record["following_key"], sink_mask
        )
        ordinary_deltas.append(ordinary_delta)

        mean_deltas.append(ca.mean_ablation_delta(model, record, arch))

    rows = {
        "sink": ca.summarise_condition("sink heads (lead)", sink_deltas),
        "random": ca.summarise_condition("random heads (lead)", random_deltas),
        "ordinary": ca.summarise_condition("sink heads (ordinary key)", ordinary_deltas),
        "value": ca.summarise_condition("mean-ablation (value)", mean_deltas),
    }
    return {
        "rows": rows,
        "sink_count": sink_count,
        "n_cells": n_cells,
        "validation": validation_summary,
    }


# A "hurts" verdict is only read when the group has at least this many stimuli AND the
# sink-ablation mean exceeds its own std (i.e. it is distinguishable from zero); otherwise
# the group is called INCONCLUSIVE rather than forced, matching legs 21/24.
MIN_STIMULI_FOR_VERDICT = 3


# ---------------------------------------------------------------------------
# Data-driven auto-read for one group
# ---------------------------------------------------------------------------
def auto_read(rows, n_stimuli):
    """Return (verdict, explanation) from the four conditions. The continuation-byte
    column carries the headline, as in Leg 5."""
    sink_cont = rows["sink"]["continuation_mean"]
    sink_std = rows["sink"]["continuation_std"]
    random_cont = rows["random"]["continuation_mean"]
    value_cont = rows["value"]["continuation_mean"]

    small = ca.NEGLIGIBLE_DELTA * 10  # the same "near-zero" band script 10's synthesis uses
    idle = sink_cont == sink_cont and abs(sink_cont) <= small
    value_matters = value_cont == value_cont and value_cont > small
    random_hurts = (
        random_cont == random_cont
        and sink_cont == sink_cont
        and random_cont > sink_cont + ca.NEGLIGIBLE_DELTA
    )
    # Is a positive sink effect reliably above zero, or noise?
    reliable = (
        n_stimuli >= MIN_STIMULI_FOR_VERDICT
        and sink_std == sink_std
        and abs(sink_cont) > sink_std
    )

    if idle and value_matters and random_hurts:
        return ("REPLICATES", "sink-head ablation is near-idle, value-ablation hurts "
                "continuation, and random non-sink heads hurt more — the Leg-5 causal story "
                "holds on the ecologically-dominant space-merged lead; the newline "
                "construction was not driving it.")
    if sink_cont == sink_cont and sink_cont > small:
        if reliable:
            return ("CONSTRUCTION-SENSITIVE", "sink-head ablation now HURTS continuation on "
                    "the space-merged lead, reliably above zero — the causal idleness was at "
                    "least partly specific to the clean newline lead.")
        return ("INCONCLUSIVE", f"sink-head ablation is {sink_cont:+.4f} on continuation but "
                f"with std {sink_std:.4f} over {n_stimuli} stimulus(es) the effect is within "
                "one standard deviation of zero (underpowered); no construction-sensitivity "
                "claim is made.")
    return ("MIXED", "the four conditions do not fit a tidy verdict; read the table "
            "(exact numbers only, no forced conclusion).")


# ---------------------------------------------------------------------------
# Reporting for one group
# ---------------------------------------------------------------------------
def report_group(emit, title, lead_id, lead_bytes, group_records, result):
    emit("")
    emit("=" * 78)
    emit(f"{title}  (lead id {lead_id}, bytes '{_lead_label(lead_bytes)}')")
    emit("=" * 78)
    glyphs = ""
    for record in group_records:
        glyphs = glyphs + record["emoji"]
    emit(f"  {len(group_records)} stimuli: {glyphs}")

    if "error" in result:
        emit(f"  [no result] {result['error']}")
        return None

    rows = result["rows"]
    sink_count = result["sink_count"]
    n_cells = result["n_cells"]
    emit(f"  re-derived sink-head set ON THIS LEAD = {sink_count} of {n_cells} cells "
         f"(received > {ca.SINK_HEAD_RATIO:g}x ordinary baseline)")

    validation = result["validation"]
    if validation is not None:
        emit(f"  intervention check: weight to the lead key on SINK heads "
             f"{validation['sink_clean']:.4f} -> {validation['sink_ablated']:.4f} (target ~0); "
             f"non-sink heads above layer {validation['first_layer']} unchanged "
             f"(max |change| {validation['upstream_max_abs_change']:.2e}); downstream cascade "
             f"max |change| {validation['downstream_max_abs_change']:.2e} (expected).")

    emit("")
    header = (f"  {'condition':26} {'continuation bytes':>22} {'following words':>20} "
              f"{'clean-lead cont':>16}")
    emit(header)
    emit("  " + "-" * (len(header) - 2))
    order = [
        ("sink", "sink heads (lead)"),
        ("random", "random non-sink (lead)"),
        ("ordinary", "sink heads (ord. key)"),
        ("value", "mean-ablation (value)"),
    ]
    for key, label in order:
        row = rows[key]
        cont = f"{row['continuation_mean']:+.4f} ({row['continuation_std']:.4f})"
        foll = f"{row['following_mean']:+.4f} ({row['following_std']:.4f})"
        reference = "%+.4f" % LEG5_CLEAN_REFERENCE[key]
        emit(f"  {label:26} {cont:>22} {foll:>20} {reference:>16}")

    verdict, explanation = auto_read(rows, len(group_records))
    emit("")
    emit(f"  READ: {verdict}")
    emit(f"    {explanation}")
    return verdict


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_for_model(emit, name, revision):
    model, tok = load_model(name, revision=revision)
    arch = ca.model_arch(model)
    model_type = arch[0]

    emit("")
    emit(f"LEG 5-REALISTIC — causal idleness on the SPACE-MERGED emoji lead  —  {name}  ({model_type})")
    emit("emoji placed mid-line after a space (realistic); block attention to the merged lead key;")
    emit("Delta next-token loss split by target: continuation bytes vs following words")

    if model_type != "gpt_neox":
        emit(f"  [unsupported] the edge-ablation patch is GPT-NeoX-specific; {model_type!r} is not run.")
        return

    controller = ca.install_edge_patch(model)

    # ---- Phase 1: clean passes over the group-A emoji, grouped by space-merged lead id ----
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    template_index = 0
    records = []
    for item in emoji_items:
        emoji = item["emoji"]
        template = CARRIER_TEMPLATES_SPACE[template_index % len(CARRIER_TEMPLATES_SPACE)]
        template_index = template_index + 1
        record = prepare_stimulus_space(model, tok, template, emoji)
        if record is not None:
            records.append(record)

    if len(records) == 0:
        emit("  no space-merged stimulus could be prepared; nothing to run.")
        return

    groups = {}
    group_order = []
    for record in records:
        lead_id = record["lead_id"]
        if lead_id not in groups:
            groups[lead_id] = []
            group_order.append(lead_id)
        groups[lead_id].append(record)

    # Primary = the largest group; ties broken by lead id for determinism.
    ordered_ids = sorted(group_order, key=lambda k: (-len(groups[k]), k))

    emit("")
    emit(f"  prepared {len(records)} space-merged stimuli across {len(ordered_ids)} lead id(s):")
    for lead_id in ordered_ids:
        sample = groups[lead_id][0]
        emit(f"    lead id {lead_id} (bytes '{_lead_label(sample['lead_bytes'])}'): "
             f"{len(groups[lead_id])} emoji")

    # ---- Phase 2: run each group (primary first) ----
    for position in range(len(ordered_ids)):
        lead_id = ordered_ids[position]
        group_records = groups[lead_id]
        if position == 0:
            title = "PRIMARY PASS"
        else:
            title = "SECONDARY PASS"
        if len(group_records) < 2:
            # std over <2 stimuli is undefined; run anyway but flag it.
            emit("")
            emit(f"  NOTE: {title.lower()} (lead id {lead_id}) has only {len(group_records)} "
                 "stimulus — std is undefined and the read is weak.")
        result = run_group(model, tok, arch, controller, group_records)
        sample = group_records[0]
        report_group(emit, title, lead_id, sample["lead_bytes"], group_records, result)

    emit("")
    emit("  Reference: clean NEWLINE lead (id 14931, Leg 5) continuation means — "
         "sink -0.1640, random +1.0319, ordinary +0.0000, value +3.8529.")


def main():
    cfg = load_config()
    name, revision = select_model(cfg)
    emit = Emit()
    run_for_model(emit, name, revision)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "outputs", "26_leg5_realistic", "summary.txt")
    emit.write(out_path)
    print(f"\n  summary written to {out_path}")


if __name__ == "__main__":
    main()
