"""Script 17 (reviewer fix): loss-normalization + entropy audit of the leg-10 ablations.

    python scripts/17_loss_normalization.py            # Pythia-410M

Re-reports the ablation loss changes so the magnitudes are interpretable. Reuses the
leg-10 (script 10) ablations:
  - sink-head attention ablation  (block the F0 9F key in the sink heads)
  - value ablation                (overwrite the F0 9F value with the ordinary mean)
  - ordinary-head ablation        (block the F0 9F key in matched random non-sink heads)
For each, Delta-loss under FOUR normalizations:
  1. whole-sequence mean
  2. post-emoji-window mean   (the W tokens right after the F0 9F lead)
  3. continuation-bytes-only mean
  4. following-words-only mean
Also the CLEAN per-position-class conditional entropy (continuation vs following vs
prefix) — UTF-8 continuation bytes are restricted to 0x80-0xBF, so they are expected
to be low-entropy.

READ: how much of the big value-ablation number is concentrated on the few low-entropy
continuation bytes, and WHICH normalization each headline figure uses (so no claim
rests on an unstated denominator).

ADDITIVE. Imports script 10 (ablation machinery) and, through it, 08's value hooks and
model_arch. GPT-NeoX only. F0 9F id read live from the tokenizer (script 10's rule).
"""
import importlib.util
import math
import os
import sys
import time

from _bootstrap import ROOT, load_config

import numpy as np
import torch
from eas import load_model
from eas.span import SpanNotFound

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_script(filename, name):
    path = os.path.join(ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


abl = _load_script("10_causal_ablation.py", "causal_ablation")

OUT_DIR = os.path.join(ROOT, "outputs", "17_loss_normalization")
POST_EMOJI_WINDOW = 6   # tokens after the F0 9F lead counted as the "post-emoji window"
RANDOM_SEED = 20240501


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


# ---------------------------------------------------------------------------
# Per-position delta loss for each ablation condition
# ---------------------------------------------------------------------------
def edge_ablation_losses(model, record, controller, key_index, head_flags):
    """Per-token ablated loss for an attention-edge ablation (sink or random heads)."""
    controller.set_mask(key_index, head_flags)
    logits, _ = abl.forward_logits_and_attention(model, record["enc"])
    controller.clear()
    return abl.per_token_loss(logits, record["input_ids"])


def value_ablation_losses(model, record, arch):
    """Per-token ablated loss when the F0 9F VALUE is overwritten with the ordinary
    mean (same mechanism as script 10's mean_ablation_delta, but kept per-position)."""
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch
    values_store = abl.capture_values_neox(model, record["enc"], n_layers, n_heads, head_dim)
    mean_value = abl.mean_value_over_positions(
        values_store, record["query_indices"], n_layers, n_heads, head_dim
    )
    handles = []
    for layer_index in range(n_layers):
        module = model.gpt_neox.layers[layer_index].attention.query_key_value
        hook = abl._neox_value_overwrite_hook(
            record["f0_index"], mean_value, layer_index, n_heads, head_dim
        )
        handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            out = model(**record["enc"], use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    logits = out.logits[0].detach().to("cpu", torch.float32)
    return abl.per_token_loss(logits, record["input_ids"])


# ---------------------------------------------------------------------------
# Normalizations: aggregate per-position deltas four ways
# ---------------------------------------------------------------------------
def span_end_from_classes(classes):
    """First position tagged 'following' (== the emoji span end), else len(classes)."""
    for position in range(len(classes)):
        if classes[position] == abl.CLASS_FOLLOWING:
            return position
    return len(classes)


def position_delta(clean_loss, ablated_loss):
    """ablated - clean per position; NaN where either is NaN."""
    deltas = []
    for position in range(len(clean_loss)):
        c = clean_loss[position]
        a = ablated_loss[position]
        if c != c or a != a:
            deltas.append(float("nan"))
        else:
            deltas.append(a - c)
    return deltas


def _mean_over(deltas, positions):
    total = 0.0
    count = 0
    for position in positions:
        value = deltas[position]
        if value == value:
            total = total + value
            count = count + 1
    if count == 0:
        return float("nan")
    return total / count


def four_normalizations(deltas, classes, f0_index):
    """Mean delta under the four denominators. Returns a dict."""
    n = len(deltas)
    whole = []
    for position in range(n):
        whole.append(position)
    post_window = []
    for position in range(f0_index + 1, min(n, f0_index + 1 + POST_EMOJI_WINDOW)):
        post_window.append(position)
    continuation = []
    following = []
    for position in range(n):
        if classes[position] == abl.CLASS_CONTINUATION:
            continuation.append(position)
        elif classes[position] == abl.CLASS_FOLLOWING:
            following.append(position)
    return {
        "whole_sequence": _mean_over(deltas, whole),
        "post_emoji_window": _mean_over(deltas, post_window),
        "continuation_bytes": _mean_over(deltas, continuation),
        "following_words": _mean_over(deltas, following),
    }


# ---------------------------------------------------------------------------
# Clean conditional entropy per position class
# ---------------------------------------------------------------------------
def clean_entropy_by_class(model, record):
    """Mean clean next-token predictive entropy (nats) per position class."""
    logits, _ = abl.forward_logits_and_attention(model, record["enc"])
    classes = record["classes"]
    n = logits.shape[0]
    per_class = {abl.CLASS_CONTINUATION: [], abl.CLASS_FOLLOWING: [], abl.CLASS_OTHER: []}
    for position in range(n - 1):
        # distribution predicting token at position+1 is row `position`
        row = logits[position]
        log_probs = torch.log_softmax(row, dim=-1)
        probs = torch.exp(log_probs)
        entropy = float(-(probs * log_probs).sum())
        target_class = classes[position + 1]
        if target_class in per_class:
            per_class[target_class].append(entropy)
    return per_class


def _mean(values):
    if len(values) == 0:
        return float("nan")
    total = 0.0
    for value in values:
        total = total + value
    return total / len(values)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(model_key):
    cfg = load_config()
    if model_key not in cfg:
        raise SystemExit(f"unknown model key {model_key!r}")
    name, revision = cfg[model_key]["name"], cfg[model_key].get("revision")

    say = Report()
    t0 = time.time()
    model, tok = load_model(name, revision=revision)
    arch = abl.model_arch(model)
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch

    say(f"LOSS-NORMALIZATION + ENTROPY AUDIT  —  {name}  ({model_type})")
    if model_type != "gpt_neox":
        say(f"  [unsupported] GPT-NeoX only; {model_type!r} not run.")
        _write(say, t0)
        return
    say("leg-10 ablations re-reported under four denominators; clean entropy per class\n")

    controller = abl.install_edge_patch(model)

    # ---- phase 1: prepare stimuli + sink-head set (script 10's own procedure) ----
    emoji_items = abl.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    records = []
    template_index = 0
    for item in emoji_items:
        emoji = item["emoji"]
        template = abl.CARRIER_TEMPLATES[template_index % len(abl.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        record = abl.prepare_stimulus(model, tok, template, emoji)
        if record is not None:
            records.append(record)
    if len(records) == 0:
        raise SpanNotFound("no F0 9F stimulus could be prepared")

    emoji_received_list = []
    baseline_received_list = []
    for record in records:
        emoji_received_list.append(record["emoji_received"])
        baseline_received_list.append(record["baseline_received"])
    sink_mask = abl.sink_head_mask(abl._mean_arrays(emoji_received_list),
                                   abl._mean_arrays(baseline_received_list), abl.SINK_HEAD_RATIO)
    sink_count = abl.count_true(sink_mask)
    random_mask = abl.random_nonsink_mask(sink_mask, sink_count, RANDOM_SEED)
    say(f"  prepared {len(records)} stimuli; sink-head set = {sink_count} of {n_heads * n_layers} cells")

    # ---- phase 2: per-condition deltas under four normalizations ----
    conditions = ["sink_attention", "value", "ordinary_heads"]
    accum = {}
    for condition in conditions:
        accum[condition] = {"whole_sequence": [], "post_emoji_window": [],
                            "continuation_bytes": [], "following_words": []}
    entropy_accum = {abl.CLASS_CONTINUATION: [], abl.CLASS_FOLLOWING: [], abl.CLASS_OTHER: []}

    for record in records:
        f0_index = record["f0_index"]
        classes = record["classes"]
        clean_loss = record["clean_loss"]

        sink_losses = edge_ablation_losses(model, record, controller, f0_index, sink_mask)
        rand_losses = edge_ablation_losses(model, record, controller, f0_index, random_mask)
        value_losses = value_ablation_losses(model, record, arch)

        for condition, ablated in (("sink_attention", sink_losses),
                                   ("value", value_losses),
                                   ("ordinary_heads", rand_losses)):
            deltas = position_delta(clean_loss, ablated)
            norms = four_normalizations(deltas, classes, f0_index)
            for key in norms:
                if norms[key] == norms[key]:
                    accum[condition][key].append(norms[key])

        per_class = clean_entropy_by_class(model, record)
        for class_name in entropy_accum:
            for value in per_class[class_name]:
                entropy_accum[class_name].append(value)

    # ---- report: the four-normalization table ----
    say("\n  DELTA-LOSS (nats) BY NORMALIZATION  (mean over stimuli; + = ablation hurts)")
    say(f"  {'condition':18}{'whole-seq':>12}{'post-emoji':>12}{'continuation':>14}{'following':>12}")
    say("  " + "-" * 68)
    labels = {"sink_attention": "sink attention", "value": "value (mean-abl)",
              "ordinary_heads": "ordinary heads"}
    for condition in conditions:
        row = accum[condition]
        say(f"  {labels[condition]:18}"
            f"{_mean(row['whole_sequence']):>12.3f}"
            f"{_mean(row['post_emoji_window']):>12.3f}"
            f"{_mean(row['continuation_bytes']):>14.3f}"
            f"{_mean(row['following_words']):>12.3f}")

    # ---- report: clean entropy by class ----
    say("\n  CLEAN CONDITIONAL ENTROPY (nats) BY TARGET CLASS")
    cont_h = _mean(entropy_accum[abl.CLASS_CONTINUATION])
    foll_h = _mean(entropy_accum[abl.CLASS_FOLLOWING])
    other_h = _mean(entropy_accum[abl.CLASS_OTHER])
    say(f"    continuation bytes : {cont_h:.3f}   (n={len(entropy_accum[abl.CLASS_CONTINUATION])})")
    say(f"    following words    : {foll_h:.3f}   (n={len(entropy_accum[abl.CLASS_FOLLOWING])})")
    say(f"    prefix / other     : {other_h:.3f}   (n={len(entropy_accum[abl.CLASS_OTHER])})")

    # ---- read ----
    say("\n  READ:")
    value_cont = _mean(accum["value"]["continuation_bytes"])
    value_foll = _mean(accum["value"]["following_words"])
    value_whole = _mean(accum["value"]["whole_sequence"])
    say(f"    the value-ablation hit is concentrated on continuation bytes: "
        f"continuation Delta={value_cont:.3f} vs following Delta={value_foll:.3f} "
        f"(whole-sequence mean only {value_whole:.3f}).")
    if cont_h == cont_h and foll_h == foll_h and cont_h < foll_h:
        say(f"    those continuation bytes are LOW-entropy ({cont_h:.2f} < following {foll_h:.2f} nats): "
            "UTF-8 continuation is restricted to 0x80-0xBF, so a large per-byte Delta there is")
        say("    cheap to inflate. The headline value-ablation number should quote its denominator.")
    else:
        say(f"    continuation entropy {cont_h:.2f} vs following {foll_h:.2f}: report both denominators.")
    say("    NOTE which normalization each number uses: 'continuation-bytes-only' and 'whole-sequence'")
    say("    can differ several-fold, so no single headline figure stands without its denominator.")
    say("\n  CAVEAT: descriptive pilot; Pythia-410M; the leg-10 cut-offs/seed are reused unchanged.")
    _write(say, t0)


def _write(say, t0):
    os.makedirs(OUT_DIR, exist_ok=True)
    say(f"\nwrote {os.path.relpath(OUT_DIR, ROOT)}/summary.txt  ({time.time() - t0:.0f} s)")
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(say.lines) + "\n")


def main():
    model_key = "primary"
    if len(sys.argv) > 1:
        model_key = sys.argv[1]
    run(model_key)


if __name__ == "__main__":
    main()
