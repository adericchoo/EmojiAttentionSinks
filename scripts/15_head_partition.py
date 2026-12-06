"""Script 15 (reviewer fix): dual-role head partition on F0 9F.

    python scripts/15_head_partition.py              # Pythia-410M

Supports the "overloaded / dual-role token" framing: the ~384 heads split into two
populations on F0 9F. Per head, at the F0 9F position, three quantities:
  - long-range attention : mean A to F0 9F from FAR following-word queries
  - local attention      : mean A to F0 9F from NEAR queries (its continuation bytes
                           and the first few following tokens)
  - effective output     : local_attention * ||v . W_O^h||  (script 14's method)

Classify and report whether a SINK population (high long-range attention, ~0 effective
output) is DISJOINT from a FUNCTIONAL population (local attention, high effective
output). Counts, overlap, and a 2D table of long-range attention vs effective output.

READ: does the model use F0 9F simultaneously as a sink for ~N heads and as a
functional local token for ~M heads (dual role), rather than either/or?

ADDITIVE. Imports script 14 (effective-output method, carriers, sink-head rule) and,
through it, scripts 10 and 08. GPT-NeoX only. F0 9F id read live from the tokenizer.
"""
import importlib.util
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


eff = _load_script("14_effective_output.py", "effective_output")
abl = eff.abl      # script 10
vd08 = eff.vd08    # script 08

OUT_DIR = os.path.join(ROOT, "outputs", "15_head_partition")

SINK_HEAD_RATIO = abl.SINK_HEAD_RATIO
LOCAL_WINDOW = 3           # the first N following tokens count as "near"
NEAR_ZERO_FRACTION = 0.25  # effective output below this fraction of the ordinary mean = "~0"
FUNCTIONAL_FRACTION = 0.5  # effective output above this fraction of the ordinary mean = "high"


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


def split_near_far(span, n_tokens):
    """Near queries (continuation bytes + first LOCAL_WINDOW following tokens) and far
    queries (the following tokens beyond that window)."""
    near = []
    for token_index in span.token_indices[1:]:
        near.append(token_index)
    far = []
    following_rank = 0
    for position in range(span.end, n_tokens):
        if following_rank < LOCAL_WINDOW:
            near.append(position)
        else:
            far.append(position)
        following_rank = following_rank + 1
    return near, far


def run(model_key):
    cfg = load_config()
    if model_key not in cfg:
        raise SystemExit(f"unknown model key {model_key!r}")
    name, revision = cfg[model_key]["name"], cfg[model_key].get("revision")

    say = Report()
    t0 = time.time()
    model, tok = load_model(name, revision=revision)
    arch = vd08.model_arch(model)
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch

    say(f"DUAL-ROLE HEAD PARTITION ON F0 9F  —  {name}  ({model_type})")
    if model_type != "gpt_neox":
        say(f"  [unsupported] GPT-NeoX only; {model_type!r} not run.")
        _write(say, t0)
        return
    say("per head at F0 9F: long-range attention, local attention, effective output "
        "(local_att * ||v.W_O^h||)\n")

    emoji_items = abl.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    long_list = []
    local_list = []
    eff_norm_list = []
    emoji_received_list = []
    baseline_received_list = []
    f0_ids = set()
    kept = 0

    template_index = 0
    for item in emoji_items:
        emoji = item["emoji"]
        template = abl.CARRIER_TEMPLATES[template_index % len(abl.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        text, char_start, char_end = abl.build_sentence(template, emoji)

        try:
            ids, attentions, values_tensor = vd08.capture_with_values(model, tok, text, arch)
        except SpanNotFound as error:
            say(f"  [skip] {emoji!r}: {error}")
            continue
        cap = eff._as_capture(tok, text, ids, attentions)
        try:
            span = abl.locate_emoji_span(tok, cap, char_start, char_end, emoji)
        except SpanNotFound as error:
            say(f"  [skip] {emoji!r}: {error}")
            continue
        f0_index = span.token_indices[0]
        if abl.bs06.lead_byte_tag(abl.token_bytes(tok, ids[f0_index])) != "F0 9F":
            say(f"  [skip] {emoji!r}: lead not F0 9F")
            continue
        if span.end >= len(ids):
            say(f"  [skip] {emoji!r}: no following tokens")
            continue
        f0_ids.add(ids[f0_index])

        near, far = split_near_far(span, len(ids))
        if len(far) == 0:
            say(f"  [skip] {emoji!r}: no far queries after the local window")
            continue

        long_att = eff.received_to_key_lh(attentions, f0_index, far)
        local_att = eff.received_to_key_lh(attentions, f0_index, near)
        eff_norm = eff.effective_norms_at(model, values_tensor, f0_index, n_layers, n_heads, head_dim)

        long_list.append(long_att)
        local_list.append(local_att)
        eff_norm_list.append(eff_norm)

        # sink-head identification uses the existing long-range received rule
        emoji_received_list.append(abl.received_to_key(attentions, f0_index, far))
        base_list = []
        for position in far:
            base_list.append(abl.received_to_key(attentions, position, abl._without(far, position)))
        baseline_received_list.append(abl._mean_arrays(base_list))
        kept = kept + 1

    if kept == 0:
        raise SpanNotFound("no F0 9F stimulus could be prepared")

    long_mean = abl._mean_arrays(long_list)
    local_mean = abl._mean_arrays(local_list)
    eff_norm_mean = abl._mean_arrays(eff_norm_list)
    # effective output = local attention * routing norm (the functional local injection)
    eff_out = local_mean * eff_norm_mean

    sink_mask = abl.sink_head_mask(abl._mean_arrays(emoji_received_list),
                                   abl._mean_arrays(baseline_received_list), SINK_HEAD_RATIO)
    n_cells = n_layers * n_heads
    sink_count = abl.count_true(sink_mask)

    say(f"\n  prepared {kept} stimuli; long-range sink set = {sink_count} of {n_cells} cells")
    say(f"  F0 9F lead token id(s) (live): {sorted(f0_ids)}")

    # reference scale for "high" / "~0" effective output = mean over NON-sink heads
    ord_eff_mean, _ = eff.mean_over_mask(eff_out, sink_mask, False)
    near_zero_bar = NEAR_ZERO_FRACTION * ord_eff_mean
    functional_bar = FUNCTIONAL_FRACTION * ord_eff_mean

    # ---- populations ----
    pure_sink = np.zeros((n_layers, n_heads), dtype=bool)
    functional = np.zeros((n_layers, n_heads), dtype=bool)
    both = np.zeros((n_layers, n_heads), dtype=bool)
    for layer in range(n_layers):
        for head in range(n_heads):
            is_sink = bool(sink_mask[layer, head])
            e = float(eff_out[layer, head])
            is_functional = e >= functional_bar
            if is_sink and e < near_zero_bar:
                pure_sink[layer, head] = True
            if is_functional and not is_sink:
                functional[layer, head] = True
            if is_sink and is_functional:
                both[layer, head] = True

    n_pure_sink = abl.count_true(pure_sink)
    n_functional = abl.count_true(functional)
    n_both = abl.count_true(both)

    say("\n  POPULATIONS")
    say(f"    pure SINK  (high long-range att, effective output < {near_zero_bar:.4f}):   {n_pure_sink}")
    say(f"    FUNCTIONAL (effective output >= {functional_bar:.4f}, not a long-range sink): {n_functional}")
    say(f"    BOTH roles (long-range sink AND high effective output):                      {n_both}")
    overlap = n_both / sink_count if sink_count > 0 else float("nan")
    say(f"    overlap: {n_both} of {sink_count} sink heads are also high-effective-output ({overlap:.2f})")

    # ---- 2D table: long-range attention (rows) vs effective output (cols), terciles ----
    say("\n  2D TABLE  (head counts; rows = long-range attention tercile, cols = effective-output tercile)")
    long_edges = _terciles(long_mean)
    eff_edges = _terciles(eff_out)
    grid = np.zeros((3, 3), dtype=int)
    for layer in range(n_layers):
        for head in range(n_heads):
            r = _bucket(float(long_mean[layer, head]), long_edges)
            c = _bucket(float(eff_out[layer, head]), eff_edges)
            grid[r, c] = grid[r, c] + 1
    say(f"    {'':16}{'eff:low':>10}{'eff:mid':>10}{'eff:high':>10}")
    labels = ["long:low", "long:mid", "long:high"]
    for r in range(3):
        say(f"    {labels[r]:16}{grid[r,0]:>10}{grid[r,1]:>10}{grid[r,2]:>10}")

    # ---- read ----
    say("\n  READ:")
    disjoint = n_pure_sink > 0 and n_functional > 0 and overlap < 0.5
    corner_sink = int(grid[2, 0])       # high long-range, low effective output
    corner_func = int(grid[0, 2]) + int(grid[1, 2])  # lower long-range, high effective output
    say(f"    high long-range + low effective output heads (sink corner): {corner_sink}")
    say(f"    high effective output heads outside the long-range top tercile (functional): {corner_func}")
    if disjoint:
        say(f"    DUAL ROLE: a sink population (~{n_pure_sink} heads: high long-range attention, ~0 effective")
        say(f"    output) sits largely DISJOINT from a functional population (~{n_functional} heads: local")
        say("    reading with real effective output). F0 9F is used BOTH ways at once, not either/or.")
    else:
        say("    the two populations are not cleanly disjoint at these bars; see the 2D table and counts.")
    say(f"\n  CAVEAT: descriptive pilot; tercile edges and the near-zero / functional bars are reporting")
    say("  thresholds, not an inferential test.")
    _write(say, t0)


def _terciles(array_lh):
    values = []
    for layer in range(array_lh.shape[0]):
        for head in range(array_lh.shape[1]):
            values.append(float(array_lh[layer, head]))
    values.sort()
    n = len(values)
    low = values[n // 3]
    high = values[(2 * n) // 3]
    return (low, high)


def _bucket(value, edges):
    low, high = edges
    if value < low:
        return 0
    if value < high:
        return 1
    return 2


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
