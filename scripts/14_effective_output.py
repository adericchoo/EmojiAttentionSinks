"""Script 14 (reviewer fix): effective output — is attending to F0 9F a W_O value-drain?

    python scripts/14_effective_output.py              # Pythia-410M

Leg 3c (08) found the F0 9F fragment carries a NORMAL-size value, and leg 5 (10)
found ablating the sink-head attention to it is a near-no-op. A reviewer objection:
a head can hold a normal-magnitude value yet contribute ~nothing to the residual
stream if its OUTPUT projection W_O maps that value near zero. So the raw value norm
(script 08) is the wrong quantity; the EFFECTIVE OUTPUT is `W_O^h @ v`.

This script measures, on clean forward passes, per (layer, head), at the F0 9F
position:
  - ||v . W_O^h||              the norm of the value routed through the head's output
  - A[l,h,q,F0 9F]            the raw later-query attention to the F0 9F key
  - A * ||v . W_O^h||         the effective contribution
Heads are split sink vs ordinary (the 08/10 rule). BOS (position 0) is measured too,
for calibration. The W_O slicing is verified by reconstructing the attention dense
output from the per-head slices and checking it matches the model's own.

KEY QUESTION answered in the printout: in the SINK heads, is ||v . W_O^h|| ~ 0 (a
W_O-implemented drain) while ORDINARY heads keep a large ||v . W_O^h||? Does BOS also
read ~0? If so, F0 9F is a value-drain in the sink heads via W_O despite a normal
global value norm — which answers the "not a true sink" objection. If ||v . W_O^h||
is NOT small in the sink heads, that is said plainly (then the idleness is downstream
cancellation, a different story).

ADDITIVE. Reuses, without modifying: script 10 (natural carriers, emoji set, span +
sink-head identification, received-attention reduction) and script 08 (value-capture
hooks, model_arch). GPT-NeoX only (the per-head W_O slice is architecture-specific).
The F0 9F token id is read live from the tokenizer, never hardcoded.
"""
import importlib.util
import os
import sys
import time
from datetime import datetime

from _bootstrap import ROOT, load_config, select_model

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


abl = _load_script("10_causal_ablation.py", "causal_ablation")   # carriers, sink heads, loss infra
vd08 = _load_script("08_value_state_drain.py", "value_state_drain")  # value hooks, model_arch

OUT_DIR = os.path.join(ROOT, "outputs", "14_effective_output")

# A head counts as a sink head when, aggregated over the stimuli, it attends more
# than this multiple of the ordinary-token baseline to the F0 9F key (the 08/10 rule).
SINK_HEAD_RATIO = abl.SINK_HEAD_RATIO
# "near zero" bar for the effective-output norm, as a fraction of the ordinary-head mean.
NEAR_ZERO_FRACTION = 0.25


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


# ---------------------------------------------------------------------------
# Per-head output projection W_O^h for GPT-NeoX
# ---------------------------------------------------------------------------
def head_output_weight(model, layer_index, head_index, head_dim):
    """W_O^h for one (layer, head): columns [h*head_dim:(h+1)*head_dim] of dense.weight.

    GPT-NeoX `attention.dense.weight` maps [n_heads*head_dim] -> hidden, so its shape
    is [hidden, n_heads*head_dim]. The per-head slice is [hidden, head_dim].
    """
    dense = model.gpt_neox.layers[layer_index].attention.dense
    start = head_index * head_dim
    end = start + head_dim
    weight = dense.weight.detach()[:, start:end]  # [hidden, head_dim]
    return weight.to("cpu", torch.float32)


def effective_output_vector(w_o_head, value_vector):
    """W_O^h @ v  -> [hidden]. Both float32 CPU tensors."""
    return torch.matmul(w_o_head, value_vector)


def verify_dense_slicing(model, layer_index, n_heads, head_dim, say):
    """Reconstruct attention.dense(input) from the per-head W_O slices for one layer.

    The dense input is the concatenated per-head context [seq, n_heads*head_dim].
    Reconstruct output = sum_h context[:, h_slice] @ (W_O^h)^T + bias and compare to
    the module's own output. A tiny max-abs difference confirms the slice convention.
    """
    dense = model.gpt_neox.layers[layer_index].attention.dense
    captured = {}

    def hook(module, inputs, output):
        captured["input"] = inputs[0].detach().to("cpu", torch.float32)
        captured["output"] = output.detach().to("cpu", torch.float32)

    handle = dense.register_forward_hook(hook)
    try:
        # One short forward pass to populate the hook.
        enc = {"input_ids": torch.tensor([[0, 1, 2, 3, 4]])}
        with torch.no_grad():
            model(**enc, use_cache=False)
    finally:
        handle.remove()

    if "input" not in captured:
        say(f"   [verify] dense hook did not fire on layer {layer_index}; slicing unverified")
        return None

    dense_input = captured["input"][0]    # [seq, n_heads*head_dim]
    dense_output = captured["output"][0]   # [seq, hidden]
    recon = torch.zeros_like(dense_output)
    for head_index in range(n_heads):
        w_o_head = head_output_weight(model, layer_index, head_index, head_dim)  # [hidden, head_dim]
        start = head_index * head_dim
        end = start + head_dim
        context_head = dense_input[:, start:end]            # [seq, head_dim]
        recon = recon + torch.matmul(context_head, w_o_head.transpose(0, 1))
    if dense.bias is not None:
        recon = recon + dense.bias.detach().to("cpu", torch.float32)
    max_abs = float((recon - dense_output).abs().max())
    say(f"   [verify] layer {layer_index}: max|reconstructed - model dense output| = {max_abs:.3e}  "
        + ("OK" if max_abs < 1e-3 else "WARNING: slicing may be wrong"))
    return max_abs


# ---------------------------------------------------------------------------
# Per-head quantities at one key position
# ---------------------------------------------------------------------------
def effective_norms_at(model, values_tensor, position, n_layers, n_heads, head_dim):
    """[L, H] of ||W_O^h @ v[position, h]|| for every head."""
    norms = np.zeros((n_layers, n_heads))
    for layer in range(n_layers):
        for head in range(n_heads):
            value_vector = values_tensor[layer, head, position, :]  # [head_dim]
            w_o_head = head_output_weight(model, layer, head, head_dim)
            out_vector = effective_output_vector(w_o_head, value_vector)
            norms[layer, head] = float(torch.linalg.vector_norm(out_vector))
    return norms


def received_to_key_lh(attentions, key_index, query_indices):
    """[L, H] raw attention from the query positions to one key position (mean over q)."""
    n_layers = attentions.shape[0]
    n_heads = attentions.shape[1]
    out = np.zeros((n_layers, n_heads))
    for layer in range(n_layers):
        for head in range(n_heads):
            total = 0.0
            for q in query_indices:
                total = total + float(attentions[layer, head, q, key_index])
            if len(query_indices) > 0:
                out[layer, head] = total / len(query_indices)
    return out


# ---------------------------------------------------------------------------
# Group means over a head mask (explicit loops)
# ---------------------------------------------------------------------------
def mean_over_mask(array_lh, mask, want):
    """Mean of array over heads where mask == want (True = sink, False = ordinary)."""
    total = 0.0
    count = 0
    for layer in range(array_lh.shape[0]):
        for head in range(array_lh.shape[1]):
            if bool(mask[layer, head]) == want:
                total = total + float(array_lh[layer, head])
                count = count + 1
    if count == 0:
        return float("nan"), 0
    return total / count, count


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
    arch = vd08.model_arch(model)
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch

    say(f"EFFECTIVE OUTPUT (W_O value-drain test)  —  {name}  ({model_type})")
    if model_type != "gpt_neox":
        say(f"  [unsupported] per-head W_O slicing is GPT-NeoX-specific; {model_type!r} not run.")
        _write(say, {}, t0)
        return
    say("per-head ||v . W_O^h|| and effective contribution A*||v . W_O^h|| at the F0 9F key;")
    say("sink vs ordinary heads (the 08/10 received-attention rule); BOS for calibration\n")

    # Verify the W_O slice convention once (fires a tiny forward pass).
    verify_dense_slicing(model, 0, n_heads, head_dim, say)

    # ---- stimuli: the same natural carriers + emoji set as script 10 ----
    emoji_items = abl.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    f0_token_id_seen = set()

    sink_eff_list = []
    sink_att_list = []
    sink_contrib_list = []
    bos_eff_list = []
    bos_att_list = []
    emoji_received_list = []
    baseline_received_list = []
    records_kept = 0

    template_index = 0
    for item in emoji_items:
        emoji = item["emoji"]
        template = abl.CARRIER_TEMPLATES[template_index % len(abl.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        text, char_start, char_end = abl.build_sentence(template, emoji)

        # value + attention capture in one pass (08 infra)
        try:
            ids, attentions, values_tensor = vd08.capture_with_values(model, tok, text, arch)
        except SpanNotFound as error:
            say(f"  [skip] {emoji!r}: {error}")
            continue

        # locate the emoji span and confirm the F0 9F lead live from the tokenizer
        cap = _as_capture(tok, text, ids, attentions)
        try:
            span = abl.locate_emoji_span(tok, cap, char_start, char_end, emoji)
        except SpanNotFound as error:
            say(f"  [skip] {emoji!r}: {error}")
            continue
        f0_index = span.token_indices[0]
        raw_bytes = abl.token_bytes(tok, ids[f0_index])
        if abl.bs06.lead_byte_tag(raw_bytes) != "F0 9F":
            say(f"  [skip] {emoji!r}: lead fragment is not F0 9F")
            continue
        if span.end >= len(ids):
            say(f"  [skip] {emoji!r}: no following-word tokens")
            continue
        f0_token_id_seen.add(ids[f0_index])

        query_indices = []
        for position in range(span.end, len(ids)):
            query_indices.append(position)

        # per-head quantities at F0 9F and at BOS
        eff_f0 = effective_norms_at(model, values_tensor, f0_index, n_layers, n_heads, head_dim)
        att_f0 = received_to_key_lh(attentions, f0_index, query_indices)
        contrib_f0 = eff_f0 * att_f0
        eff_bos = effective_norms_at(model, values_tensor, 0, n_layers, n_heads, head_dim)
        att_bos = received_to_key_lh(attentions, 0, query_indices)

        sink_eff_list.append(eff_f0)
        sink_att_list.append(att_f0)
        sink_contrib_list.append(contrib_f0)
        bos_eff_list.append(eff_bos)
        bos_att_list.append(att_bos)

        # sink-head identification uses the project received rule (08/10), aggregated below
        emoji_received_list.append(abl.received_to_key(attentions, f0_index, query_indices))
        baseline_list = []
        for position in query_indices:
            baseline_list.append(abl.received_to_key(attentions, position, abl._without(query_indices, position)))
        baseline_received_list.append(abl._mean_arrays(baseline_list))
        records_kept = records_kept + 1

    if records_kept == 0:
        raise SpanNotFound("no F0 9F stimulus could be prepared")

    # ---- sink-head set (same rule/threshold as scripts 08/10) ----
    emoji_received_mean = abl._mean_arrays(emoji_received_list)
    baseline_received_mean = abl._mean_arrays(baseline_received_list)
    sink_mask = abl.sink_head_mask(emoji_received_mean, baseline_received_mean, SINK_HEAD_RATIO)
    sink_count = abl.count_true(sink_mask)
    n_cells = n_layers * n_heads

    eff_f0_mean = abl._mean_arrays(sink_eff_list)
    att_f0_mean = abl._mean_arrays(sink_att_list)
    contrib_f0_mean = abl._mean_arrays(sink_contrib_list)
    eff_bos_mean = abl._mean_arrays(bos_eff_list)
    att_bos_mean = abl._mean_arrays(bos_att_list)

    say(f"\n  prepared {records_kept} F0 9F stimuli; sink-head set = {sink_count} of {n_cells} cells")
    say(f"  F0 9F lead token id(s) seen (live from tokenizer): {sorted(f0_token_id_seen)}")

    # ---- per-group means ----
    eff_sink, n_sink = mean_over_mask(eff_f0_mean, sink_mask, True)
    eff_ord, n_ord = mean_over_mask(eff_f0_mean, sink_mask, False)
    att_sink, _ = mean_over_mask(att_f0_mean, sink_mask, True)
    att_ord, _ = mean_over_mask(att_f0_mean, sink_mask, False)
    contrib_sink, _ = mean_over_mask(contrib_f0_mean, sink_mask, True)
    contrib_ord, _ = mean_over_mask(contrib_f0_mean, sink_mask, False)
    eff_bos_sink, _ = mean_over_mask(eff_bos_mean, sink_mask, True)
    eff_bos_ord, _ = mean_over_mask(eff_bos_mean, sink_mask, False)
    att_bos_sink, _ = mean_over_mask(att_bos_mean, sink_mask, True)

    say("\n  RESULTS (means over heads in each group)")
    say(f"  {'quantity':44}{'SINK heads':>14}{'ORDINARY heads':>16}")
    say("  " + "-" * 74)
    say(f"  {'||v . W_O^h||  at F0 9F':44}{eff_sink:>14.4f}{eff_ord:>16.4f}")
    say(f"  {'raw attention A to F0 9F':44}{att_sink:>14.4f}{att_ord:>16.4f}")
    say(f"  {'effective contribution A*||v.W_O^h||':44}{contrib_sink:>14.5f}{contrib_ord:>16.5f}")
    say(f"  {'||v . W_O^h||  at BOS (calibration)':44}{eff_bos_sink:>14.4f}{eff_bos_ord:>16.4f}")
    say(f"  (head counts: {n_sink} sink, {n_ord} ordinary)")

    # ---- the read ----
    say("\n  READ:")
    near_zero_bar = NEAR_ZERO_FRACTION * eff_ord if eff_ord == eff_ord and eff_ord > 0 else float("nan")
    sink_drained = eff_sink == eff_sink and near_zero_bar == near_zero_bar and eff_sink < near_zero_bar
    bos_small = eff_bos_sink == eff_bos_sink and near_zero_bar == near_zero_bar and eff_bos_sink < near_zero_bar
    say(f"    near-zero bar = {NEAR_ZERO_FRACTION:g} x ordinary-head mean = {near_zero_bar:.4f}")
    if sink_drained:
        say(f"    SINK heads route the F0 9F value to ~0 through W_O (||v.W_O^h|| = {eff_sink:.4f} "
            f"<< ordinary {eff_ord:.4f}).")
        say("    -> F0 9F IS a value-drain in the sink heads via the OUTPUT projection, despite a")
        say("       normal global value norm (script 08). This answers the 'not a true sink' objection:")
        say("       the heads attend heavily but inject almost nothing into the residual stream.")
        if bos_small:
            say(f"    BOS also reads ~0 effective output ({eff_bos_sink:.4f}) in these heads — same signature.")
        else:
            say(f"    NOTE: BOS effective output is {eff_bos_sink:.4f}, not ~0, so the signature differs from BOS.")
    else:
        say(f"    SINK heads do NOT route the value to zero: ||v.W_O^h|| = {eff_sink:.4f} is not small "
            f"relative to ordinary {eff_ord:.4f}.")
        say("    -> It is NOT a W_O-implemented drain. The idleness seen in leg 5 must come from")
        say("       downstream cancellation, not from the output projection nulling the value.")

    say(f"\n  CAVEAT: descriptive pilot; near-zero bar is a reporting threshold, not an inferential test.")
    _write(say, {"sink_count": sink_count, "n_cells": n_cells, "records": records_kept,
                 "eff_sink": eff_sink, "eff_ord": eff_ord, "contrib_sink": contrib_sink,
                 "contrib_ord": contrib_ord, "eff_bos_sink": eff_bos_sink}, t0)


def _as_capture(tok, text, ids, attentions):
    """Wrap an already-captured pass as an AttentionCapture for span location."""
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=False)
    offsets = [tuple(o) for o in enc["offset_mapping"][0].tolist()]
    toks = tok.convert_ids_to_tokens(ids)
    return abl.AttentionCapture(text=text, input_ids=ids, tokens=toks, offsets=offsets, attentions=attentions)


def _write(say, summary, t0):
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
