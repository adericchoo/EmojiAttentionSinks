"""Script 18 (reviewer fix): self-attention + compensation controls on the leg-10 claims.

    python scripts/18_ablation_controls.py             # Pythia-410M

Three controls on the leg-10 (script 10) causal claims. All use natural carriers, the
F0 9F key read live, and the sink-head set from script 10.

(a) SELF-ATTENTION control. The F0 9F value is read both by the F0 9F position's OWN
    query (self-attention) and by later queries (cross-token). Removing the read two
    ways, same mechanism (attention masking in ALL heads):
      (i)  remove ALL reads of F0 9F  (every query row, incl. self)
      (ii) remove CROSS reads only    (keep the F0 9F self row intact)
    If (ii) << (i), the big value-ablation number was inflated by destroying
    self-attention, not by a genuine distributed read. The leg-10 value mean-ablation
    (+3.85 on continuation) is reported alongside as the reference.

(b) MASKING control. The SINK-head attention ablation done two ways:
      pre-softmax  : set the F0 9F score to -inf before softmax (leg-10's method)
      post-softmax : zero the F0 9F weight AFTER softmax and renormalise the row
    Both -0.16-type numbers are reported; a difference is implementation dependence.

(c) COMPENSATION (Hydra) check. After ablating sink-head attention to F0 9F, do the
    OTHER (non-sink) heads attend MORE to F0 9F than on the clean pass? A rise is
    cross-layer self-repair, so a ~0 loss change reflects redundancy, not idleness.

ADDITIVE. A private patched GPT-NeoX _attn lives in THIS file (it extends the leg-10
idea with a self-row exemption and a post-softmax mode); it does not modify script 10.
Reuses script 10's carriers, stimuli, sink-head set, value hooks and loss split.
GPT-NeoX only. F0 9F id read live from the tokenizer.
"""
import importlib.util
import os
import sys
import time
import types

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

OUT_DIR = os.path.join(ROOT, "outputs", "18_ablation_controls")
RANDOM_SEED = 20240501


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


# ---------------------------------------------------------------------------
# A private, richer controller + patched _attn (additive; does not touch script 10)
# ---------------------------------------------------------------------------
class ControlController:
    """State read by the patched attention. Modes:

    mode         : "off", "pre_inf" (mask score to -inf before softmax), or
                   "post_zero" (zero the weight after softmax, then renormalise).
    key_index    : the key position to mask (F0 9F).
    head_flags   : [n_layers, n_heads] bool — heads where the mask applies.
    exempt_self  : when True, the query row at `key_index` is left untouched (keeps the
                   F0 9F self-attention contribution).
    """

    def __init__(self, n_layers, n_heads):
        self.mode = "off"
        self.key_index = None
        self.head_flags = np.zeros((n_layers, n_heads), dtype=bool)
        self.exempt_self = False

    def clear(self):
        self.mode = "off"
        self.key_index = None
        self.head_flags = np.zeros_like(self.head_flags)
        self.exempt_self = False

    def set(self, mode, key_index, head_flags, exempt_self):
        self.mode = mode
        self.key_index = key_index
        self.head_flags = np.array(head_flags, dtype=bool, copy=True)
        self.exempt_self = exempt_self


def _rows_to_mask(query_length, key_length, key_index, exempt_self):
    """Query-row indices that should have the key masked. Self row kept if exempted.

    With a single forward pass query_length == key_length, so query position i maps to
    row i. The self row is the one whose query position equals key_index.
    """
    rows = []
    for row in range(query_length):
        query_position = key_length - query_length + row
        if exempt_self and query_position == key_index:
            continue
        rows.append(row)
    return rows


def _control_softmax(attn_scores, controller):
    """Softmax with the controller's key masked per its mode, on the chosen rows/heads."""
    n_heads = attn_scores.shape[1]
    query_length = attn_scores.shape[2]
    key_length = attn_scores.shape[3]
    if controller.mode == "off" or controller.key_index is None:
        return torch.nn.functional.softmax(attn_scores, dim=-1)

    rows = _rows_to_mask(query_length, key_length, controller.key_index, controller.exempt_self)

    if controller.mode == "pre_inf":
        additive = torch.zeros_like(attn_scores)
        any_flag = False
        for head in range(n_heads):
            if controller.head_flags[controller._layer_index][head]:
                for row in rows:
                    additive[:, head, row, controller.key_index] = float("-inf")
                any_flag = True
        biased = attn_scores + additive if any_flag else attn_scores
        return torch.nn.functional.softmax(biased, dim=-1)

    # post_zero: softmax first, then zero the key weight on flagged heads/rows, renormalise
    weights = torch.nn.functional.softmax(attn_scores, dim=-1)
    for head in range(n_heads):
        if not controller.head_flags[controller._layer_index][head]:
            continue
        for row in rows:
            weights[:, head, row, controller.key_index] = 0.0
            row_sum = weights[:, head, row, :].sum(dim=-1, keepdim=True)
            row_sum = torch.clamp(row_sum, min=1e-20)
            weights[:, head, row, :] = weights[:, head, row, :] / row_sum
    return weights


def _patched_attn(self, query, key, value, attention_mask=None, head_mask=None):
    """Faithful copy of GPTNeoXAttention._attn, routing the softmax through the control."""
    batch_size, num_attention_heads, query_length, attn_head_size = query.size()
    key_length = key.size(-2)
    if key_length > self.bias.shape[-1]:
        self._init_bias(key_length, device=key.device)
    causal_mask = self.bias[:, :, key_length - query_length: key_length, :key_length]

    query = query.view(batch_size * num_attention_heads, query_length, attn_head_size)
    key = key.view(batch_size * num_attention_heads, key_length, attn_head_size)
    attn_scores = torch.zeros(batch_size * num_attention_heads, query_length, key_length,
                              dtype=query.dtype, device=key.device)
    attn_scores = torch.baddbmm(attn_scores, query, key.transpose(1, 2),
                                beta=1.0, alpha=self.norm_factor)
    attn_scores = attn_scores.view(batch_size, num_attention_heads, query_length, key_length)

    mask_value = torch.finfo(attn_scores.dtype).min
    mask_value = torch.tensor(mask_value, dtype=attn_scores.dtype).to(attn_scores.device)
    attn_scores = torch.where(causal_mask, attn_scores, mask_value)
    if attention_mask is not None:
        attn_scores = attn_scores + attention_mask

    controller = self._eas_control
    controller._layer_index = self._eas_layer_index
    attn_weights = _control_softmax(attn_scores, controller)
    attn_weights = attn_weights.to(value.dtype)
    if head_mask is not None:
        attn_weights = attn_weights * head_mask
    attn_weights = self.attention_dropout(attn_weights)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights


def install_control_patch(model):
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    controller = ControlController(n_layers, n_heads)
    for layer_index in range(n_layers):
        module = model.gpt_neox.layers[layer_index].attention
        module._eas_control = controller
        module._eas_layer_index = layer_index
        module._attn = types.MethodType(_patched_attn, module)
    return controller


# ---------------------------------------------------------------------------
# A whole-head mask (every head) and the value-zero hook for F0 9F
# ---------------------------------------------------------------------------
def all_heads_mask(n_layers, n_heads):
    mask = np.ones((n_layers, n_heads), dtype=bool)
    return mask


def _value_zero_hook(key_index, layer_index, n_heads, head_dim):
    def hook(module, inputs, output):
        reshaped = output.view(output.shape[0], output.shape[1], n_heads, 3 * head_dim)
        for head in range(n_heads):
            reshaped[0, key_index, head, 2 * head_dim:3 * head_dim] = 0.0
        return output
    return hook


# ---------------------------------------------------------------------------
# Delta-loss helpers using the control patch
# ---------------------------------------------------------------------------
def _delta_classes(clean_loss, ablated_loss, classes):
    clean_split = abl.split_loss_by_class(clean_loss, classes)
    ablated_split = abl.split_loss_by_class(ablated_loss, classes)
    out = {}
    for class_name in (abl.CLASS_CONTINUATION, abl.CLASS_FOLLOWING, abl.CLASS_OTHER):
        c = abl.mean_of(clean_split[class_name])
        a = abl.mean_of(ablated_split[class_name])
        out[class_name] = float("nan") if (c != c or a != a) else a - c
    # whole-sequence mean delta
    whole = []
    for position in range(len(clean_loss)):
        cc = clean_loss[position]
        aa = ablated_loss[position]
        if cc == cc and aa == aa:
            whole.append(aa - cc)
    out["whole"] = abl.mean_of(whole)
    return out


def control_delta(model, record, controller, mode, key_index, head_flags, exempt_self):
    controller.set(mode, key_index, head_flags, exempt_self)
    logits, _ = abl.forward_logits_and_attention(model, record["enc"])
    controller.clear()
    ablated_loss = abl.per_token_loss(logits, record["input_ids"])
    return _delta_classes(record["clean_loss"], ablated_loss, record["classes"])


def value_zero_delta(model, record, arch):
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch
    handles = []
    for layer_index in range(n_layers):
        module = model.gpt_neox.layers[layer_index].attention.query_key_value
        handles.append(module.register_forward_hook(
            _value_zero_hook(record["f0_index"], layer_index, n_heads, head_dim)))
    try:
        with torch.no_grad():
            out = model(**record["enc"], use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    logits = out.logits[0].detach().to("cpu", torch.float32)
    ablated_loss = abl.per_token_loss(logits, record["input_ids"])
    return _delta_classes(record["clean_loss"], ablated_loss, record["classes"])


def nonsink_received_to_f0(attentions, f0_index, query_indices, sink_mask):
    """Mean attention to the F0 9F key from later queries, over NON-sink heads only."""
    received = abl.received_to_key(attentions, f0_index, query_indices)  # [L, H]
    total = 0.0
    count = 0
    for layer in range(received.shape[0]):
        for head in range(received.shape[1]):
            if not sink_mask[layer, head]:
                total = total + float(received[layer, head])
                count = count + 1
    if count == 0:
        return float("nan")
    return total / count


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _mean(values):
    kept = []
    for value in values:
        if value == value:
            kept.append(value)
    if len(kept) == 0:
        return float("nan")
    total = 0.0
    for value in kept:
        total = total + value
    return total / len(kept)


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

    say(f"ABLATION CONTROLS (self-attention, masking, compensation)  —  {name}  ({model_type})")
    if model_type != "gpt_neox":
        say(f"  [unsupported] GPT-NeoX only; {model_type!r} not run.")
        _write(say, t0)
        return
    say("three controls on the leg-10 causal claims; natural carriers; F0 9F key live\n")

    controller = install_control_patch(model)

    # ---- phase 1: stimuli + sink-head set (script 10's procedure) ----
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
    every_head = all_heads_mask(n_layers, n_heads)
    say(f"  prepared {len(records)} stimuli; sink-head set = {sink_count} of {n_layers * n_heads} cells\n")

    # accumulators
    a_all = []
    a_cross = []
    a_valzero = []
    a_valmean = []
    b_pre = []
    b_post = []
    c_clean = []
    c_abl = []

    for record in records:
        f0 = record["f0_index"]
        qi = record["query_indices"]

        # (a) self-attention control: remove all reads vs cross-only, ALL heads
        a_all.append(control_delta(model, record, controller, "pre_inf", f0, every_head, False))
        a_cross.append(control_delta(model, record, controller, "pre_inf", f0, every_head, True))
        a_valzero.append(value_zero_delta(model, record, arch))
        a_valmean.append(abl.mean_ablation_delta(model, record, arch))  # leg-10 reference (+3.85)

        # (b) masking control: sink-head attention ablation, pre vs post softmax
        b_pre.append(control_delta(model, record, controller, "pre_inf", f0, sink_mask, False))
        b_post.append(control_delta(model, record, controller, "post_zero", f0, sink_mask, False))

        # (c) compensation: non-sink attention to F0 9F, clean vs after sink-head ablation.
        # Masking the F0 9F key in sink heads only; any change in NON-sink heads' attention
        # is cross-layer (the residual stream they read from has shifted).
        c_clean.append(nonsink_received_to_f0(record["clean_attentions"], f0, qi, sink_mask))
        controller.set("pre_inf", f0, sink_mask, False)
        _, att_abl = abl.forward_logits_and_attention(model, record["enc"])
        controller.clear()
        c_abl.append(nonsink_received_to_f0(att_abl, f0, qi, sink_mask))

    # ---- report (a) ----
    say("  (a) SELF-ATTENTION CONTROL  (Delta-loss, nats; continuation / whole-seq)")
    say(f"      {'variant':34}{'continuation':>14}{'whole-seq':>12}")
    say(f"      {'(i) remove ALL reads of F0 9F':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in a_all]):>14.3f}{_mean([d['whole'] for d in a_all]):>12.3f}")
    say(f"      {'(ii) remove CROSS reads only':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in a_cross]):>14.3f}{_mean([d['whole'] for d in a_cross]):>12.3f}")
    say(f"      {'value zero (all reads, via value)':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in a_valzero]):>14.3f}{_mean([d['whole'] for d in a_valzero]):>12.3f}")
    say(f"      {'value mean-abl (leg-10 reference)':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in a_valmean]):>14.3f}"
        f"{_mean([d.get('whole', float('nan')) for d in a_valmean]):>12.3f}")
    all_c = _mean([d[abl.CLASS_CONTINUATION] for d in a_all])
    cross_c = _mean([d[abl.CLASS_CONTINUATION] for d in a_cross])
    self_share = 1.0 - (cross_c / all_c) if all_c not in (0.0,) and all_c == all_c else float("nan")
    say(f"      -> self-attention share of the continuation hit ~{self_share:.0%} "
        f"(cross-only {cross_c:.3f} vs all-reads {all_c:.3f}).")
    if self_share == self_share and self_share >= 0.25:
        say("         So a sizeable part of the number comes from destroying F0 9F's OWN self-attention;")
        say("         removing only the cross-token reads is much smaller — the hit was partly inflated.")
    else:
        say("         Cross-only removal reproduces (even slightly exceeds) the full hit, so the number")
        say("         is a genuine CROSS-token read, NOT a self-attention artifact.")

    # ---- report (b) ----
    say("\n  (b) MASKING CONTROL  (sink-head F0 9F ablation; Delta-loss, nats)")
    say(f"      {'method':34}{'continuation':>14}{'whole-seq':>12}")
    say(f"      {'pre-softmax -inf (leg-10)':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in b_pre]):>14.3f}{_mean([d['whole'] for d in b_pre]):>12.3f}")
    say(f"      {'post-softmax zero + renormalise':34}"
        f"{_mean([d[abl.CLASS_CONTINUATION] for d in b_post]):>14.3f}{_mean([d['whole'] for d in b_post]):>12.3f}")
    pre_c = _mean([d[abl.CLASS_CONTINUATION] for d in b_pre])
    post_c = _mean([d[abl.CLASS_CONTINUATION] for d in b_post])
    say(f"      -> pre {pre_c:.3f} vs post {post_c:.3f}: "
        + ("negligible implementation dependence." if abs(pre_c - post_c) < 0.02
           else "they DIFFER, so the number is implementation dependent."))

    # ---- report (c) ----
    say("\n  (c) COMPENSATION (Hydra) CHECK  (non-sink attention to F0 9F)")
    clean_m = _mean(c_clean)
    abl_m = _mean(c_abl)
    say(f"      non-sink received attention to F0 9F  clean = {clean_m:.5f}   "
        f"after sink ablation = {abl_m:.5f}")
    rise = abl_m - clean_m
    if rise > 0:
        say(f"      -> non-sink heads attend MORE to F0 9F after ablation (+{rise:.5f}): cross-layer")
        say("         self-repair. A ~0 loss change then reflects REDUNDANCY, not idle heads.")
    else:
        say(f"      -> no rise ({rise:.5f}); non-sink heads do not compensate, so the ~0 loss change")
        say("         is not masked by self-repair.")

    # ---- overall read ----
    say("\n  READ:")
    if self_share == self_share and self_share >= 0.25:
        say(f"    (a) the value-ablation magnitude is partly a SELF-attention artifact: cross-only")
        say(f"        removal {cross_c:.3f} is well below all-reads {all_c:.3f} on continuation.")
    else:
        say(f"    (a) the value-ablation magnitude is a genuine CROSS-token read, not a self-attention")
        say(f"        artifact: cross-only removal {cross_c:.3f} matches all-reads {all_c:.3f} on continuation.")
    say(f"    (b) the sink-head ablation number is {'stable' if abs(pre_c - post_c) < 0.02 else 'implementation-dependent'} "
        "across pre/post-softmax masking.")
    say(f"    (c) {'self-repair present' if rise > 0 else 'no self-repair'}: the ~0 sink-ablation loss "
        + ("partly reflects redundancy." if rise > 0 else "is not explained by compensation."))
    say("\n  CAVEAT: descriptive pilot; Pythia-410M; leg-10 sink set and cut-offs reused unchanged.")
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
