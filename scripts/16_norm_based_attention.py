"""Script 16 (reviewer fix): norm-based vs raw attention (Kobayashi et al. 2020).

    python scripts/16_norm_based_attention.py          # Pythia-410M

Tests whether F0 9F still looks dominant under the norm-based attention metric, or
whether that standard correction already deflates it. For each sample sentence, for
EVERY token j (not just F0 9F):
  - raw attention received  = sum over heads and later queries of A[h, i, j]
  - norm-based contribution = sum over heads and later queries of
                              A[h, i, j] * ||W_O^h @ v[h, j]||   (the value actually
                              routed into the stream, Kobayashi's ||alpha f(x)||)
Rank tokens under each metric and report where F0 9F falls.

READ: under raw attention F0 9F ranks near the top; under the norm-based metric does
it STAY high (the illusion persists even under the standard correction -> stronger
claim) or DROP sharply (raw attention misleads but the known fix catches it -> temper
the "heatmaps lie" takeaway)? Stated honestly from the numbers.

ADDITIVE. Imports script 14 (per-head W_O slice + value capture via 08) and script 10
(carriers, span, F0 9F tagging). GPT-NeoX only. F0 9F id read live from the tokenizer.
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
abl = eff.abl
vd08 = eff.vd08

OUT_DIR = os.path.join(ROOT, "outputs", "16_norm_based_attention")
TOP_K = 8          # tokens shown per metric per sentence
N_SENTENCES = 6    # sample sentences


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


def head_norms_per_position(model, values_tensor, n_layers, n_heads, head_dim, n_tokens):
    """||W_O^h @ v[j, h]|| for every (layer, head, position j). Returns [L, H, n]."""
    norms = np.zeros((n_layers, n_heads, n_tokens))
    for layer in range(n_layers):
        for head in range(n_heads):
            w_o_head = eff.head_output_weight(model, layer, head, head_dim)  # [hidden, head_dim]
            for position in range(n_tokens):
                value_vector = values_tensor[layer, head, position, :]
                out_vector = torch.matmul(w_o_head, value_vector)
                norms[layer, head, position] = float(torch.linalg.vector_norm(out_vector))
    return norms


def received_mass_per_head(attentions, n_layers, n_heads, n_tokens):
    """sum over later queries i>j of A[l,h,i,j], per (layer, head, key j). Returns [L,H,n]."""
    received = np.zeros((n_layers, n_heads, n_tokens))
    for layer in range(n_layers):
        for head in range(n_heads):
            for key in range(n_tokens):
                total = 0.0
                for query in range(key + 1, n_tokens):
                    total = total + float(attentions[layer, head, query, key])
                received[layer, head, key] = total
    return received


def rank_of(values, target_index):
    """1-based rank of target_index when values are sorted descending, and percentile."""
    n = len(values)
    greater = 0
    for i in range(n):
        if i == target_index:
            continue
        if values[i] > values[target_index]:
            greater = greater + 1
    rank = greater + 1
    percentile = 100.0 * (n - rank) / (n - 1) if n > 1 else float("nan")
    return rank, percentile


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

    say(f"NORM-BASED vs RAW ATTENTION (Kobayashi 2020)  —  {name}  ({model_type})")
    if model_type != "gpt_neox":
        say(f"  [unsupported] GPT-NeoX only; {model_type!r} not run.")
        _write(say, t0)
        return
    say("per token: raw received attention vs norm-based contribution A*||W_O^h @ v||,"
        " aggregated over heads and later queries\n")

    emoji_items = abl.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    raw_ranks = []
    norm_ranks = []
    raw_pcts = []
    norm_pcts = []
    f0_ids = set()
    done = 0

    template_index = 0
    for item in emoji_items:
        if done >= N_SENTENCES:
            break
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
        f0_ids.add(ids[f0_index])
        n_tokens = len(ids)

        received = received_mass_per_head(attentions, n_layers, n_heads, n_tokens)
        norms = head_norms_per_position(model, values_tensor, n_layers, n_heads, head_dim, n_tokens)

        raw_token = np.zeros(n_tokens)
        norm_token = np.zeros(n_tokens)
        for key in range(n_tokens):
            raw_sum = 0.0
            norm_sum = 0.0
            for layer in range(n_layers):
                for head in range(n_heads):
                    r = received[layer, head, key]
                    raw_sum = raw_sum + r
                    norm_sum = norm_sum + r * norms[layer, head, key]
            raw_token[key] = raw_sum
            norm_token[key] = norm_sum

        raw_rank, raw_pct = rank_of(list(raw_token), f0_index)
        norm_rank, norm_pct = rank_of(list(norm_token), f0_index)
        raw_ranks.append(raw_rank)
        norm_ranks.append(norm_rank)
        raw_pcts.append(raw_pct)
        norm_pcts.append(norm_pct)

        say(f"  sentence {done + 1}: {emoji}  (n={n_tokens} tokens; F0 9F at position {f0_index})")
        _print_top(say, tok, ids, raw_token, norm_token, f0_index, raw_rank, norm_rank)
        done = done + 1

    if done == 0:
        raise SpanNotFound("no F0 9F sentence could be prepared")

    say(f"\n  F0 9F lead token id(s) (live): {sorted(f0_ids)}")
    say("\n  SUMMARY  (F0 9F rank among all tokens; rank 1 = most attended)")
    say(f"    mean raw-attention rank        : {_mean(raw_ranks):.2f}   (mean percentile {_mean(raw_pcts):.1f})")
    say(f"    mean norm-based rank           : {_mean(norm_ranks):.2f}   (mean percentile {_mean(norm_pcts):.1f})")

    say("\n  READ:")
    raw_top = _mean(raw_pcts)
    norm_top = _mean(norm_pcts)
    drop = raw_top - norm_top
    if raw_top >= 80.0 and norm_top >= 80.0:
        say(f"    F0 9F stays near the top under BOTH metrics (raw pct {raw_top:.0f}, norm pct {norm_top:.0f}).")
        say("    -> The dominance is NOT just a raw-attention illusion: it persists under the standard")
        say("       norm-based correction. Stronger claim — the token really does route signal, so the")
        say("       'heatmaps lie' framing should be tempered toward 'the sink is real under the better metric'.")
    elif raw_top >= 80.0 and drop >= 20.0:
        say(f"    F0 9F is near the top under raw attention (pct {raw_top:.0f}) but DROPS under the norm-based")
        say(f"    metric (pct {norm_top:.0f}, a {drop:.0f}-point fall).")
        say("    -> Raw attention overstates it; the known norm-based fix already catches this. Temper the")
        say("       'attention heatmaps are misleading' takeaway: the standard correction handles it.")
    else:
        say(f"    Mixed: raw percentile {raw_top:.0f}, norm-based percentile {norm_top:.0f}. No clean verdict;")
        say("    report both numbers rather than a one-word claim.")
    say("\n  CAVEAT: descriptive pilot; a handful of sentences, Pythia-410M only.")
    _write(say, t0)


def _print_top(say, tok, ids, raw_token, norm_token, f0_index, raw_rank, norm_rank):
    order_raw = sorted(range(len(raw_token)), key=lambda j: raw_token[j], reverse=True)[:TOP_K]
    order_norm = sorted(range(len(norm_token)), key=lambda j: norm_token[j], reverse=True)[:TOP_K]
    say(f"    raw  top-{TOP_K}: " + _fmt_tokens(tok, ids, order_raw, f0_index))
    say(f"    norm top-{TOP_K}: " + _fmt_tokens(tok, ids, order_norm, f0_index))
    say(f"    F0 9F rank: raw #{raw_rank}, norm-based #{norm_rank}")


def _fmt_tokens(tok, ids, order, f0_index):
    parts = []
    for j in order:
        piece = tok.decode([ids[j]])
        piece = piece.replace("\n", "\\n")
        if len(piece) > 10:
            piece = piece[:9] + "…"
        mark = "*" if j == f0_index else ""
        parts.append(f"{mark}{piece!r}")
    return "  ".join(parts)


def _mean(values):
    if len(values) == 0:
        return float("nan")
    total = 0.0
    for value in values:
        total = total + value
    return total / len(values)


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
