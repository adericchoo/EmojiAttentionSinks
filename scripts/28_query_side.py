"""Leg 28: the query-side mechanism — do sink heads' queries seek the byte-fragment direction?

    python scripts/28_query_side.py              # primary model (Pythia-410m)

Leg 27 ruled OUT the outlier-key-norm mechanism (the byte-fragment's key geometry is only
modestly elevated and ANTI-correlates with sink strength, -0.80) and pointed at a query-side /
direction-specific effect. This leg tests that positively: do specific SINK HEADS have far
QUERIES that align with the byte-fragment's centered KEY DIRECTION (not its magnitude), does
that alignment EXPLAIN the graded exposed-lead family, is it HEAD-SPECIFIC, and does projecting
the direction out of the queries CAUSALLY collapse the sink? BOS is the key-side contrast: its
(classic) sink should NOT be query-alignment-driven.

MEASUREMENT HYGIENE (carried from Leg 27)
  - Raw keys/queries carry a shared massive-activation offset. CENTER everything: work with each
    vector's deviation from the ordinary-token centroid (per head, over the following words of
    the same sentence). The byte-fragment key DIRECTION is the unit of its centered key.
  - Never use raw pre-softmax scores (they carry a ~-1500 offset). Attention is read from
    post-softmax weights; alignment from centered cosines.
  - Validate on BOS and an ordinary direction before trusting any byte-fragment number.

CONSTRUCTION (Pythia-410M, ADDITIVE, read-only on script 10 / 27 / src/eas)
  - Reuses Leg 27's fused-QKV capture (query third [0:d] AND key third [d:2d]), its
    `prepare_keyed`, the sink-head set rule, F0 9F carriers, Leg 25's matched rare word, and
    the Spearman / sink helpers. The causal step projects the direction out of the PRE-rotary
    query via a query_key_value forward hook local to this file.
  - Rotary note: rotary rotates only the first 16 of 64 head dims (position encoding); the
    byte-fragment's content deviation lives mostly in the other 48, so the pre-rotary centered
    alignment is a faithful proxy for the directional mechanism.
"""
import importlib.util
import os
import sys

from _bootstrap import load_config, select_model

import numpy as np
import torch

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


s27 = _load_script("27_key_geometry.py", "key_geometry")
ca = s27.ca   # script 10, through Leg 27

COMMON_WORD = s27.COMMON_WORD
RARE_WORD = s27.RARE_WORD
EXPOSED_LEADS = s27.EXPOSED_LEADS
FAMILY_FOR_CORRELATION = s27.FAMILY_FOR_CORRELATION
MIN_FAMILY_FOR_CORRELATION = s27.MIN_FAMILY_FOR_CORRELATION

RANDOM_SEED = 20240611
# A sink "collapses" if projecting the direction out drops the mean sink weight to F0 9F below
# this fraction of its clean value.
COLLAPSE_FRACTION = 0.5
# Alignment counts as "specific" only if the byte-fragment cosine exceeds the contrasts by at
# least this additive margin (cosines are small; this guards against rounding-level excess).
ALIGN_MARGIN = 0.02


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------
def project_out(vector, direction_unit):
    """Remove the component of `vector` along the unit `direction_unit`: v - (v.d) d."""
    coefficient = float(torch.dot(vector, direction_unit))
    return vector - coefficient * direction_unit


def unit_or_none(vector):
    norm = float(torch.linalg.vector_norm(vector))
    if norm == 0.0:
        return None
    return vector / norm


# ---------------------------------------------------------------------------
# Per-head centroids over a set of positions (the common-mode to subtract)
# ---------------------------------------------------------------------------
def per_head_centroid(third_store, positions, n_layers, n_heads, head_dim):
    """{layer: [n_heads, head_dim]} mean of a QKV third over `positions`."""
    centroid = {}
    for layer in range(n_layers):
        layer_store = third_store[layer]
        per_head = torch.zeros(n_heads, head_dim)
        if len(positions) > 0:
            for head in range(n_heads):
                accumulator = torch.zeros(head_dim)
                for position in positions:
                    accumulator = accumulator + layer_store[head, position, :]
                per_head[head] = accumulator / len(positions)
        centroid[layer] = per_head
    return centroid


def centered_direction_lh(record, key_centroid, position, n_layers, n_heads):
    """{layer: [n_heads, head_dim]} unit direction of (key[pos] - ordinary-key centroid), per
    head; a head with a zero centered key is left as NaN and skipped by consumers."""
    keys = record["qkv"]["key"]
    directions = {}
    for layer in range(n_layers):
        per_head = torch.full((n_heads, keys[layer].shape[-1]), float("nan"))
        for head in range(n_heads):
            centered = keys[layer][head, position, :] - key_centroid[layer][head]
            unit = unit_or_none(centered)
            if unit is not None:
                per_head[head] = unit
        directions[layer] = per_head
    return directions


# ---------------------------------------------------------------------------
# Query alignment: mean centered-query cosine with a direction, over a head group
# ---------------------------------------------------------------------------
def sink_alignment_stats(record, sink_mask, directions_lh, want_sink):
    """Alignment of the RAW far queries with each head's byte-fragment key direction.

    The score advantage a key k gets is q_raw . (k - centroid) = ||dev|| * (q_raw . d), so the
    sign-meaningful quantity is the RAW-query projection q_raw . d (NOT a query centered by the
    far-query mean, which would be zero by construction). Returns (mean_projection over heads,
    fraction of heads whose mean projection is positive, mean cosine). A positive projection in
    a head means its queries point toward where k_bf scores high."""
    queries = record["qkv"]["query"]
    far = record["query_indices"]
    n_layers = sink_mask.shape[0]
    n_heads = sink_mask.shape[1]
    per_head_projection = []
    cosine_total = 0.0
    cosine_count = 0
    for layer in range(n_layers):
        for head in range(n_heads):
            if bool(sink_mask[layer, head]) != want_sink:
                continue
            direction = directions_lh[layer][head]
            if direction[0] != direction[0]:   # NaN -> undefined direction
                continue
            projection_sum = 0.0
            query_count = 0
            for query in far:
                vector = queries[layer][head, query, :]
                projection = float(torch.dot(vector, direction))
                projection_sum = projection_sum + projection
                norm = float(torch.linalg.vector_norm(vector))
                if norm > 0.0:
                    cosine_total = cosine_total + projection / norm
                    cosine_count = cosine_count + 1
                query_count = query_count + 1
            if query_count > 0:
                per_head_projection.append(projection_sum / query_count)
    if len(per_head_projection) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_projection = s27.mean_of(per_head_projection)
    positive = 0
    for value in per_head_projection:
        if value > 0.0:
            positive = positive + 1
    fraction_positive = positive / len(per_head_projection)
    mean_cosine = cosine_total / cosine_count if cosine_count > 0 else float("nan")
    return mean_projection, fraction_positive, mean_cosine


def random_directions_lh(n_layers, n_heads, head_dim, seed):
    """{layer: [n_heads, head_dim]} seeded random unit directions, the null baseline."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    directions = {}
    for layer in range(n_layers):
        per_head = torch.zeros(n_heads, head_dim)
        for head in range(n_heads):
            vector = torch.randn(head_dim, generator=generator)
            unit = unit_or_none(vector)
            per_head[head] = unit
        directions[layer] = per_head
    return directions


# ---------------------------------------------------------------------------
# Causal: project the byte-fragment direction out of the PRE-rotary far queries (sink heads)
# ---------------------------------------------------------------------------
def install_query_projection(model, n_heads, head_dim):
    """Register a query_key_value forward hook on every layer that, when the controller is
    enabled, removes the controller's per-head direction from the query third at the far
    positions in the sink heads. Returns a controller object."""
    class Controller:
        def __init__(self):
            self.enabled = False
            self.directions = {}        # layer -> [n_heads, head_dim]
            self.far_positions = []
            self.sink_mask = None

    controller = Controller()
    handles = []

    def make_hook(layer_index):
        def hook(module, inputs, output):
            if not controller.enabled:
                return output
            reshaped = output.view(output.shape[0], output.shape[1], n_heads, 3 * head_dim)
            layer_directions = controller.directions.get(layer_index)
            if layer_directions is None:
                return output
            for head in range(n_heads):
                if not controller.sink_mask[layer_index, head]:
                    continue
                direction = layer_directions[head]
                if direction[0] != direction[0]:
                    continue
                for position in controller.far_positions:
                    query = reshaped[0, position, head, 0:head_dim]
                    reshaped[0, position, head, 0:head_dim] = project_out(query, direction)
            return reshaped.view(output.shape)
        return hook

    for layer_index in range(int(model.config.num_hidden_layers)):
        module = model.gpt_neox.layers[layer_index].attention.query_key_value
        handles.append(module.register_forward_hook(make_hook(layer_index)))
    controller._handles = handles
    return controller


def attentions_of(model, enc):
    with torch.no_grad():
        out = model(**enc, output_attentions=True, use_cache=False)
    return torch.stack([a[0] for a in out.attentions]).to("cpu", torch.float32)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_for_model(emit, name, revision):
    model, tok = load_model(name, revision=revision)
    arch = ca.model_arch(model)
    model_type, n_layers, n_heads, n_kv_heads, head_dim = arch
    n_cells = n_layers * n_heads

    emit("")
    emit(f"LEG 28 — QUERY-SIDE MECHANISM OF THE BYTE-TOKEN SINK  —  {name}  ({model_type})")
    emit("do sink-head QUERIES align with the byte-fragment's centered KEY DIRECTION, does that")
    emit("alignment explain the family, is it head-specific, and does projecting it out collapse")
    emit("the sink? BOS is the key-side contrast.")

    if model_type != "gpt_neox":
        emit(f"  [unsupported] GPT-NeoX fused-QKV layout required; {model_type!r} not run.")
        return

    # ---- Sink-head set from the emoji carriers (as in legs 10/11/27) ----
    emoji_items = ca.bs06.load_stimuli()["groups"]["A_smp_pictographs"]["items"]
    emoji_records = []
    template_index = 0
    for item in emoji_items:
        emoji = item["emoji"]
        template = ca.CARRIER_TEMPLATES[template_index % len(ca.CARRIER_TEMPLATES)]
        template_index = template_index + 1
        keyed = s27.prepare_keyed(model, tok, template, emoji, arch)
        if keyed is not None:
            emoji_records.append(keyed)
    if len(emoji_records) == 0:
        emit("  no F0 9F stimulus could be prepared; nothing to run.")
        return

    emoji_received_list = []
    baseline_received_list = []
    for record in emoji_records:
        emoji_received_list.append(record["received"])
        baseline_list = []
        for position in record["query_indices"]:
            others = ca._without(record["query_indices"], position)
            baseline_list.append(ca.received_to_key(record["cap"].attentions, position, others))
        baseline_received_list.append(ca._mean_arrays(baseline_list))
    emoji_received_mean = ca._mean_arrays(emoji_received_list)
    baseline_received_mean = ca._mean_arrays(baseline_received_list)
    sink_mask = ca.sink_head_mask(emoji_received_mean, baseline_received_mean, ca.SINK_HEAD_RATIO)
    sink_count = ca.count_true(sink_mask)
    emit("")
    emit(f"  F0 9F sink-head set = {sink_count} of {n_cells} cells; {len(emoji_records)} emoji stimuli")
    if sink_count == 0:
        emit("  no sink heads; cannot measure query alignment.")
        return

    # Precompute per-stimulus centroids (over the following/ordinary positions).
    for record in emoji_records:
        record["key_centroid"] = per_head_centroid(record["qkv"]["key"], record["query_indices"], n_layers, n_heads, head_dim)
        record["query_centroid"] = per_head_centroid(record["qkv"]["query"], record["query_indices"], n_layers, n_heads, head_dim)

    # The rare-word direction (imported into the emoji queries as the matched contrast).
    word_template = ca.CARRIER_TEMPLATES[0]
    rare_record = s27.prepare_keyed(model, tok, word_template, RARE_WORD, arch)
    rare_directions = None
    if rare_record is not None:
        rare_key_centroid = per_head_centroid(rare_record["qkv"]["key"], rare_record["query_indices"], n_layers, n_heads, head_dim)
        rare_directions = centered_direction_lh(rare_record, rare_key_centroid, rare_record["lead_index"], n_layers, n_heads)
    random_dirs = random_directions_lh(n_layers, n_heads, head_dim, RANDOM_SEED)

    # ---------------- STEP 1 + 2: alignment of sink / non-sink queries with directions ----------------
    emit("")
    emit("STEP 1/2 — RAW far-query projection onto a key DIRECTION (mean over heads; fraction of")
    emit("           heads with positive mean projection). The projection q.d is the signed score")
    emit("           advantage the key gets; a positive sink-head projection = queries seek it.")
    bf_proj = []
    bf_frac = []
    bfnon_proj = []
    bfnon_frac = []
    rare_proj = []
    rand_proj = []
    bos_proj = []
    bos_frac = []
    for record in emoji_records:
        bf_dirs = centered_direction_lh(record, record["key_centroid"], record["lead_index"], n_layers, n_heads)
        bos_dirs = centered_direction_lh(record, record["key_centroid"], 0, n_layers, n_heads)
        proj, frac, _ = sink_alignment_stats(record, sink_mask, bf_dirs, True)
        bf_proj.append(proj)
        bf_frac.append(frac)
        proj_n, frac_n, _ = sink_alignment_stats(record, sink_mask, bf_dirs, False)
        bfnon_proj.append(proj_n)
        bfnon_frac.append(frac_n)
        proj_b, frac_b, _ = sink_alignment_stats(record, sink_mask, bos_dirs, True)
        bos_proj.append(proj_b)
        bos_frac.append(frac_b)
        if rare_directions is not None:
            proj_r, _, _ = sink_alignment_stats(record, sink_mask, rare_directions, True)
            rare_proj.append(proj_r)
        proj_rand, _, _ = sink_alignment_stats(record, sink_mask, random_dirs, True)
        rand_proj.append(proj_rand)

    align_bf = s27.mean_of(bf_proj)
    frac_bf = s27.mean_of(bf_frac)
    align_bf_non = s27.mean_of(bfnon_proj)
    frac_bf_non = s27.mean_of(bfnon_frac)
    align_rare = s27.mean_of(rare_proj)
    align_rand = s27.mean_of(rand_proj)
    align_bos = s27.mean_of(bos_proj)
    frac_bos = s27.mean_of(bos_frac)
    emit(f"  sink heads  -> byte-fragment direction : proj {align_bf:+.3f}, frac heads +ve {frac_bf:.2f}")
    emit(f"  sink heads  -> rare-word direction      : proj {align_rare:+.3f}")
    emit(f"  sink heads  -> random direction         : proj {align_rand:+.3f}")
    emit(f"  NON-sink    -> byte-fragment direction  : proj {align_bf_non:+.3f}, frac heads +ve {frac_bf_non:.2f}")
    direction_specific = (align_bf == align_bf and align_rare == align_rare and align_rand == align_rand
                          and align_bf > align_rare and align_bf > align_rand and frac_bf > 0.6)
    head_specific = (frac_bf == frac_bf and frac_bf_non == frac_bf_non and frac_bf > frac_bf_non)
    emit(f"    sink queries seek the byte-fragment direction (proj > rare/random, >60% heads +ve)? "
         f"{'YES' if direction_specific else 'NO'};  head-specific (more than non-sink)? "
         f"{'YES' if head_specific else 'NO'}")

    # ---------------- STEP 3: family correlation (query alignment vs sink strength) ----------------
    emit("")
    emit("STEP 3 — does sink-head query ALIGNMENT order the exposed family like its SINK STRENGTH?")
    family_records = {}
    for key_name, character, expected_lead, label in EXPOSED_LEADS:
        record = s27.prepare_keyed(model, tok, word_template, character, arch)
        if record is None:
            continue
        raw = record["lead_bytes"]
        ok = len(raw) >= len(expected_lead)
        for i in range(len(expected_lead)):
            if not ok:
                break
            if raw[i] != expected_lead[i]:
                ok = False
        if not ok:
            continue
        record["key_centroid"] = per_head_centroid(record["qkv"]["key"], record["query_indices"], n_layers, n_heads, head_dim)
        record["query_centroid"] = per_head_centroid(record["qkv"]["query"], record["query_indices"], n_layers, n_heads, head_dim)
        family_records[key_name] = record

    fam_names = []
    fam_aligns = []
    fam_strengths = []
    for key_name in FAMILY_FOR_CORRELATION:
        record = family_records.get(key_name)
        if record is None:
            continue
        dirs = centered_direction_lh(record, record["key_centroid"], record["lead_index"], n_layers, n_heads)
        alignment, _, _ = sink_alignment_stats(record, sink_mask, dirs, True)
        strength = s27.mean_over_sink(record["received"], sink_mask)
        fam_names.append(key_name)
        fam_aligns.append(alignment)
        fam_strengths.append(strength)
        emit(f"    {key_name:14} query-projection {alignment:+.4f}   sink-strength {strength:>8.4f}")
    if len(fam_names) < MIN_FAMILY_FOR_CORRELATION:
        emit(f"    [underpowered] only {len(fam_names)} family members (need {MIN_FAMILY_FOR_CORRELATION}); "
             "rank correlation not read.")
        family_rho = float("nan")
    else:
        family_rho = s27.spearman_rho(fam_aligns, fam_strengths)
        emit(f"    Spearman rho(query alignment, sink strength) over {len(fam_names)} leads = {family_rho:.3f}")

    # ---------------- STEP 4: BOS contrast (already measured align_bos) ----------------
    emit("")
    emit("STEP 4 — BOS contrast: is the classic BOS sink ALSO query-alignment-driven?")
    emit(f"  sink heads -> BOS direction : proj {align_bos:+.3f}, frac heads +ve {frac_bos:.2f}   "
         f"(vs byte-fragment proj {align_bf:+.3f}, frac {frac_bf:.2f})")
    bos_distinct = (align_bos == align_bos and align_bf == align_bf and frac_bos == frac_bos
                    and frac_bf == frac_bf and align_bf > align_bos and frac_bf > frac_bos)
    emit(f"    byte-fragment query-seeking exceeds BOS? {'YES' if bos_distinct else 'NO'} "
         "(YES = two sinks, two mechanisms)")

    # ---------------- STEP 5: causal projection ----------------
    emit("")
    emit("STEP 5 — causal: project the byte-fragment direction OUT of the sink-head far queries")
    controller = install_query_projection(model, n_heads, head_dim)
    clean_bf = []
    proj_bf = []
    clean_ord = []
    proj_ord = []
    for record in emoji_records:
        f0 = record["lead_index"]
        far = record["query_indices"]
        bf_dirs = centered_direction_lh(record, record["key_centroid"], f0, n_layers, n_heads)

        controller.enabled = False
        clean_attn = attentions_of(model, record["enc"])
        clean_bf.append(s27.mean_of(s27.sink_weights_to_key_per_query(clean_attn, sink_mask, f0, far)))
        clean_ord.append(s27.mean_of(s27.sink_weights_to_key_per_query(clean_attn, sink_mask, record["following_key"], far)))

        controller.enabled = True
        controller.directions = bf_dirs
        controller.far_positions = far
        controller.sink_mask = sink_mask
        proj_attn = attentions_of(model, record["enc"])
        controller.enabled = False
        proj_bf.append(s27.mean_of(s27.sink_weights_to_key_per_query(proj_attn, sink_mask, f0, far)))
        proj_ord.append(s27.mean_of(s27.sink_weights_to_key_per_query(proj_attn, sink_mask, record["following_key"], far)))

    clean_bf_mean = s27.mean_of(clean_bf)
    proj_bf_mean = s27.mean_of(proj_bf)
    clean_ord_mean = s27.mean_of(clean_ord)
    proj_ord_mean = s27.mean_of(proj_ord)
    remaining_bf = proj_bf_mean / clean_bf_mean if (clean_bf_mean == clean_bf_mean and clean_bf_mean > 0.0) else float("nan")
    remaining_ord = proj_ord_mean / clean_ord_mean if (clean_ord_mean == clean_ord_mean and clean_ord_mean > 0.0) else float("nan")
    emit(f"  mean sink weight to F0 9F : clean {clean_bf_mean:.4f} -> projected {proj_bf_mean:.4f} "
         f"({remaining_bf:.2f} of clean)")
    emit(f"  mean sink weight to ordinary key (specificity): clean {clean_ord_mean:.4f} -> "
         f"projected {proj_ord_mean:.4f} ({remaining_ord:.2f} of clean)")
    collapsed = remaining_bf == remaining_bf and remaining_bf < COLLAPSE_FRACTION
    specific = (remaining_ord != remaining_ord) or (remaining_bf == remaining_bf and remaining_ord == remaining_ord and remaining_ord > remaining_bf)
    emit(f"    projecting the direction out collapses the F0 9F sink (< {COLLAPSE_FRACTION:g})? "
         f"{'YES' if collapsed else 'NO'};  and spares the ordinary key? {'YES' if specific else 'NO'}")

    # ---------------- READ ----------------
    # The causal projection is the clincher: if removing the byte-fragment key direction from the
    # sink-head queries collapses the F0 9F sink SPECIFICALLY (sparing an ordinary key), the
    # query's component along that direction causally drives the sink. The descriptive projection
    # and the family correlation are supporting signals, weaker because they average a per-head
    # direction over heterogeneous heads.
    emit("")
    emit("READ")
    family_positive = (family_rho == family_rho and family_rho >= 0.5)
    causal_confirmed = collapsed and specific
    emit(f"  descriptive: sink proj {align_bf:+.3f} (frac +ve {frac_bf:.2f}) vs rare {align_rare:+.3f}, "
         f"random {align_rand:+.3f}, non-sink {align_bf_non:+.3f}; family rho {family_rho:.2f}; "
         f"BOS proj {align_bos:+.3f}")
    emit(f"  causal: projecting the direction out leaves {remaining_bf:.2f} of the F0 9F sink while "
         f"the ordinary key keeps {remaining_ord:.2f}")
    if causal_confirmed:
        verdict = "MECHANISM IDENTIFIED (causal): QUERY-SIDE DIRECTIONAL MATCHING"
        support = "supported by the descriptive alignment" if (direction_specific and head_specific) \
            else "the descriptive single-direction summary is weak (per-head directions are heterogeneous, so the mean projection and the n=4 family rho do not cleanly summarise it), but the causal test is unambiguous"
        detail = ("projecting the byte-fragment's centered key direction out of the sink-head far "
                  "queries collapses the F0 9F sink to %.2f of clean while the ordinary key is "
                  "spared (%.2f) — the query's component along that direction causally drives the "
                  "attraction, the query-side analogue of Leg 27's key-scaling. %s.%s"
                  % (remaining_bf, remaining_ord, support,
                     " BOS is NOT query-direction-driven, so it is a distinct mechanism from the classic sink." if bos_distinct else " BOS shows a similar query projection, so this is not cleanly distinct from the classic sink here."))
    elif not collapsed:
        verdict = "QUERY-SIDE DIRECTIONAL MATCHING NOT CONFIRMED"
        detail = ("projecting the byte-fragment key direction out of the sink-head queries does "
                  "NOT collapse the sink (leaves %.2f); a single key direction is not what the "
                  "queries use. Mechanism left open — likely a multi-direction / subspace effect."
                  % (remaining_bf if remaining_bf == remaining_bf else float("nan")))
    else:
        verdict = "PARTIAL"
        detail = ("the projection collapses the F0 9F sink (leaves %.2f) but is NOT specific "
                  "(ordinary key also moved to %.2f), so directional targeting is not cleanly "
                  "isolated. Reported without a tidy verdict."
                  % (remaining_bf if remaining_bf == remaining_bf else float("nan"),
                     remaining_ord if remaining_ord == remaining_ord else float("nan")))
    emit(f"  {verdict}: {detail}")
    emit("")
    emit("  Note: alignment is measured on centered pre-rotary vectors (rotary touches only "
         "16/64 dims, which encode position, not the content deviation); attention is read from "
         "post-softmax weights; the n=4 family correlation is directional, not powered.")


def main():
    cfg = load_config()
    name, revision = select_model(cfg)
    emit = s27.Emit()
    run_for_model(emit, name, revision)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "outputs", "28_query_side", "summary.txt")
    emit.write(out_path)
    print(f"\n  summary written to {out_path}")


if __name__ == "__main__":
    main()
