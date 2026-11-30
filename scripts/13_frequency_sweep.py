"""Leg 7: frequency sweep — does byte-token sink strength track the TRAINING
FREQUENCY of the lead byte-token, holding byte-length fixed?

    python scripts/13_frequency_sweep.py                 # primary model (Pythia-410M)
    python scripts/13_frequency_sweep.py replication     # Qwen (optional; see caveats)
    python scripts/13_frequency_sweep.py --limit 3       # smoke test: first 3 chars per group
    python scripts/13_frequency_sweep.py --slots first   # one slot per char, as script 06 does

Legs 1-8 found a strong NARROW sink on the [F0 9F] lead token (shared by the whole
U+1F000-1FFFF plane), and the F0 control (script 12) showed the sink follows the
TOKEN, not emoji-ness and not "any 4-byte character". Open question: WHICH lead
byte-tokens sink, and does sink strength scale with how frequent that lead is?

HYPOTHESIS (tested, not assumed): among characters that FRAGMENT, a common-prefix
lead (early BPE merge = low vocab id) sinks; a rare-prefix lead (late merge = high
vocab id) does not. Fully-merged characters have NO lead fragment and therefore no
sink -- they are the high-frequency extreme, reported as a SEPARATE category, not
entered into the frequency-vs-sink correlation.

Frequency axis = the BPE MERGE RANK of the lead token (no corpus is tokenised):
  lead id >= 256  -> merge rank = id - 256   (lower rank = earlier merge = commoner)
  lead id  < 256  -> a base byte: "maximally frequent by construction".
The script verifies, for this tokenizer, that ids 0..255 really are the 256 single
bytes before trusting the id-256 mapping, and prints the offset it found.

Additive. New file only. It reuses, WITHOUT modifying, through script 12:
  - capture, span location and the fixed 64-token far block     (04 via 05, 12.measure)
  - 05's single-key received attention                          (05.fragment_received)
  - the ordinary-word per-head baseline                         (12.build_baseline)
  - 06's head-aware sink rule and byte formatting               (06.is_sink / format_bytes)
  - 07's peak_ratio / broad_share / NARROW-NON class            (07.condition_metrics)
  - 08's sink-head rule                                         (08.sink_head_mask)
with the SAME cut-offs the F0 control used, so frag_max and the classes line up
with the emoji and F0 runs. Outputs go to outputs/frequency_sweep/.

Pilot; descriptive only, no inferential test. Inherited cut-offs are provisional.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from functools import partial

from _bootstrap import ROOT

import numpy as np
import torch
import transformers
import yaml
from c2.probes import build_contexts
from c2.tokaudit import token_bytes
from eas.capture import capture_attention

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_script(filename, name):
    """Import a numbered script by path (a name starting with a digit cannot be imported)."""
    path = os.path.join(ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse, do not reimplement. Script 12 pulls in 05/06/07/08 and owns measure/baseline.
f0 = _load_script("12_f0_control.py", "f0_control")
bs = f0.bs    # 06 byte-structure
ns = f0.ns    # 07 narrow-sink
vd = f0.vd    # 08 value-state-drain (sink_head_mask)
frag = f0.frag  # 05 fragment module (frag.mmc == 04)


STIMULI_PATH = os.path.join(ROOT, "config", "frequency_sweep_stimuli.yaml")
MASTER_PATH = os.path.join(ROOT, "config", "master_stimuli.yaml")
DEFAULT_REF_PATH = os.path.join(ROOT, "config", "emoji_stimuli.yaml")
OUT_ROOT = os.path.join(ROOT, "outputs", "frequency_sweep")

PILOT_LABEL = "DEVELOPMENT PILOT – not confirmatory results"
DESCRIPTIVE_LABEL = "DESCRIPTIVE – frag_max, classes and a rank correlation only, not the pre-registered test"

# Fate of each candidate character after it is tokenised in the real probe slot.
FATE_FRAGMENTED = "fragmented"           # span > 1 token: kept, lead = first token
FATE_MERGED = "fully_merged"             # span == 1 token: no lead fragment, excluded
FATE_BOUNDARY = "boundary_crossing"      # no clean slot located: dropped (as # / * were)


# ---------------------------------------------------------------------------
# Small helpers (kept local so this file depends on nothing new)
# ---------------------------------------------------------------------------
def load_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def reference_group(stimuli_path):
    """The R_reference ordinary words, from the master set if present, else the leg-3 set."""
    path = stimuli_path if os.path.exists(stimuli_path) else DEFAULT_REF_PATH
    data = load_yaml(path)
    return data["groups"]["R_reference"], os.path.relpath(path, ROOT)


def utf8_len(char):
    return len(char.encode("utf-8"))


def mean_se(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if isinstance(value, float) and np.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


class Report:
    """Print and keep every line, so summary.txt is exactly what was shown."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)


# ---------------------------------------------------------------------------
# Frequency proxy: verify the base-byte block, then map id -> merge rank
# ---------------------------------------------------------------------------
def base_byte_block(tok):
    """How many of ids 0..255 decode to exactly one byte, and where that block ends.

    Returns (n_single_byte, contiguous_from_zero) where contiguous_from_zero is the
    largest N such that ids 0..N-1 all decode to a single byte. If that equals 256
    the id-256 merge-rank mapping is sound as written; otherwise the script reports
    the real boundary and still uses id < 256 == base byte as a conservative rule.
    """
    n_single = 0
    contiguous = 0
    still_contiguous = True
    vocab = tok.vocab_size
    for tid in range(256):
        if tid >= vocab:
            still_contiguous = False
            continue
        raw = token_bytes(tok, tid)
        if len(raw) == 1:
            n_single = n_single + 1
            if still_contiguous:
                contiguous = contiguous + 1
        else:
            still_contiguous = False
    return n_single, contiguous


def frequency_of_lead(lead_byte_len, lead_id):
    """(is_base_byte, merge_rank). merge_rank is None for a base byte.

    "Base byte" is decided by the lead token's actual byte length (one raw byte),
    NOT by id < 256: this tokenizer does not keep the 256 base bytes at ids 0..255,
    so a lone-byte token can carry any id. For a MERGED multi-byte lead, the id-256
    value orders merged tokens among themselves (lower = earlier merge = commoner).
    """
    if lead_byte_len == 1:
        return True, None
    return False, lead_id - 256


# ---------------------------------------------------------------------------
# Spearman rank correlation, by hand (no scipy): Pearson on the ranks
# ---------------------------------------------------------------------------
def _rank(values):
    """Fractional ranks (ties get the average rank), explicit loops."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j = j + 1
        average_rank = (i + j) / 2.0 + 1.0  # ranks are 1-based
        k = i
        while k <= j:
            ranks[order[k]] = average_rank
            k = k + 1
        i = j + 1
    return ranks


def spearman(xs, ys):
    """Spearman rho and n. Returns (rho, n); rho is nan when it cannot be formed."""
    if len(xs) != len(ys) or len(xs) < 3:
        return float("nan"), len(xs)
    rx = _rank(xs)
    ry = _rank(ys)
    n = len(xs)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    num = 0.0
    den_x = 0.0
    den_y = 0.0
    for i in range(n):
        dx = rx[i] - mean_x
        dy = ry[i] - mean_y
        num = num + dx * dy
        den_x = den_x + dx * dx
        den_y = den_y + dy * dy
    if den_x <= 0.0 or den_y <= 0.0:
        return float("nan"), n
    return num / (den_x ** 0.5 * den_y ** 0.5), n


# ---------------------------------------------------------------------------
# Screen one candidate character: fragmented / merged / boundary-crossing
# ---------------------------------------------------------------------------
def screen_char(model, tok, contexts, char, first_only):
    """Tokenise the char in the real probe slot and decide its fate.

    Reuses 12.measure (which reuses 04's capture_and_locate span rule). A char that
    locates in no slot is boundary-crossing; one whose span is a single token is
    fully merged; one whose span has >1 token is fragmented with a clean lead.
    Returns a dict with the fate and, when fragmented, the lead arrays.
    """
    m = f0.measure(model, tok, contexts, char, first_only=first_only)
    if m is None:
        return {"fate": FATE_BOUNDARY}
    n_tokens = int(m["frags"].shape[0])
    if n_tokens <= 1:
        return {"fate": FATE_MERGED, "lead_bytes": m["lead_bytes"], "lead_id": m["lead_id"],
                "n_slots": m["n_slots"]}
    lead_lh = m["frags"][0]
    return {"fate": FATE_FRAGMENTED, "lead_lh": lead_lh, "lead_bytes": m["lead_bytes"],
            "lead_id": m["lead_id"], "n_tokens": n_tokens, "n_slots": m["n_slots"]}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(model_key, slots, limit, device, dtype):
    cfg = f0.load_config()  # _bootstrap.load_config, reached through script 12's import
    if model_key not in cfg:
        raise SystemExit(f"unknown model key {model_key!r}; use 'primary' or 'replication'")
    name = cfg[model_key]["name"]
    revision = cfg[model_key].get("revision")
    tag = {"primary": "pythia410m", "replication": "qwen25_05b"}.get(model_key, model_key)

    stimuli = load_yaml(STIMULI_PATH)
    say = Report()
    t0 = time.time()
    label = PILOT_LABEL if limit is not None else DESCRIPTIVE_LABEL

    model, tok = frag.mmc.load_model(name, revision=revision, device=device, dtype=dtype)
    frag.mmc.capture_attention = partial(capture_attention, device=device)
    contexts = build_contexts(tok)
    first_only = slots == "first"

    say(label)
    say(f"\nFREQUENCY SWEEP  —  {name}")
    say(f"candidates from {os.path.relpath(STIMULI_PATH, ROOT)}")
    say(f"lead token only; fixed 64-token far block; "
        f"{'first slot only' if first_only else 'mean over all 16 slots'}"
        + (f"; first {limit} chars per group" if limit else ""))

    # Frequency proxy sanity: are ids 0..255 really the base bytes?
    n_single, contiguous = base_byte_block(tok)
    say(f"\nFREQUENCY PROXY  = BPE merge rank (id - 256). No external corpus is tokenised.")
    say(f"   base-byte check: {n_single} of ids 0..255 decode to a single byte"
        + (f"; ids 0..{contiguous - 1} form a contiguous base-byte block." if contiguous > 0
           else " — but they are NOT a contiguous 0..255 block (id 0 is already a merged token)."))
    if contiguous != 256:
        say(f"   NOTE: this tokenizer does not place the 256 base bytes at ids 0..255, so a literal")
        say(f"   'merge rank = id - 256' is only approximate. What the script relies on is weaker and")
        say(f"   holds regardless: a single-byte token (id of a lone byte) is flagged 'base byte', and")
        say(f"   merged multi-byte lead tokens are ordered among THEMSELVES by id (lower = earlier merge).")

    # Baseline (identical to the F0 control's)
    ref_group, ref_rel = reference_group(MASTER_PATH)
    say(f"\nordinary-word baseline from {ref_rel}")
    baseline = f0.build_baseline(model, tok, contexts, ref_group, first_only)

    # ---- screen every candidate ----
    fragmented = []   # rows kept for sink measurement
    merged = []       # reported category, excluded from correlation
    boundary = []     # dropped
    for group_name in stimuli["groups"]:
        group = stimuli["groups"][group_name]
        items = group["items"]
        if limit is not None:
            items = items[:limit]
        for item in items:
            char = item["char"]
            result = screen_char(model, tok, contexts, char, first_only)
            common_fields = {
                "group": group_name, "char": char, "name": item.get("name", ""),
                "codepoint": item.get("codepoint", ""), "char_bytes": bs.format_bytes(char.encode("utf-8")),
                "char_byte_len": utf8_len(char), "fate": result["fate"],
            }
            if result["fate"] == FATE_BOUNDARY:
                say(f"  [drop] {char} ({item.get('name','')}): no clean probe slot (boundary-crossing)")
                boundary.append(common_fields)
                continue
            lead_byte_len = len(result["lead_bytes"])
            is_base, merge_rank = frequency_of_lead(lead_byte_len, result["lead_id"])
            common_fields.update({
                "lead_bytes": bs.format_bytes(result["lead_bytes"]),
                "lead_token_id": result["lead_id"], "lead_byte_len": lead_byte_len,
                "is_base_byte": is_base, "merge_rank": merge_rank, "n_slots": result["n_slots"],
            })
            if result["fate"] == FATE_MERGED:
                merged.append(common_fields)
                continue
            lead_lh = result["lead_lh"]
            metrics = ns.condition_metrics(lead_lh, baseline)
            is_sink, share = bs.is_sink(lead_lh, baseline)
            common_fields.update({
                "n_tokens": result["n_tokens"],
                "frag_max": float(lead_lh.max()), "frag_mean": float(lead_lh.mean()),
                "peak_ratio": float(metrics["peak_ratio"]), "broad_share": float(metrics["broad_share"]),
                "extreme_count": int(metrics["extreme_count"]), "cls": metrics["cls"],
                "is_sink": bool(is_sink), "sink_share": float(share), "lead_lh": lead_lh,
            })
            fragmented.append(common_fields)

    say(f"\nscreened {len(fragmented) + len(merged) + len(boundary)} candidates: "
        f"{len(fragmented)} fragmented, {len(merged)} fully merged, {len(boundary)} boundary-crossing")

    # ---- fully-merged category (a result, not a zero) ----
    say("\nFULLY MERGED  (one token = the whole character; no lead fragment, EXCLUDED from the correlation)")
    if not merged:
        say("   (none)")
    else:
        say(f"   {'char':<4} {'bytes':<14} {'len':>3}  {'lead id':>8}  {'merge rank':>10}  name")
        for row in merged:
            rank_text = "base-byte" if row["is_base_byte"] else str(row["merge_rank"])
            say(f"   {row['char']:<4} {row['char_bytes']:<14} {row['char_byte_len']:>3}  "
                f"{row['lead_token_id']:>8}  {rank_text:>10}  {row['name']}")
        say("   these are the high-frequency extreme: common characters merge, so there is no")
        say("   lead fragment to sink. Reported here, not scored as sink strength 0.")

    # ---- aggregate by lead token ----
    by_lead = {}
    for row in fragmented:
        lead_id = row["lead_token_id"]
        if lead_id not in by_lead:
            by_lead[lead_id] = []
        by_lead[lead_id].append(row)

    lead_rows = []
    for lead_id in by_lead:
        members = by_lead[lead_id]
        stack = np.stack([member["lead_lh"] for member in members])
        mean_lh = np.mean(stack, axis=0)
        metrics = ns.condition_metrics(mean_lh, baseline)
        mask = vd.sink_head_mask(mean_lh, baseline, vd.SINK_HEAD_RATIO)
        is_base, merge_rank = frequency_of_lead(members[0]["lead_byte_len"], lead_id)
        lead_rows.append({
            "lead_token_id": lead_id,
            "lead_bytes": members[0]["lead_bytes"],
            "decoded": tok.decode([lead_id]),
            "char_byte_len": members[0]["char_byte_len"],
            "lead_byte_len": members[0]["lead_byte_len"],
            "is_base_byte": is_base, "merge_rank": merge_rank,
            "frag_max": float(mean_lh.max()),
            "peak_ratio": float(metrics["peak_ratio"]), "broad_share": float(metrics["broad_share"]),
            "extreme_count": int(metrics["extreme_count"]), "cls": metrics["cls"],
            "n_sink_heads": int(mask.sum()), "n_chars": len(members),
        })

    # sort for the table: by byte-length then merge rank (base bytes first)
    def _sort_key(row):
        rank_key = -1 if row["is_base_byte"] else row["merge_rank"]
        return (row["char_byte_len"], rank_key)
    lead_rows.sort(key=_sort_key)

    # ---- per-lead-token table ----
    say("\nPER LEAD TOKEN  (fragmented chars, aggregated by lead token; cut-offs from the F0 control)")
    say(f"   {'lead':<10} {'decoded':<10} {'char len':>8} {'base?':>5} {'merge rank':>10} "
        f"{'frag_max':>9} {'class':>8} {'#sink hd':>8} {'#chars':>6}")
    for row in lead_rows:
        rank_text = "-" if row["is_base_byte"] else str(row["merge_rank"])
        decoded = repr(row["decoded"])
        if len(decoded) > 10:
            decoded = decoded[:9] + "…"
        say(f"   {row['lead_bytes']:<10} {decoded:<10} {row['char_byte_len']:>8} "
            f"{('yes' if row['is_base_byte'] else 'no'):>5} {rank_text:>10} "
            f"{fmt(row['frag_max']):>9} {row['cls']:>8} {row['n_sink_heads']:>8} {row['n_chars']:>6}")

    # ---- headline: within-byte-length contrasts ----
    say("\nWITHIN-BYTE-LENGTH CONTRASTS  (frequency and length are confounded ACROSS bins,")
    say("so the clean test is within a single byte-length: common lead vs rare lead)")
    by_len = {}
    for row in lead_rows:
        by_len.setdefault(row["char_byte_len"], []).append(row)
    for blen in sorted(by_len):
        members = by_len[blen]
        say(f"\n   {blen}-byte characters ({len(members)} lead tokens):")
        all_base = True
        for row in members:
            if not row["is_base_byte"]:
                all_base = False
        merged_leads = []
        base_leads = []
        for row in members:
            rank_text = "base-byte" if row["is_base_byte"] else f"rank {row['merge_rank']}"
            say(f"      {row['lead_bytes']:<8} {rank_text:<12} frag_max {fmt(row['frag_max']):>7}  "
                f"{row['cls']:<8} ({row['n_chars']} chars)")
            if row["is_base_byte"]:
                base_leads.append(row)
            else:
                merged_leads.append(row)
        if all_base:
            say("      note: every lead here is a BASE BYTE (the prefix never earned a merge; maximally")
            say("      frequent as a byte). This bin shows length effects but no within-bin frequency variation.")
        elif merged_leads and base_leads:
            # The real frequency axis here: a COMMON prefix earns a BPE merge (one multi-byte
            # lead token); a RARE prefix stays the bare leading byte. Contrast the two.
            merged_sink = _any_sink(merged_leads)
            base_sink = _any_sink(base_leads)
            say(f"      MERGED-vs-BASE: {len(merged_leads)} merged-prefix lead(s) "
                f"[{_class_list(merged_leads)}] vs {len(base_leads)} bare base-byte lead(s) "
                f"[{_class_list(base_leads)}].")
            if merged_sink and not base_sink:
                say("      -> the frequent prefix that merged into a lead token SINKS; the rarer prefixes,")
                say("         which stayed bare bytes, do NOT. Frequency acts through merge formation.")
        # Spearman within this byte-length bin (merge rank vs frag_max), base bytes excluded
        xs = []
        ys = []
        for row in members:
            if row["is_base_byte"]:
                continue
            xs.append(float(row["merge_rank"]))
            ys.append(row["frag_max"])
        rho, n = spearman(xs, ys)
        if n >= 3:
            say(f"      Spearman(merge rank, frag_max) over {n} merged-lead tokens: rho = {fmt(rho)}")
            say("      (negative rho = commoner lead -> stronger sink, the hypothesis's direction)")
        else:
            say(f"      Spearman not formed here ({n} merged-lead tokens; needs >= 3)")

    # ---- tie back to the known narrow head, and the one-line read ----
    say("\nTIE-BACK")
    f0_9f_rows = []
    rare_4byte_rows = []
    for row in lead_rows:
        if row["char_byte_len"] == 4 and row["lead_bytes"].replace(" ", "") == "F09F":
            f0_9f_rows.append(row)
        elif row["char_byte_len"] == 4:
            rare_4byte_rows.append(row)
    if f0_9f_rows and rare_4byte_rows:
        common_cls = f0_9f_rows[0]["cls"]
        rare_classes = set()
        for row in rare_4byte_rows:
            rare_classes.add(row["cls"])
        say(f"   4-byte common lead F0 9F is {common_cls}; the rare 4-byte leads are "
            f"{sorted(rare_classes)} — the known narrow sink "
            + ("appears on the common lead and is weaker/absent on the rare leads"
               if common_cls == "NARROW" else "does not reproduce cleanly here (see classes above)") + ".")
    else:
        say("   not enough fragmented 4-byte leads on both sides to make the F0 9F vs rare contrast.")

    say("\nONE-LINE READ")
    read = one_line_read(by_len)
    say(f"   {read}")

    say("\nCAVEATS")
    say("   - Pilot; descriptive only, no inferential test (consistent with the proposal's delta=0.05 note).")
    say("   - Cut-offs (sink-head ratio, EXTREME_K, peak-ratio bar) are inherited from the F0 control and provisional.")
    say("   - Frequency is the BPE merge-rank proxy; no corpus was tokenised.")
    say("   - 'Fully merged, no lead fragment' is a reported category, not a zero in the correlation.")
    if model_key == "replication":
        say("   - Qwen holds many of these whole and has no comparable narrow head; read the fragmented subset only.")

    run_dir = write_outputs(tag, slots, limit, label, name, revision, model_key, device, dtype,
                            lead_rows, fragmented, merged, boundary, baseline, by_lead,
                            n_single, contiguous, ref_rel, say, t0)
    say(f"\nwrote {os.path.relpath(run_dir, ROOT)}  ({time.time() - t0:.0f} s)")
    with open(os.path.join(run_dir, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(say.lines) + "\n")
    return run_dir


def _is_sink_class(cls):
    return cls in (ns.CLASS_NARROW, ns.CLASS_BROAD)


def _any_sink(rows):
    for row in rows:
        if _is_sink_class(row["cls"]):
            return True
    return False


def _class_list(rows):
    seen = []
    for row in rows:
        if row["cls"] not in seen:
            seen.append(row["cls"])
    return ", ".join(seen)


def one_line_read(by_len):
    """Does sink strength track lead-token frequency, holding byte-length fixed?

    The frequency axis as the tokenizer realises it: a frequent prefix earns a BPE
    merge (one multi-byte lead token); a rare one stays the bare leading byte. So
    within each byte-length we contrast merged-prefix leads against base-byte leads,
    and, when several merged leads exist, read their rank ordering too.
    """
    verdicts = []
    for blen in sorted(by_len):
        members = by_len[blen]
        merged_rows = []
        base_rows = []
        for row in members:
            if row["is_base_byte"]:
                base_rows.append(row)
            else:
                merged_rows.append(row)
        if merged_rows and base_rows:
            if _any_sink(merged_rows) and not _any_sink(base_rows):
                verdicts.append(f"{blen}-byte: holds (merged-prefix lead sinks, bare base-byte leads do not)")
            elif _any_sink(merged_rows) and _any_sink(base_rows):
                verdicts.append(f"{blen}-byte: both merged and base leads sink")
            elif not _any_sink(merged_rows) and not _any_sink(base_rows):
                verdicts.append(f"{blen}-byte: neither sinks")
            else:
                verdicts.append(f"{blen}-byte: reversed (base-byte lead sinks, merged does not)")
        elif len(merged_rows) >= 2:
            merged_rows.sort(key=lambda r: r["merge_rank"])
            commonest = merged_rows[0]
            rarest = merged_rows[-1]
            if _is_sink_class(commonest["cls"]) and not _is_sink_class(rarest["cls"]):
                verdicts.append(f"{blen}-byte: holds (commoner {commonest['lead_bytes']} sinks, rarer {rarest['lead_bytes']} does not)")
            else:
                verdicts.append(f"{blen}-byte: no clean common>rare gap among merged leads")
        elif base_rows and not merged_rows:
            verdicts.append(f"{blen}-byte: only bare base-byte leads fragment here (no frequency contrast possible)")
    if not verdicts:
        return "no byte-length bin offered a lead-token contrast; see the fully-merged category and the table."
    return "holding byte-length fixed — " + "; ".join(verdicts)


def write_outputs(tag, slots, limit, label, name, revision, model_key, device, dtype,
                  lead_rows, fragmented, merged, boundary, baseline, by_lead,
                  n_single, contiguous, ref_rel, say, t0):
    os.makedirs(OUT_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(OUT_ROOT, f"{tag}_{slots}{'_limit' + str(limit) if limit else ''}_{stamp}")
    os.makedirs(run_dir)

    lead_fields = ["lead_token_id", "lead_bytes", "decoded", "char_byte_len", "lead_byte_len",
                   "is_base_byte", "merge_rank", "frag_max", "peak_ratio", "broad_share",
                   "extreme_count", "cls", "n_sink_heads", "n_chars"]
    with open(os.path.join(run_dir, "by_lead_token.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=lead_fields, extrasaction="ignore")
        writer.writeheader()
        for row in lead_rows:
            writer.writerow(row)

    char_fields = ["group", "char", "name", "codepoint", "char_bytes", "char_byte_len", "fate",
                   "lead_bytes", "lead_token_id", "lead_byte_len", "is_base_byte", "merge_rank",
                   "n_tokens", "n_slots", "frag_max", "frag_mean", "peak_ratio", "broad_share",
                   "extreme_count", "cls", "is_sink", "sink_share"]
    with open(os.path.join(run_dir, "by_char.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=char_fields, extrasaction="ignore")
        writer.writeheader()
        for row in fragmented:
            writer.writerow(row)
        for row in merged:
            writer.writerow(row)
        for row in boundary:
            writer.writerow(row)

    arrays = {"baseline": baseline}
    for lead_id in by_lead:
        members = by_lead[lead_id]
        arrays[f"lead_{lead_id}"] = np.stack([member["lead_lh"] for member in members])
    np.savez_compressed(os.path.join(run_dir, "arrays.npz"), **arrays)

    # Optional plot: frag_max vs merge rank, coloured by byte-length. Data never
    # depends on it; matplotlib is missing in some of our envs, so guard the import.
    plot_note = _try_plot(run_dir, lead_rows)

    manifest = {
        "label": label, "model": name, "revision": revision, "model_key": model_key,
        "device": device, "dtype": str(dtype), "slots": slots, "limit": limit,
        "stimuli": {"file": os.path.relpath(STIMULI_PATH, ROOT), "sha256": sha256_file(STIMULI_PATH)},
        "reference": ref_rel,
        "frequency_proxy": {"base_bytes_single": n_single, "contiguous_from_zero": contiguous,
                            "mapping": "merge_rank = lead_id - 256 for lead_id >= 256"},
        "cutoffs": {"sink_head_ratio": vd.SINK_HEAD_RATIO, "extreme_k": ns.EXTREME_K,
                    "peak_ratio_sink_bar": ns.PEAK_RATIO_SINK_BAR, "pass_bar": f0.common.PASS_BAR},
        "counts": {"fragmented": len(fragmented), "merged": len(merged), "boundary": len(boundary),
                   "lead_tokens": len(lead_rows)},
        "plot": plot_note,
        "repo_commit": git_commit(), "seconds": round(time.time() - t0, 1),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__},
    }
    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return run_dir


def _try_plot(run_dir, lead_rows):
    """Save a scatter of frag_max vs merge rank if matplotlib is importable; else skip."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:
        return f"skipped: matplotlib unavailable ({type(error).__name__})"
    xs = []
    ys = []
    lengths = []
    for row in lead_rows:
        if row["is_base_byte"]:
            continue
        xs.append(row["merge_rank"])
        ys.append(row["frag_max"])
        lengths.append(row["char_byte_len"])
    if len(xs) < 2:
        return "skipped: fewer than 2 merged-lead tokens to plot"
    figure, axis = plt.subplots(figsize=(6, 4))
    scatter = axis.scatter(xs, ys, c=lengths, cmap="viridis")
    axis.set_xlabel("lead-token merge rank (lower = commoner)")
    axis.set_ylabel("frag_max (sink strength)")
    axis.set_title("Sink strength vs lead-token frequency")
    figure.colorbar(scatter, label="character byte-length")
    path = os.path.join(run_dir, "frag_max_vs_merge_rank.png")
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    return os.path.basename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="primary", help="primary (Pythia) | replication (Qwen)")
    parser.add_argument("--slots", default="all", choices=["all", "first"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N chars of each group")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    args = parser.parse_args()
    run(args.model, args.slots, args.limit, args.device, getattr(torch, args.dtype))


if __name__ == "__main__":
    main()
