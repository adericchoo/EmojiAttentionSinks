# Emoji Attention Sinks — Results Summary

_Generated 2026-11-26. All numbers below were reproduced from a fresh run of the
analysis scripts; the raw console logs are saved under [`outputs/logs/`](../outputs/logs)._

## The question

Large language models develop **attention sinks**: tokens (classically the
beginning-of-sequence token) that soak up a large share of attention. This study
asks whether **emoji behave like attention sinks**, and if so, **what kind** of
sink — a byte-token-specific one, a narrow or broad one, a value-state drain, an
attention thief, and whether the sink attention does any causal work.

**Models (both run on every leg):**

| role        | model                                               | tokenizer behaviour on emoji                     |
| ----------- | --------------------------------------------------- | ------------------------------------------------ |
| primary     | `EleutherAI/pythia-410m` (GPT-NeoX, byte-level BPE) | **shatters** each emoji into 3–6 raw byte-tokens |
| replication | `Qwen/Qwen2.5-0.5B` (Qwen2)                         | keeps most emoji as **~1 whole token**           |

Pinned to exact commit SHAs in `config/models.yaml`; fp32 for exact, reproducible
attention.

## Headline conclusion

The emoji attention sink is a **byte-token-specific** (the `F0 9F` lead byte that
every `U+1F???` emoji starts with), **position-leading**, **narrow** (few-head)
attention concentration. It is **not** a classic value-state drain, it does **not**
strongly steal attention from its neighbours, and — most striking — the heavy
long-range sink attention is **causally near-idle** for next-token prediction. It
is mechanistically **distinct from the BOS sink** on every axis we tested, and the
whole effect is largely a **byte-fragmentation phenomenon** (strong on Pythia, mostly
absent on whole-token Qwen).

---

## Leg-by-leg results

Each leg is an additive, read-only script. Run per model with
`...\eas\python.exe scripts/NN_*.py [replication]` (omit `replication` for Pythia).

### Leg 0 — Metric validation _(`scripts/02_run_validation.py`)_

Sanity suite for the attention metric. **Both models: ALL PASS** — attention rows
sum to 1, the causal mask holds, captures are deterministic. Scores are trustworthy.
→ `validation_{pythia410m,qwen25_05b}.txt`

### Leg 2 — Meaning-matched control _(`scripts/04_meaning_matched_control.py`)_

Places each emoji and its spelled-out word in the **same** probe slot and scores
attention **per span token** over a fixed 64-token far block (7 pairs).

| model  | mean M(emoji) | mean M(spelled) | mean Δ                      | read                                      |
| ------ | ------------- | --------------- | --------------------------- | ----------------------------------------- |
| Pythia | 0.1649        | 0.1745          | **−0.0096**                 | attention ≈ matches meaning (sink hidden) |
| Qwen   | 0.2521        | 0.1923          | **+0.0598** (all 7 pairs +) | mild whole-token sink                     |

The split tracks fragmentation: **whole-token** emoji (Qwen) look like a mild sink;
**fragmented** emoji (Pythia) dilute to ≈ their meaning _on the span average_.
→ `control_meaning_matched_*.txt`

### Leg 2b — Per-fragment breakdown _(`scripts/05_fragment_breakdown.py`)_

Re-scores each emoji **fragment separately** instead of averaging over the span.
**This flips the Pythia conclusion** — the span-mean had averaged a real sink away.

| model  | hottest fragment                                      | dilution (hottest ÷ span-mean) | mean Δ_maxfrag | read                                                                   |
| ------ | ----------------------------------------------------- | ------------------------------ | -------------- | ---------------------------------------------------------------------- |
| Pythia | **position 0 = `F0 9F`** (decodes `�`), frag_max ≈ 50 | **2.25×**                      | **+0.171**     | hottest emoji fragment out-attracts the hottest spelled token: **YES** |
| Qwen   | the emoji glyph itself                                | 1.03×                          | +0.063         | YES (whole token)                                                      |

**Takeaway: the sink is localized to the first byte-fragment; per-token averaging
hides it.** → `fragment_breakdown_*.txt`

### Leg 3 — Byte structure _(`scripts/06_byte_structure.py`)_

Bins each fragment by its **actual lead byte-token** (raw bytes, not the glyph) and
flags sinks with the project's head-aware 0.60 bar.

- **Peak magnitude cleanly localises the sink to `F0 9F`.** Pythia mean `frag_max`:
  **`F0 9F` = 33.5**, `E2` = 10.2, other = 5.8 (ordinary word ≈ 12, hex lead ≈ 1.3).
  The leading `F0 9F` fragment peaks ~4× an ordinary word. Qwen smaller but same
  ordering (`F0 9F` 4.3 > `E2` 3.5 > other 1.4).
- **But it fails the broad 0.60 head-aware bar** (Pythia share reaching the bar = 0.000).
  The peak is **one huge head** (e.g. 50.9 on a single cell, baseline ≈ 0 there) while
  on half the heads a meaningless fragment gets _less_ than an ordinary word. A
  "sink share 0.000" is **real, not a bug** — it means _concentrated, not broad_.

Honest dual read: the sink tracks `F0 9F` by **peak** (YES) while staying **under**
the broad-sink flag. → `leg3_byte_structure_*.txt`

### Leg 3b — Narrow vs broad _(`scripts/07_narrow_sink.py`)_

A 2-axis map (`peak_ratio` vs `broad_share`) classifies each condition BROAD / NARROW / NON-sink.

| condition           | Pythia                                               | Qwen                              |
| ------------------- | ---------------------------------------------------- | --------------------------------- |
| BOS / first token   | **BROAD** (peak 5.4, share 0.94)                     | **BROAD** (peak 24.0, share 0.95) |
| emoji `F0 9F` lead  | **NARROW** (peak 4.47, share 0.48, 23 extreme heads) | NON-sink (whole token)            |
| punctuation         | BROAD-but-weak (peak 1.10)                           | NON-sink                          |
| ordinary word / hex | NON-sink                                             | NON-sink                          |

**Emoji ≠ punctuation:** emoji is a _narrow high peak_; punctuation is a _shallow
broad elevation_. The byte-fragment sink is a **Pythia / byte-BPE phenomenon** — on
whole-token Qwen only BOS sinks. (`peak_ratio` is the clean discriminator;
`extreme_count` is inflated on near-zero-baseline heads.) → `leg3b_narrow_sink_*.txt`

### Leg 3c — Value-state drain _(`scripts/08_value_state_drain.py`)_

Does the emoji sink also carry a **shrunken value vector** like BOS? (Value states
captured with forward hooks — fused QKV on NeoX, GQA `v_proj` on Qwen.)
`drain_ratio = value_norm(sink) / value_norm(ordinary word)`.

| model  | BOS drain_ratio (calibration) | emoji `F0 9F` drain_ratio |
| ------ | ----------------------------- | ------------------------- |
| Pythia | **0.298** ≪ 1 (BOS drains ✓)  | **1.083** ≈ 1             |
| Qwen   | **0.339** ≪ 1 (BOS drains ✓)  | **0.979** ≈ 1             |

**The emoji is an attention sink WITHOUT a value drain** — it carries a
normal-magnitude value, unlike the BOS "no-op parking spot." Holds on both
architectures. → `leg3c_value_state_drain_*.txt`

### Leg 4 — Attention theft _(`scripts/09_attention_theft.py`)_

Does an inserted emoji **steal** attention from a neighbouring target token, beyond
what any token-count-matched insertion (hex / word) would?

- **Self-sink: strong.** Emoji slot received attention (sink heads) = **2.24**
  (Pythia) / 0.65 (Qwen) vs ~0.26–0.42 for matched controls — it hoards attention
  for _itself_.
- **Theft from the neighbour: essentially none.** Pythia theft vs word **−0.003**,
  vs hex +0.010 (mixed sign) → **NO**. Qwen weak **+0.007** → weak YES, and _local_
  (decays monotonically with distance, but under the 0.01 noise band).

Any redistribution is explained by **insertion length, not emoji-ness**. Weak local
theft on Qwen only; none on Pythia. → `leg4_attention_theft_*.txt`

### Leg 5 — Causal ablation _(`scripts/10_causal_ablation.py`, Pythia only)_

Blocks attention **to** the `F0 9F` key in the 89/384 sink-head cells (pre-softmax
−∞ + renormalise) and measures the change in next-token cross-entropy loss, split by
target. _(GPT-NeoX-specific; Qwen prints "unsupported" — would need Pythia-2.8b.)_

| intervention                          | Δ loss, continuation bytes         | interpretation                        |
| ------------------------------------- | ---------------------------------- | ------------------------------------- |
| **sink-head edge ablation**           | **−0.164** (≈ 0, slightly _helps_) | blocking the sink is a **near-no-op** |
| random non-sink heads (matched count) | **+1.032**                         | _hurts more_ than the sink heads      |
| mean-ablate the `F0 9F` **value**     | **+3.853**                         | the value is **strongly used**        |

**The token IS read** (destroying its value wrecks prediction; even ordinary heads
need its key) **— but the heavy long-range sink heads are not where that read
happens.** The sink attraction itself is **largely idle** for next-token prediction.
This reconciles Leg 3c: not a value drain, the token carries a normal value _that
matters_, yet the sink-head attention is causally near-inert. → `leg5_causal_ablation_pythia410m.txt`

### Leg 11 — Who attends _(`scripts/11_who_attends.py`, source-side re-analysis)_

Clean captures (no intervention) confirming the Leg-5 decoupling: for each query at
distance _d_ from the `F0 9F` key, split attention by sink vs non-sink head group.

| head group   | attention from continuation bytes | attention from distant queries |
| ------------ | --------------------------------- | ------------------------------ |
| **non-sink** | **0.120**                         | 0.014 (sharply peaked near)    |
| **sink**     | 0.113                             | 0.078 (sustained far)          |

Non-sink heads do a **local functional read** at the continuation bytes (the assembly
of the multi-byte emoji); the heavy sink heads hold a **broad long-range attraction**
— the idle sink that Leg 5 could ablate with almost no loss change. (Far-range sink
shape CoV = 0.312 > 0.25: structured, not a perfectly flat park — reported honestly.)
→ `leg11_who_attends_pythia410m.txt`

---

## Overall synthesis

| axis                     | BOS sink (classic) | **Emoji `F0 9F` sink**                                    |
| ------------------------ | ------------------ | --------------------------------------------------------- |
| breadth                  | broad (most heads) | **narrow** (few heads, one huge peak)                     |
| token specificity        | position 0         | **byte-token `F0 9F`, position-leading**                  |
| value state              | **drained** (~0.3) | **normal** (~1.0)                                         |
| steals from neighbours   | —                  | **no** (self-sink only)                                   |
| causal work (next-token) | —                  | **near-idle** (sink heads ablate as a no-op)              |
| tokenizer dependence     | —                  | **byte-BPE / fragmentation** (Pythia yes, Qwen mostly no) |

The emoji sink looks superficially like an attention sink (high attention
concentration on a leading token), but on every mechanistic axis it **diverges from
the canonical BOS sink**. It is best described as a **byte-fragmentation artifact**:
the shared `F0 9F` lead byte of the emoji block becomes a narrow, high-peak,
normal-value attention magnet whose heavy long-range pull does little causal work,
while the real functional "reading" of the emoji is done locally by ordinary heads.

## How to reproduce

```powershell
conda activate eas   # interpreter: C:\Users\aderi\anaconda3\envs\eas\python.exe
# primary = Pythia-410m; add "replication" for Qwen-0.5B
python scripts/02_run_validation.py
python scripts/04_meaning_matched_control.py
python scripts/05_fragment_breakdown.py
python scripts/06_byte_structure.py
python scripts/07_narrow_sink.py
python scripts/08_value_state_drain.py
python scripts/09_attention_theft.py
python scripts/10_causal_ablation.py          # Pythia only
python scripts/11_who_attends.py
```

## Raw logs

All console output lives in [`outputs/logs/`](../outputs/logs), one file per
`{leg}_{model}.txt`. These are the verbatim evidence behind every number above.
