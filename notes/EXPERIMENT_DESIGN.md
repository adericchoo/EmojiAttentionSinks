# Emoji Attention Sinks — Experiment Design, Leg by Leg

*A design-focused companion to `notes/STUDY_WALKTHROUGH.md`. The walkthrough tells the
story and the numbers; this document explains, intuitively, **how each leg is built and
why** — the construction, the measurement, and the controls — with the crucial function
names so you can go straight to the code. Results are only sketched; for them, see the
walkthrough and each leg's `outputs/` log.*

Last updated: 2026-12-02. Covers legs 0–28.

---

## 1. The shared measurement rig

Almost every leg is a variation on one apparatus. Learn it once and each leg reads as a
single twist on it.

### 1.1 The structured probe

A *filler* — an emoji fragment, a word, a hex string, a punctuation mark — is dropped into
a fixed slot inside a long neutral passage:

```
PREFIX  +  header + "\n"  +  [FILLER]  +  tail + " "  +  CONTINUATION
         |— identical tokens before —|              |— fixed 64-token "far block" Q after —|
```

Two choices make different fillers **comparable**, which is the whole point:

- **The slot starts a new line.** A byte-level tokenizer glues a leading *space* onto the
  first filler token, which would shift the slot's start index from one filler to the next.
  A newline is always its own token, so the tokens *before* the slot are byte-identical
  whatever the filler is — and an emoji's lead stays the clean `[F0 9F]` token. This is a
  deliberate controlled-probe choice; it is *not* how emoji usually sit in prose (after a
  space), which is exactly the gap Leg 26 closes.
- **A fixed 64-token "far block" Q** sits a set distance (a 16-token buffer) after the slot.
  Every condition is scored by the *same* number of "voter" queries, so a one-token word and
  a three-token emoji are judged on an equal footing regardless of span length.

Built by `build_contexts` / `make_probe` (`src/c2/probes.py`); one probe is tokenized,
captured, and the filler span located and validated by `capture_and_locate` (`scripts/04`).
The span locator (`src/eas/span.py`) uses offset *overlap* and decode-after-strip, so a
first token that swallows the leading space is still caught and accepted.

### 1.2 The core number — "received attention"

For a target token, sum the attention the far-block queries send *back* to it, separately
per layer and head → an `[L, H]` grid (24×16 = **384** cells on Pythia-410M).
`received_attention` (`src/eas/metric_reference.py`) does this for a whole span;
`fragment_received` (`scripts/05`) does it for a *single* token — essential once the sink is
found to live in one fragment.

### 1.3 The sink-head set

Average the emoji lead's `[L, H]` grid over stimuli and keep the cells where it exceeds **3×**
the ordinary-word baseline → the "sink heads" (**89 of 384** on the clean lead).
`sink_head_mask` (`scripts/10`) builds it. Several legs reuse this exact set as a yardstick;
Legs 21/23/26 **re-derive** their own on a different model or token.

### 1.4 The two interventions (used from Leg 5 on)

- **Edge ablation** — block attention *to* a chosen key in chosen heads. Each GPT-NeoX
  attention module's `_attn` is rebound to a faithful copy that, just before the softmax,
  sets that key's score to −∞ for the flagged heads and renormalizes (`edge_masked_softmax`,
  driven by an `EdgeController`, installed by `install_edge_patch`). Switch it off → the
  result is bit-for-bit the original softmax.
- **Value mean-ablation** — leave attention alone but overwrite a token's **value** vector
  with an ordinary token's average value (`_neox_value_overwrite_hook` +
  `mean_value_over_positions`). The complement of edge ablation: same attention, neutered
  content.

### 1.5 The effective-output refinement (used from Leg 14 on)

A head can hold a large value yet contribute nothing, if its output projection `W_O` maps
that value near zero. So the quantity that actually reaches the residual stream is the
**effective output** `||W_O^h @ v||` (`scripts/14`), verified by reconstructing the model's
own dense attention output from the per-head slices. Legs 14–16 read this instead of, or
alongside, the raw value norm.

With these five pieces, every leg below is a short variation.

---

## 2. Foundations — is there a sink, and what is it keyed on?

### Leg 0 — Does the instrument work? *(`scripts/02_run_validation.py`)*
**Design.** Before trusting any number, assert invariants on the raw captures: attention
weights sum to 1, the causal mask holds (no token attends to the future), and captures are
deterministic across repeat runs. Pure checks on the capture tensors, both models.

### Leg 2 — Emoji vs. its spelled-out meaning *(`scripts/04`)*
**Question.** Does an emoji draw more attention than the *word* it stands for (🚀 vs
"rocket")?
**Design.** Put both in the same structured slot and score each with `span_mean_metric`:
received attention summed over the far block and over the span, then **divided by the span's
token count** (M / |S|). The division is what lets a multi-token emoji and a one-token word
be compared per token — and, as it turns out, what *hides* the sink by averaging the hot lead
fragment together with cold trailing ones.

### Leg 2b — Stop averaging; score each fragment *(`scripts/05`)*
**Design.** Re-reduce the *same captured passes* at the single-token level with
`fragment_received` — one `[L, H]` grid per span token (`per_fragment_vector`) — and surface
the hottest by `frag_max`. No new model run; the only change from Leg 2 is refusing to
average across fragments. This is what reveals the sink lives in the **first** fragment.

### Leg 3 — Which byte, exactly? *(`scripts/06`)*
**Design.** Decode each fragment back to its raw bytes (`token_bytes`, the inverse of the
byte-level BPE map) and **bin by the lead byte-token**, not by emoji identity. The question
becomes "which *byte* sinks," answerable across many different emoji at once — which
localizes the effect to `[F0 9F]`.

### Leg 3b — Narrow spike vs. broad hum *(`scripts/07`)*
**Design.** Score each condition on two independent axes against the ordinary-word baseline
(`condition_metrics`): **peak_ratio** (hottest-head attention ÷ baseline — how *tall* the
spike) and **broad_share** (fraction of the 384 heads above baseline — how *wide* it is).
`classify` then labels it BROAD, NARROW, or NON-sink. Two axes are the minimum needed to
separate the emoji's narrow spike from the classic first-token sink's broad hum.

### Leg 3c — Is it a dead parking spot? *(`scripts/08`)*
**Question.** The classic first-token sink carries a *shrunken* value (a no-op dump). Is the
emoji like that?
**Design.** Attention weights can't answer this — you need what the attending heads would
*read*. A forward hook captures the **value** third of each layer's fused query-key-value
projection at the `[F0 9F]` position (handling NeoX's fused QKV and Qwen's grouped-query
`v_proj`), and its norm is compared to an ordinary token's. Small norm → drain; normal norm →
real content.

### Leg 4 — Self-sink or thief? *(`scripts/09`)*
**Question.** Does the emoji *steal* attention from its neighbours, or just hoard it for
itself?
**Design.** Insert the emoji and measure a target neighbour's received attention — but
against a **token-count-matched** filler (same number of tokens). Any attention the neighbour
loses simply because the sequence got longer is netted out, so only an emoji-*specific* theft
survives.

---

## 3. The causal core — does the sink attention do any work?

### Leg 5 — Edge-ablate the sink *(`scripts/10`, Pythia only)*
**Question.** The emoji is attended to and carries a normal value — but is that heavy
attention actually *used* for prediction?
**Design.** Natural carrier sentences (`CARRIER_TEMPLATES`) keep the clean `[F0 9F]` lead.
**Edge-ablate** the `[F0 9F]` key in the 89 sink heads only (§1.4), then measure the change
in next-token cross-entropy, **split by what is being predicted** (`delta_loss_for_condition`,
`position_classes`): the emoji's own **continuation bytes** vs the **following words** —
because a local-assembly read and a forward "emoji-here" signal would land in different
columns.
**Controls (what each rules out):**
- **head-specific** (`random-head`): block the *same* key in a matched count of *random
  non-sink* heads (`random_nonsink_mask`, 5 draws) — the sink heads must beat this.
- **key-specific** (`ordinary-key`): block an *ordinary following-word* key in the *same*
  sink heads — if the effect is about `[F0 9F]`, this should do nothing.
- **value robustness** (`mean-ablation`): keep the attention, neuter the value (§1.4) — the
  mirror test.
Read on the **(mean, std) across stimuli**: a mean small next to a large spread is "idle"; a
mean several times its spread is a real effect.

### Leg 11 — Who attends, from where? *(`scripts/11`)*
**Design.** A clean re-analysis — *no* intervention — that confirms Leg 5 from the source
side. Reusing Leg 5's exact stimuli and sink-head set (`prepare_stimulus`, `sink_head_mask`),
record, for every query *after* the `[F0 9F]` key, each head's attention back to it, tagged
by **query distance** d = q − k and by **head group** (`collect_distance_values`). Average
into two curves (sink vs non-sink attention vs distance) plus a region table splitting queries
into continuation-byte vs following/distant (`collect_region_values`), lining up cell-for-cell
with Leg 5's loss split. A coefficient-of-variation check across the far bins asks whether the
sink's long-range attention is flat ("parking") or structured.

---

## 4. Is it the emoji, or the token?

### Leg 6 — Dissociate "emoji" from `[F0 9F]` *(`scripts/12`, pilot)*
**Design.** Up to here "emoji" and "`[F0 9F]` fragment" always travel together. Same probe,
same received-attention measurement — only the *filler* changes: non-emoji characters that
*also* start with `[F0 9F]` (domino tiles, alchemical symbols) vs. non-emoji 4-byte characters
with a *different* lead. Varying the lead byte-token while holding emoji-ness off cleanly
separates the token from the semantics.

---

## 5. Hardening Leg 5 — four reviewer objections, each a targeted variant

Each of these is a surgical variation on the Leg-5 rig, built to break the "idle sink"
conclusion if it is fragile.

### Leg 14 — "The heads inject nothing anyway." *(`scripts/14`)*
**Objection.** A head can hold a normal value yet contribute ~0 if `W_O` maps it near zero,
so the raw value norm (Leg 3c) is the wrong quantity.
**Design.** Measure the **effective output** `||W_O^h @ v||` at `[F0 9F]` per head (§1.5), the
raw attention to it, and their product — split sink vs ordinary heads, with BOS for
calibration. If the sink heads' effective output were ~0 while ordinary heads kept a large
one, the emoji would be a `W_O`-implemented drain after all; the printout answers that
directly.

### Leg 15 — "Sink heads and working heads are cleanly separate." *(`scripts/15`)*
**Design.** Partition the 384 heads on `[F0 9F]` by three per-head numbers: long-range
attention, local (near) attention, and effective output (Leg 14's method). Ask whether a
SINK population (high long-range, ~0 effective output) is *disjoint* from a FUNCTIONAL
population (local, high effective output), reporting counts and **overlap** — i.e. is the
Leg-5 split a clean partition or a tendency with dual-role heads in the middle?

### Leg 16 — "It's an illusion of the raw-attention metric." *(`scripts/16`)*
**Design.** Re-rank *every* token under two metrics: raw received attention, and the
**norm-based** attention of Kobayashi et al. (A × `||W_O^h @ v||`, the value actually routed
into the stream). If `[F0 9F]` stays near the top under the standard correction, the ranking
isn't a raw-attention artifact; if it drops, the "heatmaps lie" claim must be tempered. Stated
from where `[F0 9F]` lands under each.

### Leg 17 — "That +3.85 value number is inflated." *(`scripts/17`)*
**Design.** Re-report the Leg-5 ablation Δ-losses under **four normalizations** — whole
sequence, post-emoji window, continuation-bytes-only, following-words-only — plus the clean
per-class conditional **entropy**. The point is to expose the *denominator*: the big value
figure is concentrated on a few low-entropy continuation bytes (UTF-8 continuation bytes are
restricted to 0x80–0xBF), so no headline can quote it without saying which tokens it averages
over.

### Leg 18 — "It's a self-attention artifact / the model self-repairs." *(`scripts/18`)*
**Design.** Three controls, via a private patched `_attn` that extends Leg 5's (self-row
exemption + post-softmax mode), leaving `scripts/10` untouched:
- **(a) self-attention:** remove *all* reads of `[F0 9F]` vs *cross* reads only (keep its
  self row) — if cross-only ≪ all, the value number was inflated by destroying self-attention.
- **(b) masking:** the sink ablation done pre-softmax (−∞) vs post-softmax (zero + renormalize)
  — a gap would mean implementation dependence.
- **(c) compensation (Hydra):** after ablating the sink heads, do non-sink heads attend *more*
  to `[F0 9F]`? A rise would make the ~0 loss change redundancy, not idleness.

---

## 6. What gates it, and how far it generalizes

### Leg 19 — A class of exposed leads, or `F0 9F` only? *(`scripts/19`, pilot)*
**Design.** If merge-gating manufactures these sinks, *any* exposed multi-byte lead should
sink. Sweep other exposed leads (general-punctuation `E2 80`, CJK `E3 80`) and — critically —
a **bare, unmerged `F0` byte**, against negative controls (ordinary word, single ASCII char),
all at matched line-start slots.

### Leg 20 — Exposure, not merging *(`scripts/20`, pilot)*
**Design.** Resolve an apparent contradiction with an earlier "byte fragments don't sink"
note by auditing what that control actually was (the ASCII string `"e2b1c4f0"` — eight text
tokens, no raw bytes). A fresh **position-matched** re-test at one fixed slot pits an exposed
*raw* byte-token against *ASCII text*, isolating the real gate: exposure as a raw fragment,
not whether a token was technically "merged."

### Leg 21 — A different tokenizer family *(`scripts/21`, pilot)*
**Design.** Re-derive *everything* from scratch for **Qwen2.5-0.5B** — its own vocabulary,
its own sink-head set (121/336), grouped-query attention. A **power guard** gates the verdict:
if the known-good positive control doesn't clearly beat the baseline, report **underpowered**
rather than force a conclusion (Qwen's line-start slot is itself a generic position sink, so
it does).

### Leg 23 — A different architecture, same family *(`scripts/23`, pilot)*
**Design.** Hold the tokenizer family fixed (**GPT-2** is the same byte-level BPE lineage as
Pythia) and change the *architecture* — GPT-2's sequential block vs Pythia's parallel one.
Re-derive GPT-2's own sink-head set at matched scale (gpt2-medium, 355M). If the sink survives,
it isn't an artifact of Pythia's parallel block.

### Leg 24 — Is GPT-2's weak echo real, or just position? *(`scripts/24`, pilot)*
**Design.** Three diagnostics on the *same* GPT-2 basis, no new model:
- **per-head, not mean** (`per_head_sink_contrast`): compare the top-3 heads' byte-minus-word
  contrast to the full-set mean — a narrow+strong signal gets drowned by averaging over ~118
  heads.
- **position** (`POS_SWEEP_TEMPLATES`): report the *additive* excess (byte − word at the same
  slot, so the shared position baseline cancels) and sweep the injection progressively deeper,
  tracking the ratio to the position floor P.
- **frequency:** does an exposed lead seen *often* sink less than the rare emoji lead?
  (underpowered — <5 leads with carriers — so left open, motivating Leg 25).

### Leg 25 — Byte-structure or rarity? *(`scripts/25`, pilot)*
**Design.** Every byte-token is *both* a raw fragment and low-frequency. Introduce a third
filler that is low-frequency but *not* a fragment — a **rare complete word** — and place all
three at the same slot:

| filler | rare? | fragment? | role |
|--------|-------|-----------|------|
| byte-token (`F0 9F`) | yes | **yes** | the sink being explained |
| **rare complete word** | yes | no | the decisive cell |
| common complete word | no | no | baseline |

The frequency match uses a proxy intrinsic to the tokenizer: byte-level BPE assigns token ids
roughly in merge/frequency order, so a **low id ≈ frequent, high id ≈ rare**. So
`pick_common_word` takes the smallest-id whole word that lands as one token at the slot, and
`pick_rare_word` the whole word whose id is *closest to the byte-token's own id* — matched to
its rarity. If the rare complete word stays **flat** while the byte-token sinks →
byte-structure; if it **sinks too** → rarity (`classify_mechanism`: <33% / ≥66% of the byte
excess). Two guards: **independence** (two fully self-contained passes — Pythia powered/mean,
GPT-2 corroboration on peak heads — sharing no head, word or threshold) and **confound
removal** (`word_lands_as_single_token`: the rare word must be a lowercase, word-initial
*complete* word, no capitalization or subword-piece artifact).

---

## 7. Ecological validity — the token real text makes

### Leg 26 — Causal idleness on the space-merged lead *(`scripts/26`, Pythia only)*
**Question.** Every leg (Leg 5 included) used the newline-initial clean `[F0 9F]`. Real text
puts an emoji *after a space*, which byte-level BPE fuses into a *different* lead token —
`[␣F0 9F]` (id 22692) or `[␣F0 9F 98]` (id 49042). Does Leg 5's causal idleness survive there?
**Design.** Additive and **read-only**: import Leg 5 (`scripts/10`) and reuse its
`EdgeController`, patched `_attn`, value hook, loss split, controls, and validation *unchanged*.
The one new piece, `prepare_stimulus_space`, mirrors Leg 5's stimulus prep but places the
emoji mid-line after a space and swaps the `F0 9F`-only lead guard for a space-merged guard
(lead bytes `20 F0 9F…`); the record shape is identical, so every reused helper runs with
`f0_index` = the merged lead. Crucially the **sink-head set is re-derived on the merged lead**
(the clean lead's 89/384 was for a different token), stimuli are **grouped by their observed
lead id**, and the largest group is the primary pass. Same four conditions as Leg 5.
**Honesty guard.** The auto-read refuses a "hurts" verdict below 3 stimuli, or when the sink
mean is inside its own std, calling the group **inconclusive** rather than forcing it — which
is exactly what the small id-49042 group (n = 2) gets.

---

## 8. The representational mechanism behind the trigger

### Leg 27 — Is it the outlier-key-norm sink mechanism? *(`scripts/27`, Pythia only)*
**Question.** Legs 19–25 pin the *trigger* (an exposed raw byte-fragment); this leg asks the
*mechanism*. The textbook attention-sink is an **outlier key norm**: a key large enough that
its pre-softmax score is high for almost any query, independent of content.
**Design.** Additive and read-only: adapt Leg 5's fused-QKV hook to the **key third** [d:2d]
(`slice_qkv_thirds`, the pure, unit-tested slicer), reuse the 89/384 sink set, and measure the
sink-head key geometry at each token type (the `[F0 9F]` lead, its continuation, following
words, Leg 25's common/rare words, the exposed-lead family, and BOS as a positive control). A
private patched `_attn` supplies the optional causal step. Rotary note: key *norm* is
rotary-invariant (rotary is a rotation), so the pre-rotary hook key is valid for norms.
**Two design corrections that the data forced** (and which are the real lesson):
- **Raw key norm is the wrong quantity.** It is ~46 for *every* token type — a shared
  massive-activation component swamps it — and BOS isn't even elevated, so raw norm can't
  detect the *known* BOS sink. The discriminator is the **deviation** of a token's key from the
  ordinary-key centroid (`mean_sink_deviation_norm`), which isolates the token-specific
  geometry and *does* light up BOS (method validated).
- **Pre-softmax scores are unusable for context-independence** — they carry a ~−1500 shared
  offset, so their CoV is meaningless. Read context-independence off the post-softmax
  **weights** (`sink_weights_to_key_per_query`) instead.
**Read-outs:** (2) key deviation per token type; (3) mean + CoV of the sink-head *weight* to
`[F0 9F]` across queries vs an ordinary key; (4) Spearman of key deviation vs measured sink
strength across the exposed family; (5) causal — scale the `[F0 9F]` key norm down to the
ordinary norm and see whether the sink collapses. The auto-read demands a *dramatic* outlier
(not a rounding-level excess), a passing BOS method-check, and a family correlation ≥ 0.5
before it will credit the mechanism; otherwise it reports the honest negative, and it honours
an underpowered flag when the family (n = 4) is too small to correlate firmly.

### Leg 28 — Is it query-side directional matching? *(`scripts/28`, Pythia only)*
**Question.** Leg 27 ruled the key side out and pointed at the query side. Do the sink heads'
**queries** align with the byte-fragment's key *direction* (not magnitude), does that alignment
*explain the graded family* (the thing key-geometry failed), and is removing it causally enough
to kill the sink? BOS is the key-side contrast — if it too is query-driven, the emoji sink is
not a distinct mechanism from the classic one.
**Design.** Additive and read-only: reuse Leg 5's fused-QKV capture, now taking **both** the
query third `[0:d]` and the key third `[d:2d]`, plus the 89/384 sink set and Leg 25's matched
rare word. Define the byte-fragment's key **direction** as the unit vector of its *centered* key
(deviation from the ordinary-key centroid — Leg 27's lesson that the raw vectors share a massive
offset). Measure, per sink head, how far the far-block queries project onto that direction; the
causal step **projects the direction out** of the sink-head queries (`project_out`) and re-reads
the post-softmax weight to `[F0 9F]` vs an ordinary key for specificity.
**The metric bug this leg had to fix** (the real lesson, mirroring Leg 27's): the first pass
centered each query by the mean of the *same* far queries, which forces the mean projection to
**zero by construction** — producing ~0 descriptive alignment yet a real causal collapse. The
score advantage the model actually uses is `q_raw · (k_bf − centroid)`, so switch to the
**raw-query projection** (center only the key to define the direction); the descriptive numbers
then agree with the causal result. Alignment is read on **centered pre-rotary** vectors (rotary
touches only 16/64 dims, encoding position, not the content deviation); attention from
post-softmax **weights**.
**Read-outs:** (1–2) raw query projection onto the byte-fragment direction, sink vs non-sink,
with fraction of heads positive; (3) Spearman of query alignment vs measured sink strength over
the exposed family; (4) the **same projection for BOS** (the contrast — a harder BOS projection
means one shared mechanism, not two); (5) causal — project the direction out and confirm the
`[F0 9F]` weight collapses while an ordinary key is spared. The n = 4 family correlation is
flagged directional, not powered.

---

## 9. The recurring design principles

Read across the legs, the same few moves do most of the work:

- **Hold everything fixed but the one thing under test.** The structured probe exists so that
  swapping the filler changes *only* the filler; the far block exists so span length doesn't
  confound the score.
- **Match your control to the confound you fear.** Token-count-matched insertions (Leg 4),
  random-head and ordinary-key controls (Leg 5), a frequency-matched complete word (Leg 25),
  position sweeps and additive excess (Leg 24) each neutralize one specific alternative
  explanation.
- **Measure what reaches the computation, not just what's visible.** Received attention →
  value norm (Leg 3c) → effective output `W_O @ v` (Legs 14–16): each refinement moves closer
  to what the model actually uses.
- **Intervene two complementary ways.** Edge ablation (kill the attention, keep the value) and
  value mean-ablation (keep the attention, neuter the value) bracket the question from both
  sides (Leg 5).
- **State the denominator; report underpowered as underpowered.** Normalizations are made
  explicit (Leg 17), and power guards (Legs 21, 24, 26) refuse verdicts the numbers can't
  support rather than forcing them.
- **Re-derive, don't reuse, when the ground changes.** A new model or a new lead token gets its
  *own* sink-head set and its *own* baselines (Legs 21, 23, 26), so a result is never an
  artifact of a borrowed yardstick.
- **When a shared component swamps the raw quantity, measure the deviation; validate the probe
  on a known positive.** Raw key norm was ~uniform across tokens (Leg 27) until the shared
  massive-activation component was subtracted; the BOS positive control is what revealed the
  raw metric couldn't see *any* sink, forcing the switch to key *deviation* and post-softmax
  *weights*. A probe that can't detect the known sink can't be trusted on a new one.
- **Center to define a direction — but not against the sample you're scoring.** Leg 28 needs the
  byte-fragment's key *direction* (center the key against the ordinary centroid), yet centering
  the *queries* against their own mean forces the mean projection to zero by construction and
  fakes a null. The quantity the model acts on is `q_raw · (k − centroid)`: center the reference
  (the key direction), not the thing you're measuring. When a descriptive null sits next to a
  real causal effect, suspect a by-construction artifact in the descriptive metric.

*For the findings these designs produced, see `notes/STUDY_WALKTHROUGH.md`. For exact numbers,
see each leg's `outputs/` log and the docstring at the top of each `scripts/NN_*.py`.*
