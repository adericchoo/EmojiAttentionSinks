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
**Question.** The emoji is attended to (Legs 2b–3) and carries a *normal* value (Leg 3c), so
the sink heads appear to *read* from it — but is that heavy attention actually *used* for
prediction, or is it a parking spot? This is the first causal leg, so the construction is worth
following in full. Five steps.

**Step 1 — Build the stimuli (the exact format).** Ten natural sentences
(`CARRIER_TEMPLATES`), each shaped identically: a lead-in clause, a **line break**, then
**emoji + space + real words** — e.g. `"The crew finished packing the gear.⏎{emoji} was loaded
and we left at dawn…"`. `build_sentence` fills the single `{emoji}` slot and returns the
emoji's character offsets. The line break is load-bearing: a byte-level BPE tokenizer **glues a
preceding space into the emoji's first token** (producing a `[␣F0 9F]` / "20 F0 9F" token, the
subject of Leg 26), which would dirty the clean lead; starting the emoji on a new line keeps the
fragment the bare `[F0 9F]` *while still leaving genuine following-word targets to predict*. The
emoji set is group `A_smp_pictographs` from `bs06.load_stimuli()`.

**Step 2 — Clean pass, labelling, and the sink-head set** (`prepare_stimulus`). Run each
sentence once with no intervention (`capture_attention` + `forward_logits_and_attention`),
saving attention weights and the clean per-token loss (`per_token_loss`: next-token CE at every
position, position 0 = NaN). Locate the emoji span by offset overlap (`locate_emoji_span` →
`locate_span_by_offsets` + `validate_span`). **Two guards keep the set clean**: the located lead
must actually tag as `F0 9F` (`bs06.lead_byte_tag(token_bytes(...))`, else skip), and the span
must have real tokens after it (`span.end < n`, else skip — no following target). Then:
- **Label every position** (`position_classes`) into the two classes that are the heart of the
  experiment, plus a residual: **continuation** = the emoji's own trailing byte-tokens *after*
  `[F0 9F]` (a short-range, local target — "finish assembling this emoji"); **following** = any
  token strictly after the emoji span ends (the real words — a longer-range target); **other** =
  the prefix *and the `[F0 9F]` lead token itself* (so the lead is never scored as a target).
- **Define the sink heads** (`sink_head_mask`, ratio `SINK_HEAD_RATIO = 3.0`). For each head,
  measure the attention the *following-word queries* send back to the `[F0 9F]` key
  (`received_to_key`), versus an **ordinary-token baseline** built *in the same sentence* from
  the following-word key positions, each scored leave-one-out by the other following queries
  (`_without`). A head is a sink head if its `[F0 9F]` received beats `3×` that baseline — with a
  **near-zero-baseline guard**: a head whose baseline is ~0 counts only if the `[F0 9F]` key
  *actually received* something, which avoids the divide-by-tiny artifact. Averaged over all
  stimuli (`_mean_arrays`) this is a fixed **89 of 384** cells (`count_true`) — the long-range
  starers.

**Step 3 — The interventions** (each run via `delta_loss_for_condition`, which ablates, re-runs,
and reports ΔL = loss_ablated − loss_clean in nats, **split by class** via `split_loss_by_class`;
positive = worse). Splitting *which kind* of prediction broke — local vs long-range — is the
whole point.
- **Main test — silence the sink heads' attention to `[F0 9F]`.** Block the `[F0 9F]` key in the
  89 sink heads (§1.4: `EdgeController.set_mask` → `edge_masked_softmax` inside the patched
  `_patched_neox_attn`, installed by `install_edge_patch`; `-inf` pre-softmax so the weight is
  exactly 0 and each row renormalises). → ΔL ≈ 0 on **both** continuation and following: the
  heavy long-range pull is **idle**.
- **Value ablation — a second, independent mechanism** (`mean_ablation_delta`). Instead of
  touching attention, overwrite `[F0 9F]`'s stored **value** with the ordinary-token mean
  (`capture_values_neox` → `mean_value_over_positions` over the following-word positions →
  `_neox_value_overwrite_hook`, which replaces only the value third `[2·hd:3·hd]` of the fused
  QKV, leaving query/key untouched). → ΔL ≈ **+3.85 on continuation**: the token genuinely *is*
  read, and the read is used for **local assembly** (its own next bytes). This is why Step-3's
  null isn't "nothing to read" — there is plenty; the sink heads just aren't the readers.
- **Head-specificity control — same key, different heads** (`random-head`). Block the `[F0 9F]`
  key in a matched *count* of random **non-sink** heads (`random_nonsink_mask`), averaged over
  `RANDOM_DRAWS = 5` seeded draws (`_mean_random_delta`) so one unlucky set can't dominate. → it
  *hurts* (+1.03): reading `[F0 9F]` isn't useless everywhere — it's specifically the long-range
  sink heads that are idle.
- **Key-specificity control — same heads, different key** (`ordinary-key`). Block an ordinary
  following-word key (`record["following_key"]`) in the *same* sink heads — checks the Step-3
  null is specific to the `[F0 9F]` key, not those heads being immune to ablation.

**Step 4 — Verify the intervention did what we think** (`validate_intervention`). Confirm the
sink-head weight to `[F0 9F]` actually dropped to ~0 (`sink_clean → sink_ablated`); that non-sink
heads in layers *before* the earliest ablated layer (`earliest_sink_layer`) are **bit-for-bit
unchanged** (`upstream_max_abs_change` ~0 — their input never changed, a sanity check); and that
non-sink heads *at or after* that layer shift a little (`downstream_max_abs_change`) — an
**expected** residual-stream ripple reported separately, not a bug. This upstream/downstream split
matters: because ablating an early layer legitimately changes later layers' inputs, you cannot
demand *all* non-sink heads be unchanged.

**Step 5 — Read the pattern** (`print_read`, over the **(mean, std) across stimuli** from
`summarise_condition`; `NEGLIGIBLE_DELTA = 0.02`). Putting the four together: the value is read,
and read to do *local* work (+3.85 continuation); the long-range sink heads are **not** where
that reading happens (≈0 when silenced); other (non-sink) heads' reading of `[F0 9F]` *does*
matter (control 3) — and those are the heads that attend from *nearby* (Leg 11). A mean small
next to a large spread is "idle"; a mean several times its spread is a real effect.

*Replication note.* The edge patch is GPT-NeoX-specific (`install_edge_patch` raises otherwise),
so a non-NeoX model (Qwen) is reported **unsupported** rather than run wrong.

### Leg 11 — Who attends, from where? *(`scripts/11`)*
**Question.** Leg 5 found the split by *intervening* (silence the sink heads → nothing breaks;
neuter the value → continuation breaks). Leg 11 confirms the *same* split by **looking**, with no
intervention — a descriptive figure of where the attention to `[F0 9F]` comes from, so a reader
who distrusts ablation can see it directly.

**Step 1 — Rebuild Leg 5's exact basis, clean.** Import `scripts/10` and re-run its
`prepare_stimulus` over the same `CARRIER_TEMPLATES` / group-`A_smp_pictographs` emoji, then
re-derive the **same 89/384 sink set** from the clean passes (`sink_head_mask`,
`SINK_HEAD_RATIO`, `_mean_arrays` over stimuli). Nothing is ablated — the script only reads the
clean attention tensors `prepare_stimulus` already captured, so every number lines up
cell-for-cell with Leg 5.

**Step 2 — The distance profile** (`collect_distance_values` → `add_to_profile`). For every query
position `q ≥ f0_index` and every (layer, head), record the attention weight `A[l,h,q,f0]` tagged
by two things: the **query distance** `d = q − f0` and **whether that head is a sink head**. `d=0`
is `[F0 9F]` attending to itself, `d=1,2` are normally the continuation bytes, larger `d` is
"far." Values are bucketed into `DISTANCE_BINS` and averaged into two curves — sink vs non-sink
attention as a function of distance — and, if matplotlib is present, saved as a figure
(`try_save_figure`).

**Step 3 — The region table** (`collect_region_values`), which ties straight to Leg 5's loss
split. Split the *same* attention into **continuation-byte queries** vs **following/distant
queries**, each × {sink, non-sink}, giving a 2×2 of mean attention to `[F0 9F]`. This is the
source-side mirror of Leg 5's continuation-vs-following loss columns.

**Step 4 — Name the readers, and test the sink's shape.** Two extra reads the walkthrough skips:
- `collect_head_near_attention` + `print_top_readers` names the **top non-sink "assembly reader"
  heads** — the individual (layer, head) cells with the highest near / continuation-byte attention
  to `[F0 9F]` — so the "ordinary local heads do the reading" claim points at concrete heads.
- A **coefficient-of-variation** check across the far bins (`far_sink_means` →
  `coefficient_of_variation`, bar `UNIFORM_COV_BAR = 0.25`) asks whether the sink's long-range
  attention is *flat* (CoV ≤ 0.25 → default "parking") or *structured*.

**Step 5 — Read** (`print_read`). Expected if the decoupling holds: **non-sink** heads peaked near
(continuation-byte attention ≫ far — the functional assembly read), **sink** heads broad/sustained
at range (roughly uniform far — the idle pull). The auto-read is honest both ways: it prints
`CONFIRMS the decoupling` only when non-sink is near-peaked *and* sink is far-sustained, and
otherwise flags that the source-side picture *complicates* or does not cleanly mirror the ablation
— it does not assume the Leg-5 result.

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
**Question.** Every byte-token tested so far is *both* a raw fragment **and** low-frequency, so
two proximate mechanisms are tangled: (A) **byte-structure** — the sink attaches because the key
is a raw multi-byte fragment; (B) **rarity** — because the key is a low-frequency outlier. These
have never been pulled apart. Leg 24's frequency check even *hinted* rarity matters, so this is
the decisive leg.

**The decisive cell.** Introduce a third filler that is low-frequency but *not* a fragment — a
**rare complete word** — frequency-matched to the byte-token, placed at the same slot:

| filler | rare? | fragment? | role |
|--------|-------|-----------|------|
| byte-token (`F0 9F`) | yes | **yes** | the sink being explained |
| **rare complete word** | yes | no | the decisive cell |
| common complete word | no | no | baseline |

If the rare complete word stays **flat** while the byte-token sinks → byte-structure; if it
**sinks too** → rarity.

**Step 1 — The frequency proxy and the matched words.** The match uses a proxy intrinsic to the
tokenizer: byte-level BPE assigns ids roughly in merge/frequency order, so **low id ≈ frequent,
high id ≈ rare** (`merge_rank` = id − `BASE_BYTE_OFFSET`). `enumerate_complete_words` lists every
vocabulary token that decodes to a leading space + letters only, **lowercase**, ≥ `MIN_WORD_LEN`
(4) — the leading space marks a word-initial whole word (not a mid-word piece), and the
**lowercase requirement removes the capitalization / proper-noun confound** (capitalised and
content words attract attention for reasons unrelated to frequency or byte-structure). From that
list, `pick_common_word` takes the smallest-id whole word that lands as one token at the slot, and
`pick_rare_word` the one whose id is *closest to the byte-token's own id* — matched to its
rarity. `word_lands_as_single_token` enforces that each lands as exactly **one** whole-character
token (span length 1, not a fragment). An explicit **NOTE** records that `F0 9F` is only
*mid-frequency* (it is the lead shared by every emoji), so the test is "does a frequency-matched
complete token sink," not "does an ultra-rare token sink."

**Step 2 — Two measures of received excess** (`measure_condition`). Each filler's received
attention (`received_mean_over_carriers`) is scored two ways against the **common word**, which is
measured first so it reads ~0: the **mean-over-sink** excess (`scalar_over_sink`) and the
**top-3 peak-head** excess (`per_head_sink_contrast` → `mean_top_k_diff(3)`). The two exist
because the metric differs by model (next step).

**Step 3 — Two fully independent passes** (`run_pass`), because the verdict must not be an artifact
of a shared choice. **Pythia is the primary, powered pass read on the mean metric**; **GPT-2 is a
corroboration pass read on peak heads** (Leg 24 showed GPT-2's mean is position-diluted). Each
pass derives its **own** sink set (`s21.derive_sink_set`), its **own** exposed byte-token
(`survey_candidate_exposure` → `choose_exposed_byte_token`), its **own** complete-word frequency
table, its **own** matched rare/common words, and its **own** slot — nothing is shared, so no
verdict can ride on a shared head set, word, or threshold. `classify_mechanism` reads it: the
byte-token must first clear `CLEAR_EXCESS` (else **inconclusive**), then rare÷byte excess < `0.33`
→ **byte-structure**, ≥ `0.66` → **rarity**, between → **partial**.

**Step 4 — Read.** On **Pythia** the matched rare word is essentially flat (rare÷byte ≈ 0.03) →
**BYTE-STRUCTURE** — and since that word is *itself a lowercase content word yet flat*, a generic
content-word / capitalisation attraction is ruled out too, isolating byte-structure. **GPT-2**
shows a *partial* contribution (≈ 0.57) but on the position-diluted peak metric against a
function-word baseline, so it is flagged suggestive-and-confounded. The closing `side_by_side` is
purely observational (sets no shared threshold); its combined read credits byte-structure as the
primary driver from the clean powered pass, leaving a possible secondary frequency/key-norm
contribution in the sequential model un-isolated.

---

## 7. Ecological validity — the token real text makes

### Leg 26 — Causal idleness on the space-merged lead *(`scripts/26`, Pythia only)*
**Question.** Every leg — Leg 5 included — measured the newline-initial clean `[F0 9F]`. That is a
controlled-probe choice, not how emoji sit in prose: real text puts an emoji *after a space*,
mid-line, and byte-level BPE **fuses the space into the lead**, making a *different* token —
`[␣F0 9F]` (id 22692, the lead for most group-A emoji) or `[␣F0 9F 98]` (id 49042, the 😀/😤
family). The clean `[F0 9F]` token the whole study is about **never appears** that way. Does Leg
5's causal idleness survive on the ecologically-dominant token?

**Step 1 — Realistic carriers** (`CARRIER_TEMPLATES_SPACE`). Ten sentences that place the emoji
mid-line after a space with real following words — e.g. `"…packing the gear and {emoji} was loaded
onto the truck by dawn."` — so BPE produces the space-merged lead. No leading newline.

**Step 2 — Reuse Leg 5 whole, swap only the lead guard.** The leg is additive and **read-only** on
`scripts/10`: it reuses `EdgeController`, the patched `_attn`, the value-overwrite hook
(`mean_ablation_delta`), the loss split, `sink_head_mask`, the random/ordinary-key controls, and
`validate_intervention` **unchanged**. The one new piece, `prepare_stimulus_space`, mirrors
`prepare_stimulus` but replaces the `F0 9F`-only guard with a **space-merged guard** (lead bytes
must be `20 F0 9F…`). The record it returns has the *identical shape* Leg 5's helpers expect, with
`f0_index` = the merged lead, so every reused helper runs without modification.

**Step 3 — Group by observed lead id; re-derive the sink set per group.** Stimuli are **grouped by
the lead id the tokenizer actually produced** (read live from each capture), and the **sink-head
set is re-derived on that merged lead** (`run_group` → `sink_head_mask`) — the clean lead's 89/384
set was for a *different* token, so reusing it would be wrong. The largest group is the **primary
pass** (id 22692, 8 emoji → a *larger* 111/384 sink set); any other lead id (id 49042) is a
**secondary, separately-reported pass** — the two are never mixed. Same four conditions as Leg 5,
same continuation-vs-following split, with the clean-lead Leg-5 numbers (`LEG5_CLEAN_REFERENCE`)
printed in a column beside the realistic ones.

**Step 4 — Honesty guard on the read** (`auto_read`, `MIN_STIMULI_FOR_VERDICT = 3`). A `REPLICATES`
verdict needs all three Leg-5 signatures (sink near-idle, value hurts, random hurts more). A
"hurts" / `CONSTRUCTION-SENSITIVE` verdict is only read when the group has ≥ 3 stimuli **and** the
sink mean exceeds its own std (`reliable`); otherwise the group is called **INCONCLUSIVE** rather
than forced — which is exactly what the n = 2 id-49042 group gets (sink +0.27 but std 1.17, inside
one std of zero), matching the power guards in Legs 21/24. The primary pass **REPLICATES** (sink
−0.11 idle, value +4.24, random +1.22).

---

## 8. The representational mechanism behind the trigger

### Leg 27 — Is it the outlier-key-norm sink mechanism? *(`scripts/27`, Pythia only)*
**Question.** Legs 19–25 pin the *trigger* (an exposed raw byte-fragment); this leg asks the
*mechanism*. The textbook attention-sink is an **outlier key norm**: a key large enough that its
pre-softmax score `q·k` is high for almost any query, independent of content. Does the
byte-fragment use that known mechanism?

**Capture mechanics** (additive, read-only on `scripts/10`). Adapt Leg 5's fused-QKV hook to grab
the **key third** `[d:2d]` and **query third** `[0:d]` (`slice_qkv_thirds`, the pure unit-tested
slicer; `capture_qkv_neox`). Two subtleties decide what is valid to read from where: key *norm* is
**rotary-invariant** (rotary is a rotation), so the **pre-rotary** hook key is correct for norms;
but the pre-softmax *score* only exists **post-rotary**, so a private patched `_attn`
(`KeyController` / `install_key_patch`, local to this file) captures the post-rotary q/k and
supplies the causal key-scaling step — `scripts/10` is never touched.

**Token types injected into the same newline slot** (`prepare_keyed`): the `[F0 9F]` lead, its
continuation bytes, the following words; Leg 25's frequency-matched pair `COMMON_WORD = " that"` /
`RARE_WORD = " reset"`; the exposed-lead family `EXPOSED_LEADS` (emoji `F0 9F`, per-mille `E2 80`,
CJK `E3 80`, and a **bare unmerged `F0`** via Linear B U+10000); and **BOS** as a positive control
(a *known* sink the probe must be able to detect).

**Two design corrections the data forced** (the real lesson):
- **Raw key norm is the wrong quantity.** It is ~46 for *every* token type — a shared
  massive-activation component swamps it — and BOS isn't even elevated, so raw norm can't detect
  the *known* BOS sink. The discriminator is the **deviation** of a token's key from the
  ordinary-key centroid, per sentence (`mean_sink_deviation_norm`, reference = that sentence's
  following-word keys), which isolates the token-specific geometry and *does* light up BOS.
- **Pre-softmax scores are unusable for context-independence** — they carry a ~−1500 shared
  offset, so their CoV is meaningless. Read context-independence off the post-softmax **weights**
  (`sink_weights_to_key_per_query`), a well-defined 0–1 quantity.

**The five steps and what each found.** (2) key deviation per token type — BOS highest at **10.8**
(probe validated ✓), byte-fragments **8.4–8.8**, vs ordinary words **5.5** and the rare word
**6.5**: *modestly* elevated, not a dramatic outlier. (3) sink-head weight to `[F0 9F]` vs an
ordinary key — higher (**0.084 vs 0.018**) but **more** query-dependent (CoV **0.54 vs 0.24**), so
not a flat context-independent anchor. (4) Spearman of key deviation vs measured sink strength
across the family — **−0.80**: it *anti*-correlates (the bare `F0` deviates most yet sinks least).
(5) causal — scale the `[F0 9F]` key norm in the sink heads down to the ordinary norm (direction
kept) and re-read the weight: **no collapse** (1.33× of clean). The auto-read gates a positive
verdict behind a *dramatic* outlier (`OUTLIER_MARGIN = 1.5`), a passing BOS method-check
(`bos_validates`), context-independence (`LOW_COV_BAR = 0.25`), a family ρ ≥ 0.5, and collapse
(`COLLAPSE_FRACTION = 0.5`); with those unmet it reports the **honest negative** — a real but
modest token-specific key signal that is *not* the outlier-key mechanism, pointing at a query-side
effect — and honours an underpowered flag when the family (n = 4 < `MIN_FAMILY_FOR_CORRELATION`)
is too small to correlate firmly.

### Leg 28 — Is it query-side directional matching? *(`scripts/28`, Pythia only)*
**Question.** Leg 27 ruled the key side out and pointed at the query side. Do the sink heads'
**queries** align with the byte-fragment's key *direction* (not magnitude), does that alignment
*explain the graded family* (the thing key-geometry failed), and is removing it causally enough
to kill the sink? BOS is the key-side contrast — if it too is query-driven, the emoji sink is
not a distinct mechanism from the classic one.
**Construction** (additive, read-only on `scripts/10` and `scripts/27`). Reuse Leg 27's
fused-QKV capture — now both the query third `[0:d]` and the key third `[d:2d]` — the sink-set
rule, the `F0 9F` carriers, and Leg 25's matched rare word. Define the byte-fragment's key
**direction** as the unit vector of its *centered* key: `per_head_centroid` builds each head's
ordinary-key centroid over the following words, and `centered_direction_lh` →
`unit_or_none` turns `k_bf − centroid` into a per-head unit vector (Leg 27's lesson — the raw
vectors share a massive offset). Contrasts: the rare-word direction, a seeded **random** direction
(`random_directions_lh`, the null), and BOS.

**The metric bug this leg had to fix** (the real lesson, mirroring Leg 27's). The first pass
centered each query by the mean of the *same* far queries — which forces the mean projection to
**zero by construction**, producing ~0 descriptive alignment next to a real causal collapse. The
score advantage the model actually uses is `q_raw · (k_bf − centroid)`, so the fix is the
**raw-query projection** (`sink_alignment_stats`: center only the *key* to define the direction,
project the raw query onto it). The descriptive numbers then snap into agreement with the causal
result. Alignment is read on **centered pre-rotary** vectors (rotary touches only 16/64 head dims,
which encode position, not the content deviation); attention from post-softmax **weights**.

**The five steps and what each found.** (1–2) raw sink-head query projection onto the
byte-fragment direction — **+2.09, positive in 89% of sink heads**, vs rare **+1.29**, random
**−0.21**, and **non-sink −0.72** (27% of heads): the sink heads actively seek it and it is
head-specific. (3) Spearman of query alignment vs measured sink strength across the family —
**+0.60**, i.e. alignment *orders* the family, **reversing** Leg 27's −0.80. (4) the **same
projection for BOS** — the predicted key-side contrast — comes out **+4.10 (98% of heads)**,
*harder* than the byte-fragment, so the prediction is **overturned**: BOS is *also*
query-direction-driven, making this the **same** mechanism as the classic sink, not a distinct
one (reported that way, not forced into the predicted split). (5) causal — an `install_query_projection`
forward hook removes the direction from the query third at the far positions in the sink heads;
the `[F0 9F]` weight **collapses to 0.19 of clean** (`COLLAPSE_FRACTION = 0.5`) while an **ordinary
key is spared (1.24×)**, so the query's component along that one direction causally drives the
sink, specifically. The causal collapse is the clincher; the descriptive projection and the n = 4
family ρ are supporting signals, flagged directional-not-powered because they average a per-head
direction over heterogeneous heads.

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
