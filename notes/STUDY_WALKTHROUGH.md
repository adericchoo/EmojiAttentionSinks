# Emoji Attention Sinks — Full Study Walkthrough

_A single, self-contained account of what this project asked, how it tested it, and
what it found. Written so a reader with no prior context can follow it. For the exact
numbers behind every claim, see the per-leg logs under `outputs/` and the shorter
summaries this document stitches together: `notes/RESULTS_SUMMARY.md` (legs 0–11),
`RESULTS_SUMMARY.md` (the 14–18 hardening pilots), and the `summary.txt` in each
`outputs/19\__`…`outputs/28\__` folder (the cross-model and mechanism legs)._

Last updated: 2026-12-02. Covers legs 0–28, and how each experiment is designed.

---

## 1. The question, in one paragraph

Large language models (LLMs) spread their "attention" across the words they read.
It's well known that they also develop **attention sinks**: a few special positions —
classically the very first token in the text — that soak up a huge, disproportionate
share of that attention without obviously earning it. They act like a parking spot the
model dumps spare attention onto. This study asks a narrower, concrete question:

> **Do emoji behave like attention sinks? And if they do, what _kind_ of sink is it —
> and _why_?**

The short answer: **yes, but only in a specific and somewhat surprising way.** In the
model we studied most closely, an emoji creates a strong, narrow attention magnet — but
it turns out the magnet is not really about "emoji-ness" at all. It rides on a quirk of
how the text is chopped into tokens, and the heavy attention it pulls does **almost no
useful work** for predicting the next word.

Everything below builds up to that answer and then stress-tests it.

---

## 2. What you need to know to read the results

Five background facts. If you understand these, every leg below will make sense.

**(a) Tokens and byte-level BPE.** An LLM doesn't read characters; it reads **tokens**
(chunks of text from a fixed vocabulary). The models here use _byte-level_ tokenizers:
first the text is turned into raw bytes (UTF-8), then common byte-sequences are merged
into tokens. Ordinary English words are usually one token. But an emoji like 🚀 is
**four bytes** (`F0 9F 9A 80`), and whether those bytes get merged into one token or
left split apart depends entirely on how often the tokenizer saw them during training.

**(b) The `F0 9F` lead.** Every emoji in the big `U+1F000`–`U+1FFFF` range starts with
the same two bytes: `F0 9F`. In the main model studied here (**Pythia-410M**), emoji are
_not_ fully merged — each one shatters into 3–6 tokens, and the **first** token is very
often the bare two-byte fragment `[F0 9F]`, which on its own is not a complete character
(it decodes to the "unknown character" symbol �). This shared, broken-off lead fragment
turns out to be the whole story. By contrast, the replication model (**Qwen2.5-0.5B**)
has a much larger vocabulary and keeps _most_ emoji as a single whole token, so the
`[F0 9F]` fragment rarely appears on its own.

**(c) The two models.**

| role            | model                                                      | what it does to emoji                            |
| --------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| **primary**     | `EleutherAI/pythia-410m` (GPT-NeoX family, byte-level BPE) | **shatters** each emoji into 3–6 raw byte-tokens |
| **replication** | `Qwen/Qwen2.5-0.5B` (Qwen2 family)                         | keeps **most** emoji as ~1 whole token           |

Both are pinned to exact versions and run in full precision so every number is exactly
reproducible.

**(d) The core measurement: "received attention."** The study's main tool is simple:
put a target token (an emoji fragment, a word, whatever) in a sentence, then measure
**how much attention later tokens send back to it**, separately for every attention
"head" (an LLM has many parallel attention heads per layer; Pythia-410M has 24 layers ×
16 heads = 384 of them). A "sink" shows up as a position that receives far more
attention than an ordinary word would, concentrated in particular heads.

**(e) The "sink-head set."** Across emoji stimuli, the study identifies the specific
heads that attend to the emoji fragment far more than they attend to ordinary words
(more than 3× the ordinary-word baseline). On Pythia-410M that's a fixed set of **89 of
the 384 heads**. Many later legs re-use this exact set as the yardstick.

With those five facts, here is the whole investigation.

---

## 3. The investigation, leg by leg

Each "leg" is one script. They're additive and read-only — no model is ever fine-tuned
or changed; every leg just measures. Legs are numbered by the script that runs them.

### How every leg is built (read this once)

Almost every leg shares one apparatus; only the twist changes. Understand it once and
each leg becomes a one-line variation.

**The structured probe.** A _filler_ (emoji fragment, word, hex string, punctuation) is
dropped into a fixed slot inside a long neutral passage:

```
PREFIX  +  header + "\n"  +  [FILLER]  +  tail + " "  +  CONTINUATION
         |— identical tokens before —|              |— fixed 64-token "far block" Q after —|
```

Two deliberate choices make different fillers comparable:

- **The slot starts a new line** (a `"\n"` right before it). A byte-level tokenizer glues
  a leading _space_ onto the first filler token, which would shift the slot's start index
  from one filler to the next; a newline is always its own token, so the tokens _before_
  the slot stay byte-identical whatever the filler is — and the emoji's lead stays the
  clean `[F0 9F]` token the whole study is about. (This is a controlled-probe choice. It
  is not how emoji usually sit in prose — after a space — but the slot's lead can be made
  to sink in that form too; that is a separate question, not the measurement here.)
- **A fixed 64-token "far block" Q** sits a set distance (a 16-token buffer) after the
  slot. Every condition is scored by the _same_ number of "voter" queries, so a one-token
  word and a three-token emoji are judged on equal footing regardless of span length.

Built by `build_contexts` / `make_probe` (`src/c2/probes.py`); one probe is tokenized,
captured, and the filler span located and validated by `capture_and_locate` (`scripts/04`).

**The core number — "received attention."** For a target token, sum the attention the
far-block queries send _back_ to it, separately per layer and head → an `[L, H]` grid
(24×16 = **384** cells on Pythia). `received_attention` (`src/eas/metric_reference.py`)
does this for a whole span; `fragment_received` (`scripts/05`) does it for a _single_
token — which becomes essential the moment Leg 2b shows the sink lives in one fragment.

**The sink-head set.** Average the emoji-lead's `[L, H]` grid over stimuli and keep the
cells where it exceeds **3×** the ordinary-word baseline → the **89-of-384** "sink heads."
`sink_head_mask` (`scripts/10`) builds it; Legs 5 and 11 reuse this exact set as their
yardstick.

### Leg 0 — Does the measurement even work? _(`scripts/02_run_validation.py`)_

A sanity suite before trusting any number: do the attention weights sum to 1, does the
causal mask hold (no token attends to the future), are captures deterministic?
**Both models pass every check.** The instrument is trustworthy.

### Leg 2 — Emoji vs. its spelled-out meaning _(`scripts/04`)_

First real test. Put an emoji and the _word_ it stands for (🚀 vs "rocket") in the same
slot, and compare the attention each receives, **averaged over the emoji's tokens**.
**Design.** The metric is `span_mean_metric` (`scripts/04`): received attention summed
over the far block and over the span, then divided by the span's token count (M / |S|),
so a multi-token emoji and a one-token word compare per token. That final division is
exactly what _hides_ the sink — see the next leg.

- **Qwen (whole-token emoji):** emoji gets _more_ attention than the word on all 7 pairs
  → a mild sink.
- **Pythia (shattered emoji):** essentially **no difference** (emoji −0.01 vs the word).

A puzzle: on the model that shatters emoji, the sink seems to vanish. The next leg
explains why.

### Leg 2b — Stop averaging; look fragment by fragment _(`scripts/05`)_

**Design.** Re-score the _same captured passes_ at the single-token level with
`fragment_received`, one `[L, H]` grid per span token (`per_fragment_vector`), and surface
the hottest one by `frag_max`. No new model run — just a finer reduction of Leg 2's data.

The leg-2 average was **hiding** the effect. When you score each emoji fragment
_separately_ instead of averaging across all of them, Pythia's result **flips**:

- The **first** fragment — position 0, the `[F0 9F]` lead — is a hot sink, roughly
  **2.25× hotter** than the emoji's own average, and it out-attracts even the hottest
  token of the spelled-out word.

**Lesson: the sink is concentrated on the first byte-fragment. Averaging over the whole
emoji washes it out.** This reframes everything that follows around `[F0 9F]`.

### Leg 3 — Which byte, exactly? _(`scripts/06`)_

**Design.** Decode each fragment back to its raw bytes (`token_bytes`, the inverse of the
byte-level BPE map) and **bin by the lead byte-token**, not by emoji identity — so the
question becomes "which _byte_ sinks," answerable across many different emoji.

Bin each fragment by its actual raw lead byte-token. Result: the peak attention
**cleanly localises to `[F0 9F]`**. On Pythia the `[F0 9F]` fragment peaks ~4× an
ordinary word; other byte leads (`E2…`, etc.) are far weaker.

But an honest caveat the study insisted on: the sink is a **concentrated spike in a few
heads**, _not_ a broad elevation across most heads (it fails a "broad sink" bar). So the
correct description is **narrow and peaked, not broad** — a distinction the next leg
makes precise.

### Leg 3b — Narrow spike vs. broad hum _(`scripts/07`)_

**Design.** `condition_metrics` scores each condition on two independent axes against the
ordinary-word baseline: **peak_ratio** (hottest-head attention ÷ baseline — how _tall_ the
spike) and **broad_share** (fraction of the 384 heads above baseline — how _wide_ it is).
`classify` then labels it BROAD (wide), NARROW (tall but not wide), or NON-sink. The two
axes are what separate the emoji sink from the classic first-token sink.

Classifies each condition as BROAD, NARROW, or NON-sink on two axes (how high the peak,
how many heads).

| condition                            | Pythia                            | Qwen                   |
| ------------------------------------ | --------------------------------- | ---------------------- |
| first token / BOS (the classic sink) | **BROAD**                         | **BROAD**              |
| emoji `[F0 9F]` lead                 | **NARROW** (high peak, few heads) | NON-sink (whole token) |
| punctuation                          | broad-but-weak                    | NON-sink               |
| ordinary word / hex string           | NON-sink                          | NON-sink               |

**Key contrast:** the classic beginning-of-text sink is _broad_ (most heads do it); the
emoji sink is _narrow_ (a high spike in a handful of heads). They are different animals.
And on whole-token Qwen the emoji sink basically isn't there — only the beginning-of-text
sink is. So the emoji sink is a **byte-fragmentation phenomenon**.

### Leg 3c — Is the emoji a "dead" parking spot? _(`scripts/08`)_

The classic beginning-of-text sink is known to carry a **shrunken value vector** — the
model attends to it but there's nothing useful stored there; it's a no-op dump. Is the
emoji like that?

**Design.** Attention weights alone can't answer this — you need what the attending heads
would _read_. A forward hook captures the **value** third of each layer's fused
query-key-value projection at the `[F0 9F]` position (handling NeoX's fused QKV and Qwen's
grouped-query `v_proj`), and its norm is compared to an ordinary token's. A small norm =
drain; a normal norm = real content.

|                                | beginning-of-text sink | emoji `[F0 9F]`   |
| ------------------------------ | ---------------------- | ----------------- |
| value size vs an ordinary word | **~0.3** (shrunken ✓)  | **~1.0** (normal) |

**No.** The emoji sink carries a **normal-sized value**, on both models. So unlike the
classic sink, something _is_ stored at the emoji fragment. (Whether the model actually
_uses_ it is Leg 5.)

### Leg 4 — Does the emoji _steal_ attention from its neighbours? _(`scripts/09`)_

A sink could work by robbing nearby tokens. Test: insert an emoji and see if a
neighbouring word loses attention, beyond what inserting _any_ same-length junk would do.
**Design.** The control is **token-count-matched**: the emoji is compared against a filler
of the _same_ number of tokens, so any attention a neighbour loses simply from the
sequence getting longer is netted out, and only an emoji-_specific_ theft survives.

- **Self-sink: strong** — the emoji hoards attention for _itself_.
- **Theft from the neighbour: essentially none** on Pythia (and only a weak, local
  effect on Qwen). Any redistribution is explained by the _length_ of the insertion, not
  by it being an emoji.

So it's a **self-sink, not a thief.**

### Leg 5 — The big one: does the sink attention do any _work_? _(`scripts/10`, Pythia only)_

This is the most striking result — and the first _causal_ leg, so its design matters most.

**The design.** Natural carrier sentences (`CARRIER_TEMPLATES`) place the emoji at the
start of a new line, so its lead is the clean `[F0 9F]`. The intervention **blocks
attention flowing _to_ the `[F0 9F]` key, in the 89 sink heads only**: each GPT-NeoX
attention module's `_attn` is rebound to a faithful copy that, just before the softmax,
sets the `[F0 9F]` key's score to −∞ _for the flagged heads_ and renormalizes the row over
the remaining keys (`edge_masked_softmax`, driven by an `EdgeController`; installed by
`install_edge_patch`). Nothing else in the model changes. We then measure the change in
next-token cross-entropy, **split by what is being predicted** (`delta_loss_for_condition`):
the emoji's own **continuation bytes** vs the **following words** after it — because a
local-assembly read and a forward "emoji-here" signal would land in different columns.

Three conditions pin down what the number means:

- **the ablation** — block `[F0 9F]` in the sink heads.
- **head-specific control** (`random-head`): block the _same_ `[F0 9F]` key, but in a
  matched count of _random non-sink_ heads (`random_nonsink_mask`, averaged over 5 draws).
  The sink heads must beat this, or they aren't special.
- **key-specific control** (`ordinary-key`): block an _ordinary following-word_ key in the
  _same_ sink heads. If the effect is about `[F0 9F]` specifically, this should do nothing.
- **robustness** (`mean-ablation`): leave attention untouched but overwrite the `[F0 9F]`
  **value** vector with an ordinary token's average value (`_neox_value_overwrite_hook`
  - `mean_value_over_positions`) — the mirror image: same attention, neutered content.

| condition                                  | continuation bytes | following words | meaning                                                                     |
| ------------------------------------------ | ------------------ | --------------- | --------------------------------------------------------------------------- |
| **block sink-head attention to `[F0 9F]`** | **−0.16 (±0.61)**  | −0.08           | a **near-no-op** (the spread is ~4× the mean → indistinguishable from zero) |
| random non-sink heads, same key            | **+1.03 (±0.38)**  | +0.01           | ordinary heads need the key _more_                                          |
| sink heads, ordinary key                   | +0.00              | −0.02           | nothing — but there's no sink-head effect for it to be specific _to_        |
| overwrite the `[F0 9F]` value              | **+3.85 (±1.23)**  | −0.29           | the value's _content_ is heavily used                                       |

_(mean (±std) of Δ cross-entropy in nats across 10 stimuli; higher = worse. The brackets
are the std across stimuli, and they carry the story: a mean small next to a large spread
is "idle," a mean several times its spread is a real effect.)_

Read it carefully: **the emoji token genuinely is read** (overwriting its value badly
hurts continuation prediction; even random ordinary heads need its key) — **but the heavy
sink-head attention is not where that reading happens.** The sink's dramatic long-range
pull is **causally near-idle**: switch it off and the model barely notices. The useful
reading is done quietly by ordinary local heads.

### Leg 11 — Confirming the split from the other side _(`scripts/11`)_

Leg 5 found the split by _intervening_; this leg confirms it by _looking_, with no
intervention at all.

**The design.** Reuse Leg 5's exact stimuli and sink-head set (`prepare_stimulus`,
`sink_head_mask`, imported straight from `scripts/10`), run clean forward passes, and for
every query position _after_ the `[F0 9F]` key record each head's attention back to that
key, tagged by two things (`collect_distance_values`): the **query distance** d = q − k,
and **whether that head is a sink head**. Averaging over heads and stimuli yields two
curves — sink vs non-sink attention as a function of distance — plus a region table
(`collect_region_values`) splitting queries into **continuation-byte** vs
**following/distant**, so it lines up cell-for-cell with Leg 5's loss split. A
coefficient-of-variation check across the far bins asks whether the sink's long-range
attention is _flat_ (default "parking") or _structured_.

- **non-sink heads** attend to `[F0 9F]` **sharply, up close** — peaked at the continuation
  bytes (~0.12 near → ~0.01 far): the real assembly read.
- **sink heads** attend **broadly and far** (~0.08, roughly uniform across distance): the
  idle long-range pull.

Two different jobs, two different head groups — and the source-side picture matches the
causal one exactly. The sink heads are the idle ones.

### Leg 6 — Is it the _emoji_, or just the `[F0 9F]` token? _(`scripts/12`, pilot)_

Up to here "emoji" and "`[F0 9F]` fragment" always travel together, so they can't be
told apart. This leg breaks them apart with non-emoji characters that _also_ start with
`[F0 9F]` (e.g. domino tiles, alchemical symbols) vs. non-emoji 4-byte characters with a
_different_ lead. **Design.** Same probe and same received-attention measurement — only
the _filler_ changes, so the lead byte-token is varied while holding "emoji-ness" off,
cleanly separating the token from the semantics.

On Pythia, attention to the same-lead non-emoji (E1) was **~0.99 of the emoji's**, while
the different-lead group (E2) was only **~0.30**. **It's the token, not the emoji:
`[F0 9F]` draws the attention whether or not a real emoji follows.** _(Caveat: this is a
development pilot, not a finalized result — the control set is still under review, and no
other model family tested showed a comparable emoji sink to replicate it on.)_

### Legs 14–18 — Four ways to attack the "idle sink" story, and whether it survives _(pilots)_

A skeptical reviewer could challenge Leg 5 four ways. Each script is a targeted variant of
the Leg-5 rig — a different output measure (14), a re-partition of the heads (15), a
different attention metric (16), a different loss denominator (17), or an added
compensation/self-attention check (18) — built to break the conclusion if it's fragile.
The story mostly **survives and is sharpened**:

- **14 — "The heads inject nothing anyway."** _Wrong:_ the sink heads _do_ push signal
  out through their output weights (even more than ordinary heads). So the emoji is not a
  dead value/output drain like the classic sink.
- **15 — "Sink heads and working heads are cleanly separate."** _Not quite:_ the roles
  **overlap** — many heads both pull long-range _and_ read locally. The split from Leg 5
  is a tendency, not a clean partition.
- **16 — "The whole thing is an illusion of the raw-attention metric."** _No:_ under a
  standard, more careful attention measure the emoji's rank actually **goes up**, not
  down. The measure is Kobayashi et al.'s norm-based attention, which weights each token's
  raw attention by the value it actually routes into the stream (`A × ‖W_O · v‖`) — so it
  separates "attended-to" from "contributes." That weighting **demotes** the empty classic
  BOS sink (shrunken value → near-zero routed signal) while **lifting** the value-carrying
  `[F0 9F]` (normal value, ~81st → ~88th percentile): two sinks that look alike on a raw
  heatmap diverge under the better metric.
- **17 — "That +3.85 value number is inflated."** _Partly fair, and important:_ the
  +3.85 is real but **narrow** — it lives on ~20 low-information continuation bytes.
  Averaged over the whole sentence it's only +0.23. **Any headline must state which
  tokens it's measured over.**
- **18 — "It's a self-attention artifact / the model silently repairs itself."** _No on
  both:_ the +3.85 is a genuine cross-token read, and there's no compensation from other
  heads when the sink heads are ablated.

Net: the Leg-5 "the sink attention is causally near-idle" conclusion **holds up** under
scrutiny, with the honest footnote that the big value number is a narrow,
continuation-byte figure.

### Leg 19 — Is the sink a _class_ of broken-off multi-byte leads, or `F0 9F`-only? _(pilot)_

If merge-gating (common characters merge whole; rare ones leave a broken lead fragment)
_manufactures_ these sinks, then **any** exposed multi-byte lead should sink, not just
`[F0 9F]`. Tested against other exposed leads (general-punctuation `E2 80`, CJK `E3 80`)
and controls. Result: **MIXED / PARTIAL.** No other lead fully matches `[F0 9F]`, but
several **sink partway** — e.g. the per-mille sign's `E2 80` lead reaches ~0.68, a wave
dash ~0.47. Most importantly, a **bare, _unmerged_ `F0` byte also sinks (~0.66)**. That
last point matters: **being a _merged_ token is not the decisive property** — an exposed
rare fragment at the start of a line is enough. (Ordinary word ~0.22, single ASCII
character ~0.31: the negative controls stay low, as they should.)

### Leg 20 — Resolving an apparent contradiction _(pilot)_

Leg 19's "a bare `F0` byte sinks" seemed to clash with an earlier note that "byte
fragments don't sink." Leg 20 chases it down and resolves it cleanly:

- **That earlier "byte fragment" control was never a raw fragment.** It was the literal
  ASCII string `"e2b1c4f0"` — eight ordinary text characters spelling out hex — which
  tokenizes into eight ordinary text tokens, no raw bytes at all.
- Position was already matched (no confound).
- A fresh, position-matched re-test at one fixed slot settles it: an **exposed raw
  byte-token sinks** (bare `F0` ≈ 0.66, per-mille ≈ 0.68) while **ASCII text does not**
  (the hex string ≈ 0.17, the ASCII letters of `"F0"` ≈ 0.15, an ordinary word ≈ 0.22).

**Conclusion: the gate is _exposure_, not merging.** What makes a token sink is being a
_rare, exposed raw byte-fragment sitting at the start of a line_ — not whether it was
technically a "merged" token, and not "emoji-ness." `[F0 9F]` is simply the most common
way such an exposed fragment arises, because emoji are the most common source of split
4-byte characters.

### Leg 21 — Does this replicate in a _different_ tokenizer family? _(`scripts/21`, pilot)_

Everything above is within one tokenizer lineage (Pythia / GPT-NeoX). Leg 21 asks: does
an exposed byte-token draw the same sink-like attention in **Qwen2.5-0.5B**, a different
family (and one using grouped-query attention)? Everything is re-derived from scratch for
Qwen — its own vocabulary, its own sink-head set (121 of 336 heads).

**Result: INCONCLUSIVE (underpowered), reported honestly rather than forced.** On Qwen,
the start-of-line slot is itself a **generic position sink** that catches _ordinary
words_ too: an ordinary word placed there already reaches 0.73 of the emoji's attention,
so even the known-good emoji positive control only reaches 1.37× the word baseline. When
the positive control is that weak, the test can't cleanly confirm _or_ refute
replication. What it does show, with that caveat: the **exposed byte-token (0.59) does
not exceed an ordinary word (0.73)** on Qwen — so there's no sign of the exposure-gated
byte sink here — and interestingly the pattern **inverts**: Qwen's sink attaches to the
**whole merged emoji token**, not to a bare exposed fragment. Also, in Qwen's large
vocabulary almost nothing stays exposed (only 2 of 10 emoji, 0 of 15 punctuation/CJK
test characters leave a bare byte-token). So the exposure-gated byte sink **may be
specific to GPT-NeoX-style tokenization**, but Leg 21 stops short of claiming that
firmly, because the Qwen test is underpowered.

### Leg 23 — Does it survive a different _architecture_? _(`scripts/23`, pilot)_

Qwen changed the tokenizer _family_; Leg 23 holds the family fixed (**GPT-2** is the same
byte-level BPE lineage as Pythia) and changes the **architecture** instead: GPT-2 uses a
_sequential_ transformer block, Pythia a _parallel_ one. If the sink survives, it can't be
an artifact of Pythia's parallel block. Everything is re-derived for gpt2-medium (355M,
chosen to match Pythia-410M's scale), including its own sink-head set.

**Result: WEAK but directionally consistent.** The ordering is clean and in the
exposure-gated direction — the exposed byte-token sits **1.57× the ordinary-word baseline**,
a **bare _unmerged_ `F0` byte** sits **1.47×** (the leg-19/20 exposure signature again), and
ASCII-hex text is **flat (0.37×)**. But the positive control only reaches 1.83× (under the
2.0× "powered" bar), so it's _suggestive, not confirmatory_: the effect **appears to survive
the parallel→sequential change**, at lower contrast than Pythia. Two inseparable reasons for
the lower contrast are stated honestly — GPT-2's 2019 WebText holds far fewer emoji than
Pythia's Pile (a weaker learned reflex), and the line-start slot is partly a generic
position-sink here — so architecture is _not_ credited as the sole cause.

### Leg 24 — Is GPT-2's weak echo real-but-diluted, or mostly position? _(`scripts/24`, pilot)_

**The design.** Leg 23 left GPT-2 ambiguous: a weak 1.57× echo with the positive control
_under_ the power bar. Leg 24 asks whether that weak headline is a **real signal the
averaging diluted**, or **just the slot** with no byte-specific effect underneath. Three
diagnostics, all on the _same_ gpt2-medium basis — no new model, no new sink set.

- **Check 1 — per-head, not mean.** The headline averages the byte-minus-word contrast
  over ~118 GPT-2 sink heads; if the effect lives in a couple of heads, that average
  drowns it. `per_head_sink_contrast` takes the additive contrast (byte received − word
  received) _per sink-head cell_, sorts it, and compares the **top-3 heads to the full-set
  mean**. Result: top heads ≈ **3.0**, about **16× the 0.18 mean** — **narrow+strong, and
  the mean hid it.**
- **Check 2 — is it just the slot?** A start-of-line slot is a mild magnet whatever sits
  there. Two moves isolate the byte-specific part: report the **additive excess** (byte −
  word at the _same_ slot, so the shared position baseline cancels), and run a **position
  sweep** (`POS_SWEEP_TEMPLATES`) injecting the same token progressively deeper, tracking
  the excess and its ratio to the position floor **P** (a neutral token, "the"). Result:
  the excess stays positive at every depth and the ratio _rises_ as the floor falls — the
  weak ratio was **position compression**, not an absent signal.
- **Check 3 — frequency within GPT-2.** If the mechanism were "seen seldom," an exposed
  lead GPT-2 saw _often_ should sink _less_ than the rare emoji lead. Result:
  **underpowered** — only three exposed leads have carriers (needs ≥5), and the one clean
  comparison runs _against_ the "frequent sinks harder" idea (the rare emoji lead out-sinks
  the common quote lead). Left open — which is what Leg 25 settles.

**Verdict: the GPT-2 sink is REAL but diluted + position-compressed** (not merely a
position artifact, not obviously Pythia-specific); the frequency story is left open.

### Leg 25 — The decisive one: _byte-structure_ or _rarity_? _(`scripts/25`, pilot)_

Every byte-token tested is **both** a raw fragment **and** low-frequency, so which property
drives the sink? These two explanations have never been pulled apart.

**The design.** Introduce a third kind of filler that is low-frequency but _not_ a
fragment — a **rare complete word** — and place all three at the same slot:

| filler                 | rare? | fragment? | role                     |
| ---------------------- | ----- | --------- | ------------------------ |
| byte-token (`F0 9F`)   | yes   | **yes**   | the sink being explained |
| **rare complete word** | yes   | no        | the decisive cell        |
| common complete word   | no    | no        | baseline                 |

If the rare _complete_ word stays **flat** while the byte-token sinks → **byte-structure**;
if it **sinks too** → **rarity**. The frequency match uses a proxy intrinsic to the
tokenizer: **byte-level BPE assigns token ids roughly in merge/frequency order, so a low id
≈ frequent and a high id ≈ rare.** So `pick_common_word` takes the smallest-id whole word
that lands as one token at the slot, and `pick_rare_word` takes the whole word whose id is
**closest to the byte-token's own id** — matched to its rarity. Each filler's received
excess over the common word feeds `classify_mechanism`: rare-word excess <33% of the
byte-token's → byte-structure, ≥66% → rarity, between → partial.

Two guards make it trustworthy. **Independence:** two fully self-contained passes (Pythia
powered/mean; GPT-2 corroboration read on _peak_ heads, because Leg 24 showed its mean is
position-diluted), each deriving its _own_ heads, frequency table, matched words and slot —
nothing shared, so no verdict can be an artifact of a shared choice. **Confound removal:**
the rare word must be a lowercase, word-initial _complete_ word (`word_lands_as_single_token`
— no capitalization or subword-piece artifact that would fake a rarity effect), and `F0 9F`
is flagged as only **mid-frequency**, not an extreme outlier.

| model                     | byte-token excess | matched rare-word excess | rare ÷ byte | verdict            |
| ------------------------- | ----------------- | ------------------------ | ----------- | ------------------ |
| **Pythia** (powered/mean) | 0.50              | 0.015 (`" reset"`)       | **0.03**    | **BYTE-STRUCTURE** |
| GPT-2 (peak-head)         | 2.57              | 1.47 (`" temporary"`)    | 0.57        | partial            |

On **Pythia the frequency-matched complete word is essentially flat** (3% of the byte-token's
excess) — and since it's itself a content word yet flat, this _also_ rules out a content-word
attraction, **isolating byte-structure**. GPT-2 shows a _partial_ contribution (57%), but on
the position-diluted peak metric with a function-word baseline, so it's suggestive and
confounded. **Combined read: byte-structure is the primary driver** (the clean, powered pass
is decisive); a secondary frequency/key-norm contribution in the sequential model is possible
but not cleanly isolated. So the proximate cause is the **raw byte-fragment structure**, not
rarity, not meaning, not merging.

### Leg 26 — Does the causal result hold on the token _real text_ makes? _(`scripts/26`, Pythia only)_

Every leg so far — including the big causal one (Leg 5) — measured the **newline-initial**
clean `[F0 9F]` token. That's a controlled-probe choice (§3, "how every leg is built"), not
how emoji sit in prose: real text puts an emoji _after a space_, mid-line, and byte-level BPE
**fuses that space into the lead**, producing a _different_ token — `[␣F0 9F]` (id 22692, the
lead for 8 of the 10 group-A emoji) or `[␣F0 9F 98]` (id 49042, the 😀/😤 family). The clean
`[F0 9F]` token the whole study is about **never appears** in that form. So: does Leg 5's
"the sink attention is causally idle" survive on the ecologically-dominant token?

**The design.** Additive and **read-only** — it imports Leg 5 (`scripts/10`) and reuses its
`EdgeController`, patched GPT-NeoX `_attn`, value-overwrite hook, loss split, controls, and
intervention validation _unchanged_. The one new piece, `prepare_stimulus_space`, mirrors
Leg 5's stimulus prep but (a) places the emoji mid-line after a space, and (b) swaps the
`F0 9F`-only lead guard for a space-merged guard (lead bytes must be `20 F0 9F…`); the record
shape is identical, so every reused helper runs with `f0_index` = the merged lead. Crucially
the **sink-head set is re-derived on the merged lead** (the clean lead's 89/384 set was for a
_different_ token), stimuli are **grouped by their observed lead id**, and the largest group
is the primary pass. Same four conditions as Leg 5, same continuation-vs-following loss split.

| condition (continuation bytes)  | **id 22692 (8 emoji)**        | clean `[F0 9F]` (Leg 5) |
| ------------------------------- | ----------------------------- | ----------------------- |
| block sink-head attention       | **−0.11 (±0.47)** — near-idle | −0.16                   |
| random non-sink heads, same key | +1.22                         | +1.03                   |
| sink heads, ordinary key        | +0.00                         | +0.00                   |
| overwrite the value             | **+4.24**                     | +3.85                   |

**Result: REPLICATES.** On the realistic token, blocking the sink-head attention is again a
near-no-op, the value's content is again heavily used (+4.24), and ordinary heads again need
the key more (+1.22) — the Leg-5 picture, intact. **The newline construction was not driving
the idleness.** (The re-derived sink set is _larger_ here — **111 of 384** — so the merged
lead recruits a somewhat broader sink circuit, but it stays just as idle.) The second lead,
id 49042 (😀/😤), is run as a **separate, honestly underpowered pass**: n = 2, sink-ablation
+0.27 but with std 1.17 — within one standard deviation of zero, so it's reported
**INCONCLUSIVE**, not forced into a "construction-sensitive" verdict (the auto-read refuses a
"hurts" call below 3 stimuli or when the mean is inside its own std, matching Legs 21/24).

This closes the ecological-validity gap on the causal side: the study's central causal
finding is a property of the emoji sink _as it actually appears in text_, not an artifact of
the line-start probe form.

### Leg 27 — What's the _mechanism_? Is it an outlier key norm? _(`scripts/27`, Pythia only)_

By now we know the _trigger_ (an exposed raw byte-fragment) but not the _mechanism_ that
turns that trigger into heavy attention. The textbook "attention sink" mechanism is an
**outlier key norm**: a key whose large magnitude makes its pre-softmax score high for
almost every query, regardless of content. Leg 27 tests whether the byte-fragment uses that
known mechanism — measuring the sink-head **key geometry** at each token type, whether the
attention is context-independent, whether key geometry orders the exposed-lead family, and
(causally) whether scaling the key norm down collapses the sink.

Two things had to be fixed mid-measurement, and both matter:

- **Raw key norm is useless here** — it's ~46 for _every_ token type (a shared
  "massive-activation" component swamps it), and even BOS isn't elevated, so raw norm can't
  detect the _known_ BOS sink. The right discriminator is the **deviation** of a token's key
  from the ordinary-key centroid.
- **Pre-softmax scores carry a huge shared offset** (~−1500), so context-independence must be
  read from the post-softmax **weights**, not the scores.

With those corrections, the result is a **nuanced negative**:

| signature                              | finding                                                                                                                                    |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| probe validity (BOS key deviation)     | **10.8, the highest** — the probe detects the known sink ✓                                                                                 |
| byte-fragment key deviation            | 8.4–8.8 vs ordinary words 5.5, rare word 6.5 — **modestly elevated, not a dramatic outlier**                                               |
| context-independence                   | weight to `[F0 9F]` is higher than to an ordinary key (0.084 vs 0.018) but **more** query-dependent (CoV 0.54 vs 0.24) — not a flat anchor |
| family: key deviation vs sink strength | **Spearman −0.80** — it *anti-*correlates (the bare `F0` deviates most yet sinks least)                                                    |
| causal: scale key norm → ordinary      | **no collapse** (1.33× of clean)                                                                                                           |

**A closer look at the "context-independence" row**, because it's the most telling and the
least obvious. A textbook key-norm sink is **content-blind**: _every_ later query attends to it
by about the same amount, no matter what that query is — a flat parking spot (this is how the
BOS sink is usually described). The test asks whether attention to `[F0 9F]` is flat like that,
or _swings_ depending on which query is attending. For each later query, take its post-softmax
attention weight to the `[F0 9F]` key (averaged over the sink heads); that gives one number per
query. Then measure how much those numbers **vary across queries** — the coefficient of
variation, CoV = spread ÷ mean. A low CoV means a flat anchor; a high CoV means the query's
content decides whether it attends. Against an ordinary following-word key as the contrast:

| key             | mean sink weight it pulls                       | CoV across queries (how much it swings) |
| --------------- | ----------------------------------------------- | --------------------------------------- |
| `[F0 9F]`       | **0.084** (more than ordinary — it _is_ a sink) | **0.54**                                |
| an ordinary key | 0.018                                           | 0.24                                    |

So `[F0 9F]` pulls more attention overall, **but its weight bounces from query to query about
twice as much as an ordinary token's** — the opposite of the flat, everyone-attends anchor the
key-norm story needs. (Read off the post-softmax _weights_, not the raw scores, which carry the
~−1500 offset.) This high query-dependence is actually the first fingerprint of the real
answer: it's exactly what a **query-side** mechanism produces — different queries align with the
byte-fragment's direction by different amounts — which is what Leg 28 confirms next.

So there _is_ a real token-specific key-geometry signal — exposed byte-fragments (and BOS)
sit further from the ordinary-key centroid than ordinary or frequency-matched rare words —
**but it is not the outlier-key-norm mechanism.** The elevation is modest, the attention
isn't context-independent, the key geometry *anti-*correlates with the graded sink strength,
and scaling the key norm doesn't collapse the sink. **The selectivity for the exposed
byte-fragment is a query-side / direction-specific effect, not raw key magnitude** — which is
the open thread the next leg would pull on. _(Caveat: the family correlation is only n = 4
and uses one representative character per lead, so the −0.80 is directional, not powered.)_

### Leg 28 — The mechanism, named: do the sink heads' _queries_ seek the byte direction? _(`scripts/28`, Pythia only)_

Leg 27 ruled the key side _out_ and pointed at the query side. Leg 28 pulls that thread and
**positively identifies the mechanism, causally**: the sink is **query-side directional
matching** — the sink-head queries carry a component aligned with the byte-fragment's key
_direction_, and that component is what drives the heavy attention.

**The design.** Reuse Leg 5's fused-QKV capture — but now take the **query** third `[0:d]` and
the **key** third `[d:2d]` — and the 89/384 sink set. Define the byte-fragment's key
**direction** as the unit vector of its _centered_ key (deviation from the ordinary-key
centroid, carrying Leg 27's lesson that the raw vectors share a massive offset). Then measure,
for the tokens that attend to the lead, how far each sink head's query projects onto that
direction, and — the causal test — **project that direction out** of the sink-head queries and
see whether the sink collapses. BOS is the key-side contrast.

| read-out                                          | finding                                                                                                         |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| sink-head query → byte-fragment direction         | **proj +2.09, in 89% of sink heads** — the queries actively seek it                                             |
| non-sink query → same direction                   | **−0.72** (27% of heads) — head-specific, the opposite sign                                                     |
| family: query alignment vs sink strength          | **Spearman +0.60** — alignment _orders_ the exposed family (it **reverses** Leg 27's −0.80)                     |
| causal: project the direction out of sink queries | sink weight to `[F0 9F]` **collapses to 0.19 of clean**, while an **ordinary key is spared (1.24×)** — specific |

**Result: MECHANISM IDENTIFIED.** The byte-token sink is **query-side**: specific heads hold
queries that point along the byte-fragment's centered key direction, and removing that one
direction from the queries causally dissolves the sink (0.19×) without touching an ordinary
key. The descriptive alignment (+2.09, 89% of heads) and the causal collapse agree, and the
same query component _orders_ the graded family (ρ +0.60) — exactly the thing key-geometry
failed to explain. **A prediction overturned:** BOS was expected to be the clean key-side
contrast, but its queries project _even harder_ onto its own key direction (+4.10, 98% of
heads). So this is the **same query-side mechanism as the classic BOS sink**, just with a new
(byte-fragment) trigger — not a distinct one. Reported that way rather than forced into the
predicted split.

_Metric lesson (caught mid-build, worth flagging)._ The first run looked self-contradictory —
~0 descriptive alignment yet a causal collapse — because the queries were centered by the mean
of the _same_ far queries, which forces the mean projection to **zero by construction**. The
advantage the model actually uses is `q_raw · (k_bf − centroid)`, so the fix is the **raw-query
projection** (center only the key to define the direction). The descriptive numbers then snapped
into agreement with the causal result. _(Caveats: the n = 4 family correlation is directional,
not powered; alignment is read on centered pre-rotary vectors, since rotary touches only 16/64
dims and those encode position, not the content deviation.)_

---

## 4. Putting it all together

The emoji "attention sink" looks, at first glance, like the classic beginning-of-text
sink — a leading token that soaks up attention. On the **surface descriptors it diverges**
from that classic sink — yet at the **mechanism level (Leg 28) it converges**: both are
driven by the same query-side directional matching, just with different triggers.

| axis                          | classic beginning-of-text sink                             | **emoji `[F0 9F]` sink (Pythia)**                                                   |
| ----------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| breadth                       | **broad** (most heads)                                     | **narrow** (few heads, one high spike)                                              |
| what it's keyed on            | position 0                                                 | the exposed raw byte-fragment `[F0 9F]`, at a line start                            |
| value stored there            | **shrunken** (~0.3, a no-op)                               | **normal** (~1.0)                                                                   |
| steals from neighbours?       | —                                                          | **no** (self-sink only)                                                             |
| does the attention do work?   | —                                                          | **near-idle** for next-token prediction                                             |
| depends on the tokenizer?     | —                                                          | **yes** — it's a byte-fragmentation effect                                          |
| underlying mechanism (Leg 28) | **query-side** (queries seek the BOS key direction, +4.10) | **same query-side mechanism** (queries seek the byte-fragment key direction, +2.09) |

**The one-paragraph takeaway.** In Pythia-410M, an emoji creates a narrow, high-peak
attention magnet. But the magnet is not about emoji meaning and not even really about
emoji: it's a **byte-fragmentation effect**. When a rare multi-byte character is left
_exposed_ as a raw byte-fragment at the start of a line, a handful of heads lock onto it
with a strong, long-range pull — and that pull is **causally near-idle**: you can switch
it off and next-token prediction barely changes. The actual "reading" of the emoji is
done separately, locally, by ordinary heads using the token's (normal-sized) stored
value. The whole effect is a quirk of how the text is chopped up, which is why it's
strong on byte-shattering Pythia and does not cleanly reproduce on whole-token Qwen.

**The replication ladder (Legs 21, 23, 24).** How general is this, beyond Pythia?

| model            | relationship to Pythia                                         | result                                                                                                           |
| ---------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **Pythia-410M**  | the original                                                   | strong, clean exposed-byte-token sink                                                                            |
| **GPT-2-medium** | _same_ tokenizer family, _different_ (sequential) architecture | **weak but real** — survives the architecture change; diluted + position-compressed, lower contrast (Legs 23–24) |
| **Qwen2.5-0.5B** | _different_ tokenizer family, large vocabulary                 | **inconclusive** — whole-token emoji + a position-sink swamp the test (Leg 21)                                   |

So the effect is a property of **byte-level-BPE models that leave fragments exposed**; it
weakens as the vocabulary grows (fewer fragments) and as emoji get scarcer in training data,
and it is _not_ tied to Pythia's specific architecture.

**The proximate mechanism (Leg 25).** Peeling apart the two things every byte-token has —
being a raw fragment, and being low-frequency — the decisive test says the sink attaches to
**byte-structure**, not rarity: a rarity-matched _complete_ word stays flat on the clean,
powered Pythia pass. Combined with Leg 20 (the gate is _exposure_, not merging) and Leg 6
(it's the `F0 9F` _token_, not emoji meaning), the chain of "what it's really about" is now:
**not meaning → not emoji-ness → the `F0 9F` token → any _exposed_ raw byte-fragment → because
it's a raw byte-fragment (not merely because it's rare).**

**The representational mechanism, pinned down (Legs 27 → 28).** Knowing the _cause_
(byte-structure) is not the same as knowing _how_ the model implements the attraction. The
obvious candidate — the textbook **outlier-key-norm** sink mechanism — was tested and **ruled
out** (Leg 27): the byte-fragment's sink-head key geometry is only modestly elevated over
ordinary words, the attention isn't context-independent, and key geometry _anti_-correlates
with sink strength across the exposed family (scaling it doesn't collapse the sink). That left
a **query-side / direction-specific** candidate, which **Leg 28 then confirmed causally**: the
sink-head _queries_ carry a component aligned with the byte-fragment's key _direction_ (proj
+2.09 in 89% of sink heads; non-sink heads the opposite sign), that alignment _orders_ the
graded family (ρ +0.60, reversing Leg 27's −0.80), and **projecting the direction out of the
queries collapses the sink to 0.19× while sparing an ordinary key.** So the mechanism is
**query-side directional matching** — and it turns out to be the **same mechanism as the classic
BOS sink** (whose queries project onto their own key direction even harder, +4.10), just fired
by a new byte-fragment trigger. Cause pinned (Leg 25), mechanism now pinned too (Leg 28).

---

## 5. Status, honesty notes, and limits

This matters for anyone citing these results:

- **Primary model is Pythia-410M.** The deepest results (Legs 5, 11, 14–20, 25) lean on
  Pythia, because the effect depends on emoji being byte-shattered. GPT-2 (Legs 23–25) gives
  weaker but real corroboration across an architecture change; Qwen (Leg 21) was
  **underpowered / inconclusive**, not a clean replication.
- **Many of the later legs are development pilots, not confirmatory results.** Legs 6 and
  14–25 are descriptive measurements with provisional, _relative_ reporting thresholds, not
  pre-registered statistical tests. They are labeled as such in their own outputs.
- **Underpowered results are reported as such, not forced.** Leg 21 (Qwen) and Leg 24's
  frequency check both triggered explicit "underpowered / inconclusive" guards rather than
  emitting a verdict the numbers couldn't support. GPT-2 reads use a _peak-head_ metric
  because its mean metric is position-diluted (Leg 24).
- **The study corrected its own story several times, in the open.** Leg 2b corrected Leg 2
  (the average hid the sink). Legs 19–20 corrected the implied claim that _merging_ was
  necessary (it's _exposure_). And in building Legs 24–25, two live confounds were caught and
  fixed — a per-head "concentration" test that mislabeled a diluted-but-strong signal as
  weak, and a capitalized/word-piece "rare word" that faked a rarity effect until it was
  replaced with a clean lowercase complete word. These revisions are kept, not papered over.
- **Headline numbers must state their denominator.** The dramatic "+3.85" value-ablation
  figure is a narrow, ~20-continuation-byte number; whole-sequence it's +0.23 (Leg 17).
- **The probe form was validated, not just assumed.** Every leg uses the newline-initial
  slot; Leg 26 confirmed the Leg-5 _causal_ result also holds on the after-a-space token real
  text produces (id 22692), so the central finding is not an artifact of the probe form. The
  second merged lead (id 49042, 😀/😤) is only n = 2 and reported **inconclusive**, not forced.
- **The mechanism is now measured, and it's shared with the classic sink.** Leg 27 ruled _out_
  the textbook outlier-key-norm mechanism (the key geometry is only modestly elevated and
  _anti_-correlates with sink strength); Leg 28 then identified the mechanism causally —
  **query-side directional matching** (projecting the byte-fragment key direction out of the
  sink-head queries collapses the sink to 0.19×). The honest footnote is that this turns out to
  be the **same** query-side mechanism as the classic BOS sink (BOS projects even harder onto
  its own key direction), _not_ a distinct one — the opposite of the clean split that was
  predicted — and the n = 4 family correlation (ρ +0.60) is directional, not powered.
- **Branch status.** Legs 19–28 (scripts `19`, `20`, `21`, `23`, `24`, `25`, `26`, `27`, `28`)
  currently live on branch `merged-lead-sweep`, additive and **uncommitted**, pending review.
  (A `gpt2-medium` entry was added to `config/models.yaml` so Legs 23–25 are reproducible.)

---

## 6. Mini-glossary

- **Token / byte-level BPE** — the chunks an LLM reads; here built by merging common
  UTF-8 byte sequences. Rare sequences stay split into raw bytes.
- **`[F0 9F]`** — the two-byte prefix shared by all `U+1F???` emoji. In Pythia it's
  often left as its own token, an incomplete fragment that displays as �.
- **Attention head** — one of the model's many parallel attention channels (Pythia-410M:
  384 of them). Different heads do different jobs.
- **Received attention** — how much attention later tokens send _back_ to a given token;
  the study's main measurement.
- **Attention sink** — a token that receives disproportionate attention without
  obviously earning it; classically the first token in the text.
- **Sink-head set** — the specific heads that attend to the emoji fragment far more than
  to ordinary words (89 of 384 on Pythia). The yardstick re-used across legs.
- **Value vector / value drain** — what a token "stores" for attending heads to read. A
  _drain_ (small value) means the token is a no-op parking spot; the emoji's value is
  normal-sized.
- **Ablation** — switching something off (an attention edge or a value) to see how much
  the model's predictions change. The core causal test.
- **Exposure vs. merging** — whether a rare character is left as a raw byte-fragment
  (exposed) or fused into a whole-character token (merged). Legs 19–20 found _exposure_
  is what gates the sink.
- **Byte-structure vs. rarity** — the two things every byte-fragment is at once: a raw
  multi-byte fragment, and a low-frequency token. Leg 25 dissociates them with a
  frequency-matched complete word and finds _byte-structure_ is the driver.
- **Dilution / peak-head metric** — averaging received attention over a large head set can
  hide a strong signal carried by a few heads. Reading the _top_ sink heads (peak-head)
  instead of the mean recovers it; GPT-2 needed this (Leg 24).
- **Powered / power guard** — a check that the known-good positive control clearly beats the
  baseline before any verdict is read; if it doesn't, the result is called _underpowered_
  rather than forced (Legs 21, 23).

---

## 7. Where the raw evidence lives

- **Legs 0–11:** `notes/RESULTS_SUMMARY.md` and the verbatim console logs in
  `outputs/logs/` (one file per leg per model).
- **Leg 6 (F0 control):** `notes/f0_control.md` and
  `notes/f0_control_pilot_report_2026-11-29.md`.
- **Legs 14–18:** `RESULTS_SUMMARY.md` (repo root) and `PROGRESS.md`, with full prints in
  `outputs/14_*` … `outputs/18_*`.
- **Legs 19–28:** `outputs/19_merged_lead_sweep/`, `outputs/20_leg3_reconciliation/`,
  `outputs/21_second_model/`, `outputs/23_gpt2/`, `outputs/24_gpt2_diagnostics/`,
  `outputs/25_rarity_dissociation/`, `outputs/26_leg5_realistic/`, `outputs/27_key_geometry/`,
  `outputs/28_query_side/` (each has a `summary.txt`).
- **The scripts themselves** (`scripts/NN_*.py`) each open with a detailed docstring
  explaining exactly what that leg does.

To reproduce any leg:

```powershell
conda activate eas            # interpreter: C:\Users\aderi\anaconda3\envs\eas\python.exe
python scripts/10_causal_ablation.py           # Pythia (primary) — the Leg-5 example
python scripts/21_second_model.py replication   # Qwen (replication) — the Leg-21 example
python scripts/23_gpt2.py gpt2-medium           # GPT-2 architecture test — Leg 23
python scripts/25_rarity_dissociation.py        # byte-structure vs rarity — Leg 25 (both models)
python scripts/26_leg5_realistic.py             # causal idleness on the space-merged lead — Leg 26
python scripts/27_key_geometry.py               # key geometry: is it the outlier-key-norm sink? — Leg 27
python scripts/28_query_side.py                 # query-side directional matching: the mechanism — Leg 28
```

_(The GPT-2 legs need `gpt2-medium` in the local model cache; it is pinned in
`config/models.yaml`.)_
