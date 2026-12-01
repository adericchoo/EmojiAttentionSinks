# Overnight run — results summary (scripts 14–18)

**Branch:** `reviewer-fixes-14-18` (off `f0-control-isaac`), additive, uncommitted.
**Model:** Pythia-410M (`EleutherAI/pythia-410m`), eager attention, float32, offline.
**Shared infra reused unchanged:** script 10 natural carriers + sink-head set (89/384),
script 08 value hooks, script 05/06 reductions. **F0 9F token id read live = 14931**
(the earlier 14675 was the merge-rank `id − 256`, not the token id — discrepancy resolved).

All five built and ran (status `BUILT+RAN`). Pilots, descriptive only; inherited
cut-offs provisional. Per-script detail in `PROGRESS.md`; full prints under
`outputs/<script>/summary.txt`.

| # | script | status | headline |
|---|--------|--------|----------|
| 14 | `14_effective_output` | BUILT+RAN | **Not a W_O drain.** Sink heads `‖v·W_Oʰ‖` = 4.36 ≥ ordinary 3.66; effective contribution higher in sink heads (0.22 vs 0.047). W_O slice verified (max err 7e-7). BOS routes small (0.69). |
| 15 | `15_head_partition` | BUILT+RAN | **Roles overlap, not cleanly dual.** pure-sink 24, functional 139, both 55 (overlap 0.60 of the 91 long-range sink heads). Only 2 heads sit in the "high long-range + ~0 output" corner. |
| 16 | `16_norm_based_attention` | BUILT+RAN | **Not a raw-attention illusion.** F0 9F percentile 81 (raw) → 88 (norm-based/Kobayashi); it *rises* under the standard correction. |
| 17 | `17_loss_normalization` | BUILT+RAN | **State the denominator.** Value-ablation +3.853 is a continuation-bytes-only figure; whole-seq +0.225, following −0.295. Continuation entropy 3.08 < following 4.03 nats (low-entropy UTF-8 0x80–0xBF). Sink-attn −0.164 (continuation). |
| 18 | `18_ablation_controls` | BUILT+RAN | **(a)** cross-only removal 3.249 ≈ all-reads 3.042 → +3.85 is a genuine cross-token read, **not** a self-attention artifact. **(b)** pre = post softmax = −0.164 (no implementation dependence). **(c)** non-sink attention 0.135 → 0.130 after sink ablation → **no Hydra compensation**. |

## What this says together

A reviewer could attack the leg-5 "the sink is idle" story four ways; these scripts
test each and mostly **strengthen** the honest picture rather than overturn it:

1. **The attention is not an illusion of the metric** (16) and the heads **do inject
   signal** through W_O (14) — F0 9F is *not* a BOS-style value/output drain.
2. The sink and functional roles **overlap** (15): many heads both sink long-range and
   read locally, consistent with 14.
3. The dramatic **+3.85 value-ablation number is real but narrow** (17): it lives on
   ~20 low-entropy continuation bytes; whole-sequence it is +0.23. Any headline must
   name its denominator.
4. That +3.85 is a **cross-token read, not a self-attention artifact**, the sink-head
   ablation number is **masking-method-independent**, and there is **no self-repair**
   masking it (18). So the leg-5 "near-no-op for next-token prediction" claim survives
   the controls.

## Caveats
- Pythia-410M only; Qwen holds many emoji whole and has no comparable head (out of scope).
- Descriptive pilots; near-zero / tercile / functional bars are reporting thresholds,
  not inferential tests. Cut-offs inherited from scripts 08/10.
- Script 18 needed one retry (a `KeyError: 'whole'` on the leg-10 reference row) and a
  read-text correction so the printed conclusion matched the numbers; both fixed, final
  run clean (exit 0). Offline tests: `tests/test_14_*` 3/3, `tests/test_18_*` 4/4.

## Files added (all new; nothing in src/eas, the probe, or scripts 04–13 changed)
```
scripts/14_effective_output.py       tests/test_14_effective_output.py
scripts/15_head_partition.py         tests/test_18_ablation_controls.py
scripts/16_norm_based_attention.py   PROGRESS.md
scripts/17_loss_normalization.py     RESULTS_SUMMARY.md
scripts/18_ablation_controls.py      outputs/14..18/*  (summary.txt + run.log; gitignored dir TBD)
```
