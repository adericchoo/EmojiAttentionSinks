# Overnight run — progress log (scripts 14–18)

Branch: `reviewer-fixes-14-18` (off `f0-control-isaac`), additive, uncommitted.
Model: Pythia-410M. One line appended per script as it is built and run.

| time | script | status | output | note |
|------|--------|--------|--------|------|
| run1 | 14_effective_output | BUILT+RAN | outputs/14_effective_output/summary.txt | W_O slice verified (7e-7); sink=89/384; F0 9F id=14931 live; sink ||v·W_O||=4.36≥ord 3.66 → NOT a W_O drain (idleness is downstream cancellation); offline test 3/3 pass |
| run2 | 15_head_partition | BUILT+RAN | outputs/15_head_partition/summary.txt | sink set 91/384; pure-sink 24, functional 139, both 55 (overlap 0.60) → NOT cleanly disjoint; many sink heads also inject signal (coheres with 14) |
| run3 | 16_norm_based_attention | BUILT+RAN | outputs/16_norm_based_attention/summary.txt | F0 9F rank high under BOTH raw (pct 81) and norm-based/Kobayashi (pct 88, rises) → not a raw-attention illusion; persists under the standard correction (coheres with 14) |
| run4 | 17_loss_normalization | BUILT+RAN | outputs/17_loss_normalization/summary.txt | reproduces leg-10: value-abl continuation +3.85 but whole-seq only +0.23, following −0.30; sink-attn continuation −0.164; continuation entropy 3.08<4.03 → +3.85 is a low-entropy continuation-byte number; quote the denominator |
| run5 | 18_ablation_controls | BUILT+RAN | outputs/18_ablation_controls/summary.txt | (a) cross-only 3.249≈all 3.042 → +3.85 is a genuine CROSS-token read, NOT a self-attention artifact; (b) pre=post=−0.164 (no impl. dependence); (c) non-sink att 0.135→0.130, no Hydra compensation. One KeyError fixed on retry; read text corrected to match numbers; offline test 4/4 pass |
