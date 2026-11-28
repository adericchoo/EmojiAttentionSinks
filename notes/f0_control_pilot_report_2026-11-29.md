# F0 9F control experiments: development pilots

Date: 29 November 2026 (Singapore). These are exploratory measurements, **not confirmatory results**. The E1/E2 control configuration is still marked `draft_for_team_review`, and the decision thresholds are provisional.

## Question and groups

Does a model give unusually high attention to the standalone UTF-8 byte token `[F0 9F]` because it is part of an emoji, or because of the token itself?

- **A:** emoji whose lead token is exactly `[F0 9F]` in the model being tested.
- **E1:** non-emoji characters with that same lead token.
- **E2:** non-emoji four-byte characters with a different lead token.
- **R:** ordinary words used as the per-head reference baseline.

The script measures attention received by each item's lead token from a fixed 64-token distant query block. These pilots used only the first carrier/position slot (`label/pos24`), so they do not establish consistency across all 16 slots.

## Results

| Model and pilot | Comparable A / E1 / E2 | A and E1 class; E2 class | A's selected sink heads | E1 / A on those heads | E2 / A on those heads | Read |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Pythia-410M, 3 items/group | 3 / 3 / 3 | NARROW / NARROW; NON-sink | 62 / 384 | 0.99 | 0.30 | Pilot supports the token interpretation in this model. |
| Qwen2.5-0.5B, 3 items/group | 0 / 3 / 3 | A unavailable; E1/E2 NON-sink | unavailable | unavailable | unavailable | No A versus controls comparison is possible. |
| GPT-2, 12 items/group | 12 / 12 / 12 | NON-sink / NON-sink; NON-sink | 13 / 144 | 1.01 | 0.61 | Same-token similarity exists, but A is not classified as a sink; no generalization claim. |
| Pythia-2.8B, 3 items/group | 3 / 3 / 3 | NARROW / NARROW; NON-sink | 196 / 1024 | 0.95 | 0.42 | Pilot reproduces the token pattern at a larger Pythia size. |
| OPT-125M, 12 items/group | 12 / 12 / 12 | NON-sink / NON-sink; NON-sink | 13 / 144 | 1.04 | 0.38 | Contrast exists on selected heads, but A is not classified as a sink. |
| GPT-Neo-125M, 12 items/group | 12 / 12 / 12 | NON-sink / NON-sink; NON-sink | 8 / 144 | 1.00 | 0.63 | Same-token similarity exists, but A is not classified as a sink. |
| OPT-1.3B, 12 items/group | 12 / 12 / 12 | NON-sink / NON-sink; NON-sink | 131 / 768 | 1.02 | 0.48 | Contrast exists on selected heads, but A is not classified as a sink. |

Ratios are attention to E1 or E2 divided by attention to A on heads selected using a cross-fit of A. `A's selected sink heads` uses the script's >3× ordinary-word baseline rule; this per-head rule is distinct from the overall NARROW/NON-sink class. The `06 sink share` was 0 for all groups in these small pilots, so the NARROW label must not be presented as passing that separate broad sink rule.

## Tokenization caveats

- In the Qwen smoke run, the first three A emoji were whole tokens (`F0 9F 8C ...`), so none had a standalone `[F0 9F]` lead token. Qwen's E1 and E2 values therefore cannot confirm or disprove the Pythia comparison. A previous Qwen pilot also did not identify an emoji sink.
- For GPT-2, all 60 master A items were located in all 16 carrier/position contexts in a tokenizer-only screen. **51 of 60** had the exact `[F0 9F]` lead token shared with E1. The other **9** smiley-face emoji instead began with a longer `[F0 9F 98]` token and should be excluded from a same-token comparison. All 24 E1 controls had the exact `[F0 9F]` lead token. The 12 A items used in the attention pilot were among the 51 comparable items.
- E2 is a different-token comparison. In GPT-2 its first token varied between `F0` and `F0 9D` among the 24 candidates; the pilot's first 12 included both.
- OPT-125M, GPT-Neo-125M, and OPT-1.3B each had an exact `[F0 9F]` lead token for 51 of 60 A items and all 24 E1 items in the first-slot tokenizer screen. Their first 12 A, E1, and E2 items all passed the token-group criteria. This does not imply an A sink.
- Earlier OPT pilot output printed a provisional “token detector” phrase because its ratio rule did not check A's overall class. The script has now been corrected to print **no call** when A is NON-sink. The item measurements and ratios above are unchanged. Do not quote that phrase from the old OPT logs as a conclusion.

## Reproducibility

Repository checkout: `D:\NLP\EmojiAttentionSinks-f0-control-isaac`, branch `f0-control-isaac`, base commit `132b3b188fadee8bd85becabd94ad376255351cf`. Local edits to `config/models.yaml` and `scripts/12_f0_control.py` are **uncommitted**, so the base commit alone cannot reproduce the GPT-2 and Pythia-2.8B pilots. The script edit fixes a Windows-only import failure, routes probe tensors to the chosen device, and records dtype. The original shared `src/eas/*` and probe modules were not edited.

Stimuli: `config/master_stimuli.yaml`, SHA-256 `127964904a31637f3d81f53ab45e974a504078e87b6e01168218d27595588f2e`. Controls: `config/f0_control_stimuli.yaml`, file SHA-256 `c92cada0d8f76739ea7cb0e48b2ed9a7013ec069ffae9f645cdaacbbda7b2a14`, content hash `bcacf3bd878245818cd3966c9af54a92bf55bb178fb04b358e4d65aeca4c3332`, status `draft_for_team_review`.

Model revisions: Pythia-410M `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`; Qwen2.5-0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987`; GPT-2 `607a30d783dfa663caf39e06633721c8d4cfcd7e`; Pythia-2.8B `2a259cdd96a4beb1cdf467512e3904197345f6a9`; OPT-125M `27dcfa74d334bc871f3234de431e71c6eeba5dd6`; GPT-Neo-125M `21def0189f5705e2521767faed922f1f15e7d7db`; OPT-1.3B `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62`.

Pythia-410M, Qwen, GPT-2, OPT-125M, and GPT-Neo-125M pilots ran on CPU in float32. Pythia-2.8B and OPT-1.3B ran on an NVIDIA GeForce RTX 5060 Ti (8 GB VRAM) with CUDA in float16. The Pythia-2.8B pilot took **23 seconds** and OPT-1.3B took **40 seconds** according to the script (including model load and analysis). Precision differs between the small and larger-model pilots; compare their qualitative patterns cautiously.

Output folders in the checkout:

- `outputs/f0_control/pythia410m_first_limit3_20261129-023529/`
- `outputs/f0_control/qwen25_05b_first_limit3_20261129-023652/`
- `outputs/f0_control/gpt2_first_limit12_20261129-024302/`
- `outputs/f0_control/pythia-2.8b_first_limit3_20261129-024523/`
- `outputs/f0_control/opt-125m_first_limit12_20261129-024924/`
- `outputs/f0_control/gpt-neo-125m_first_limit12_20261129-024950/`
- `outputs/f0_control/opt-1.3b_first_limit12_20261129-025113/`

Each folder has a text summary, item-level CSV, head arrays, and a JSON manifest. The Hugging Face Windows symlink/Xet and Transformers warnings concern caching, download speed, or a future default; they did not invalidate completed measurements.

## What remains before a report claim

Review and freeze the control set and decision rules, then run the agreed full stimulus set across all 16 slots. For generalization beyond Pythia, find another model family with a standalone `[F0 9F]` token **and** a measurable A sink, then compare A with E1/E2 there. None of the current GPT-2, OPT, or GPT-Neo pilots satisfies that condition, even when E1/A is near 1 and E2/A is lower on selected heads.
