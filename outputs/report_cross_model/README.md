# Cross-model F0-control outputs referenced by the report

These folders contain completed, generated F0-control pilot outputs for model families/checkpoints discussed in the final report. Each run directory retains its `summary.txt`, `manifest.json`, `items.csv`, and `heads.npz` where produced.

## Scope and interpretation

- Every included run is explicitly labeled in its summary as a **development pilot**, descriptive, and **not confirmatory**.
- Runs use the first slot and the first 3 or 12 stimuli per group, as recorded in each summary and manifest. They are not full-scale replications.
- The outputs support the report's cross-model tokenization/control screens and pilot classifications. They are not the full Pythia-410M causal/mechanism output set and must not be presented as such.
- Model folders that could not support a valid `[F0 9F]` comparison are retained only when the report discusses the tokenizer screen/exclusion. Read the folder summary before quoting its classification.
- Llama-3.2 is not included because access was gated and no run output was produced.
- Unrelated exploratory runs (including Baguettotron and EXAONE) and the separate OLMo-2 follow-up are not included because they are not listed as report results.
- The report's own model-count wording/table should be checked against these named folders before publication; this upload preserves the outputs and does not redefine that count.

## Included run folders

- Apertus 0.5B (tokenization screen; excluded from a valid comparison)
- Gemma-4 E2B (no comparable `[F0 9F]` control)
- GPT-Neo 125M
- GPT-2 (12-item run; a smaller preliminary 3-item run is omitted)
- MiniCPM5 1B
- OLMo 1B 0724
- OPT 125M and OPT 1.3B
- Phi-2
- Pythia-410M and Pythia-2.8B (3-item pilots)
- Qwen2.5-0.5B (3-item tokenizer/control smoke run)
- Qwen3.5-0.8B-Base
- SmolLM2 360M
- TinyLlama 1.1B (tokenization screen; excluded from a valid distinct-lead comparison)

Use each `manifest.json` for the model revision and run settings; use `summary.txt` for the observed classification and caveats. The values are exploratory and should be described as pilot evidence.
