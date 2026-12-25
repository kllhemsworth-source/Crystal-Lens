# Crystal Lens
**Mechanistic model editing and analysis for quantized transformers.**  
Research preview · Qwen3.5-0.8B NF4 · December 2026

Crystal Lens investigates how to change a model's internal representations without full retraining, how those changes propagate, and whether the model actually uses them during generation. It distinguishes representation, causal influence and behavioral generalization.

## Community Model Editor v0.1

A separate, local-only prototype for basic manual additive weight editing and explicit low-rank patches, before/after generation, full-vocabulary next-token KL and exact selected-matrix rollback. The included tiny model is a deterministic teaching example; the optional local Hugging Face integration is not yet independently validated. No quantized model editing, automatic optimization, model weights or private algorithms are included.

See [Community Editor installation and instructions](community-editor/README.md) and [validation](community-editor/VALIDATION.md).

## Quick start

Open `index.html` in a browser. No server, account, model download or dependencies are required for the results explorer. For a local HTTP server:

```sh
python3 -m http.server 8000
```

Visit http://localhost:8000/. The dashboard can import JSON reports locally, filter experiments, show causal measurements, and export the currently loaded report; it does not run inference or modify model weights.

## Research results

| Experiment | Observation | Limitation |
|---|---|---|
| v0.20 — L2 analytical edit | L23 linear-probe accuracy 98.4%; QA 34/64 versus baseline 29/64; isolation 124/128 versus 128/128 | Linear decodability is not semantic understanding; C/D symmetric test failed |
| v0.36 — Semantic Integration | In the open-answer Zaren test, L2-only editing produced 0/4 snake mentions on unhinted questions; explicit-donor late residual interventions showed positive forced-prefix log-odds effects | Diagnostic interventions do not establish permanent weight edits |
| v0.37 — Continuous routing | Joint continuous attention/MLP intervention: 4/6 snake mentions; continuous L18–22 residual: 5/6; baseline and L2-only: 0/6 | Small sample; donor specificity failure; mentions do not measure factual correctness |
| v0.38 — Component scan | Interim observation: joint projection input intervention 3/4 targets, 4/4 controls, versus 0/4 targets in baseline | Incomplete candidate scan, no verified final ranking or held-out results |

The v0.36 and v0.37 summaries have been checked against the recovered original JSON reports; both record completion and exact rollback according to the experiment's fingerprint. The v0.20 and interim v0.38 summaries remain historical conversation records. No independent GPU rerun has been performed. No claim of scientific priority, universal editability, or production readiness is made.

## What is included

- Dependency-free research dashboard and import/export.
- Structured historical metrics and layer intervention measurements.
- Experimental protocol, acceptance criteria and AI contributor handoff.
- Original v0.36 and v0.37 experiment scripts, accompanying readmes and full JSON reports (see below). The historical notebook scripts retain Kaggle/IPython workflow assumptions. The discrete NF4 optimizer and v0.38 final scan are not included; this is not yet a standalone production editing engine.

## Original experiments

| Version | Source | Raw report |
|---|---|---|
| v0.36 | [Python script](experiments/v0.36/Crystal_Lens_v0.36.py) · [instructions](experiments/v0.36/README.md) | [JSON](reports/crystal_semantic36.json) |
| v0.37 | [Python script](experiments/v0.37/Crystal_Lens_v0.37.py) · [instructions](experiments/v0.37/README_v0.37.md) | [JSON](reports/crystal_semantic37.json) |

[Archive manifest](reports/archive-manifest.json) records source and published SHA-256. A private notebook URL was omitted from v0.36 source/readme; its executable logic is unchanged. Both scripts parse successfully. Run in a Kaggle GPU/IPython environment; v0.37 depends on v0.36 model setup and live globals. Install `transformers==5.27.1`, `accelerate>=1.6`, `bitsandbytes>=0.48`, and `psutil` before running; use appropriate PyTorch CUDA build. Original activation `.pt` files were not included in the user-provided compact archives.

## Open problems

1. Separate true concept integration from forced answer-token routing.
2. Isolate attention heads, gated channels and MLP contributions across L18–L23, with matched donor and random controls.
3. Find minimal interventions that work on unseen questions and labels.
4. Convert activation diagnostics into reversible NF4-compatible weight edits; verify exact packed-weight restoration.
5. Compare against strong baselines under identical prompts, seeds and quantization; add independent replication, larger tests and confidence intervals.
6. Publish environment lockfiles, independent reproduction, older editor/optimizer source and completed v0.38 results after verification.

See [experimental protocol](docs/PROTOCOL.md) and [handoff](docs/HANDOFF.md).

## License

Crystal Lens's original code and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE) (SPDX: Apache-2.0). Third-party model weights, libraries, and other third-party materials are governed by their own licenses; model weights are not distributed here.
