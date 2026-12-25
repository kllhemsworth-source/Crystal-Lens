# Crystal Lens
**Mechanistic model editing and analysis for quantized transformers.**  
Research preview · Qwen3.5-0.8B NF4 · December 2026

Crystal Lens investigates how to change a model's internal representations without full retraining, how those changes propagate, and whether the model actually uses them during generation. It distinguishes representation, causal influence and behavioral generalization.

## Quick start

Open `index.html` in a browser. No server, account, model download or dependencies are required for the results explorer. For a local HTTP server:

```sh
python3 -m http.server 8000
```

Visit http://localhost:8000/. The dashboard can import JSON reports locally, filter experiments, show causal measurements, and export the currently loaded report; it does not run inference or modify model weights.

## Research results (historical experiment records)

| Experiment | Observation | Limitation |
|---|---|---|
| v0.20 — L2 analytical edit | L23 linear-probe accuracy 98.4%; QA 34/64 versus baseline 29/64; isolation 124/128 versus 128/128 | Linear decodability is not semantic understanding; C/D symmetric test failed |
| v0.36 — Semantic Integration | In the open-answer Zaren test, L2-only editing scored 0/4; late residual interventions showed positive forced-prefix log-odds effects | Diagnostic interventions do not establish permanent weight edits |
| v0.37 — Continuous routing | Joint continuous attention/MLP intervention: 4/6 snake mentions; continuous L18–22 residual: 5/6; baseline and L2-only: 0/6 | Small sample; donor specificity failure; mentions do not measure factual correctness |
| v0.38 — Component scan | Interim observation: joint projection input intervention 3/4 targets, 4/4 controls, versus 0/4 targets in baseline | Incomplete candidate scan, no verified final ranking or held-out results |

These are historical run summaries from the project conversation, not a fresh independent reproduction. The original notebook scripts and raw run artifacts have not yet been recovered into this release. All numerical summaries are labeled accordingly. No claim of scientific priority, universal editability, or production readiness is made.

## What is included

- Dependency-free research dashboard and import/export.
- Structured historical metrics and layer intervention measurements.
- Experimental protocol, acceptance criteria and AI contributor handoff.
- The original notebooks and optimizer are **not** included in this snapshot until the saved artifacts have been recovered and reviewed. This repository snapshot is not an executable model-editing engine.

## Open problems

1. Separate true concept integration from forced answer-token routing.
2. Isolate attention heads, gated channels and MLP contributions across L18–L23, with matched donor and random controls.
3. Find minimal interventions that work on unseen questions and labels.
4. Convert activation diagnostics into reversible NF4-compatible weight edits; verify exact packed-weight restoration.
5. Compare against strong baselines under identical prompts, seeds and quantization; add independent replication, larger tests and confidence intervals.
6. Publish executable original experiment scripts, environment lockfiles and sanitized raw results after verification.

See [experimental protocol](docs/PROTOCOL.md) and [handoff](docs/HANDOFF.md).

## License

Crystal Lens's original code and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE) (SPDX: Apache-2.0). Third-party model weights, libraries, and other third-party materials are governed by their own licenses; model weights are not distributed here.
