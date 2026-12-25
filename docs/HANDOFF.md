# AI contributor handoff

## Recovered sources

Original v0.36/v0.37 scripts, readmes and complete JSON reports are now included. See [archive manifest](../reports/archive-manifest.json) for hashes and provenance. The private historical notebook URL was removed from the v0.36 script/readme only. Both reports record `status: complete` and `rollback_exact: true`; verify the fingerprint definition and re-run before making stronger claims. v0.20/v0.38 remain historical summaries. Original `.pt` activation tensors, older optimizer and completed v0.38 scan are not included.

## Reproduction

Read [v0.36 instructions](../experiments/v0.36/README.md), then [v0.37 instructions](../experiments/v0.37/README_v0.37.md). These are original Kaggle/IPython scripts, not standalone CLI tools. v0.37 reuses model/tokenizer globals initialized by v0.36. Do not silently reconstruct a substitute optimizer or relabel causal activation replay as a persistent weight edit. Start with the exact pinned revision, NF4 double quantization and FP16 compute. Read [PROTOCOL.md](PROTOCOL.md), freeze held-out criteria and compare to matched controls. Score open generation separately from lexical mentions and forced-prefix log odds.

## Roadmap

- P0: Reproduce original scripts; lock environment; verify exact restoration and recover earlier optimizer source.
- P1: Complete component scan and independent held-out tests with controls.
- P2: Build sparse channel/head interventions and test generalization; avoid tuning to held-out set.
- P3: Reversible weight-space NF4 editor plus quantization-aware optimizer.
- P4: Local inference/editing interface with rollback and versioned patch ledger.
- P5: Independently reproducible research release under Apache-2.0.

## Dashboard

`reports/historical.json` is embedded in `index.html` for offline browsing. Original raw archives have a different schema and can be viewed in the JSON inspector. Imported data remains local.
