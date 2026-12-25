# AI contributor handoff

## Start here

This snapshot contains the results explorer and historical summaries, not the recovered original model-editing implementation. Do not silently reconstruct a different optimizer and label it an existing Crystal Lens implementation.

Prior source inventory observed in the Kaggle notebook file tree:
- Crystal_Lens_v0.36.py
- Crystal_Lens_v0.36_handoff.zip
- Crystal_Lens_v0.37.py
- Crystal_Lens_v0.37_handoff.zip
- README.md, README_v0.37.md
- crystal_semantic36.json, crystal_semantic37.json
- crystal_semantic36_decode.pt, crystal_semantic36_prefill.pt

The browser download failed; original bytes are not in this snapshot. The v0.38 scan was interrupted from the assistant's perspective. Recover actual archives first, inspect for secrets and third-party assets, preserve hashes and original provenance, and separate raw results from interpreted results. Do not publish checkpoint weights or activation dumps by default.

Read PROTOCOL.md, then compare original scripts with the historical metrics in reports/historical.json. Re-run unchanged original experiments before modifying them. Test the discrete NF4 optimizer on GPU; its current verified status is not established here.

## Roadmap

- P0: Recover source and manifests; validate environment and exact restoration.
- P1: Complete component scan and independent held-out tests with controls.
- P2: Build sparse channel/head interventions and test generalization; avoid tuning to the held-out set.
- P3: Reversible weight-space NF4 editor plus quantization-aware optimizer, then compare to baselines.
- P4: Local inference/editing interface with safe rollback and versioned patch ledger.
- P5: Reproducible release with source license selected by owner.

## Dashboard data format

The historical report is embedded in index.html to support opening locally without a server. The import format is documented by reports/historical.json. Imported arbitrary JSON is viewable as raw data; dashboards require valid schemaVersion=1. Data stays in the browser, no external transmission.
