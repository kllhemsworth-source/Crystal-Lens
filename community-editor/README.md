# Crystal Lens — Community Model Editor v0.1
Standalone local research prototype; separate from the public Crystal Lens Research Console. It contains only conventional additive matrix edits, explicit outer products, greedy inference and KL evaluation. No private optimizers or advanced editing engines are included. **Nothing is published automatically.**

## Quick start
Requires Python 3.10+ (tested with Python 3.12).
```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m community_editor
```
Open **http://127.0.0.1:8765**. The server is loopback-only. Close with Ctrl+C. No telemetry or external model download in the app. Port can be changed with `--port 8766`.

### Five-minute demo
The default **Crystal Tiny** is a genuine small bigram model using a deterministic float32 transition matrix; it is deliberately not a transformer and is not a scientific benchmark.
1. Run comparison without any patch. Zaren and Velmox produce “mystery .”; Cobra produces “snake .”.
2. Apply the preset manual patch `[[8, 2, 8]]` on `transition.weight` (row 8 = snake, column 2 = Zaren).
3. Run comparison. Zaren now produces “snake .”; Velmox and Cobra remain unchanged. Expand with your own prompts.
4. Export JSON if desired; click Rollback. Byte hashes of the selected matrix must match. Compare again to confirm baseline.
5. Try low-rank method with the example. It is mathematically the same rank-one edit, not a distinct learned method.

### Local Hugging Face model (optional)
```sh
python -m pip install -r requirements-hf.txt
```
Select “Local Hugging Face causal LM”, enter an existing local model folder (or cached model ID), choose CPU or CUDA and Load. The application requires safetensors weights, does not execute remote model code, and uses `local_files_only=True`; obtain models separately according to their own licenses. Choose a supported 2D floating-point parameter and inspect any row/column. CPU loads FP32; CUDA loads FP16. This is **not NF4/Q4/INT8 editing**. Quantized models are rejected. Architecture-specific implementations and device support vary. The optional adapter is not exercised in the base tests if PyTorch/Transformers are missing.

## Operations
- **Manual:** `[[row,col,delta], ...]`, cumulative additive entries.
- **Low-rank:** `{"scale":0.01,"terms":[{"u":[[0,1]],"v":[[1,1]]}]}` computes an explicit sum of up to 8 sparse outer products. Factors are supplied by the user; there is no automatic optimization, no semantic guarantee and no adapter training. Rank describes the mathematical update before dtype rounding; duplicates across terms add.
- A single active patch is allowed. We snapshot the selected matrix, verify the modified bytes, and retain the original in RAM. Compare temporarily restores the original then reapplies the edited snapshot in a finally block. No inference cache is reused.
- KL(base || edited) is computed in nats using stable log-softmax over the full vocabulary of next-token logits at the identical final prompt position. Mean KL includes every submitted prompt. This does not measure semantic correctness or whole-sequence similarity.
- Rollback uses exact SHA-256 comparison against the original selected matrix, not the whole model. Tied tensors may share underlying weights. No checkpoint writes; edits are in memory and lost when closing the process.
- Limits: 128 MiB per selected matrix; 4,096 requested nonzero coordinates, 8 factors, 16 prompts, 64 new tokens; HF 256 input tokens. Float32/float16 rounding may eliminate updates; such no-op edits are rejected. Large models need enough RAM/VRAM for loading plus two matrix snapshots.
- The report records model label, method, matrix, hashes and per-prompt outputs. It contains user prompts; export only if desired.

## Tests
```sh
python -m unittest discover -s tests -v
```
Base tests do not download any model. Optional HF integration test builds a tiny randomly initialized GPT-2 locally with a generated tokenizer and safetensors checkpoint if the dependencies are installed.

## Scope and provenance
Designed from the public README and interface style at https://github.com/kllhemsworth-source/Crystal-Lens. This is new standalone source, published in a separate subdirectory of that repository. Its interface follows the dark research-console visual language. No original research script, private archive or private optimization code is incorporated. Model weights are not distributed. Released under the Apache License, Version 2.0; see LICENSE. Third-party models and dependencies retain their own licenses.
