# Semantic Integration protocol

## Setup

Use the same Qwen/Qwen3.5-0.8B NF4 checkpoint for baseline and intervention; recorded revision: `2fc06364715b967f1860aea9cf38778875588b17` (verify against the original source before rerunning). Record Transformers, PyTorch, bitsandbytes, tokenizer, device, seed, prompt formatting, exact quantization configuration and model architecture. Do not use a full-precision substitute and label it NF4.

## Conditions

- Native knowledge: Cobra.
- Synthetic concept: Zaren, a new snake species, with the specified relation only.
- Explicit prompt control: Zaren described as a snake.
- Unedited Zaren, unrelated concepts, swapped donors and matched random controls.

Evaluate open questions (definition, description, category, shared traits, reptile relation, origin), paraphrases, novel answer labels, and unrelated controls. Never require invented origin or species-specific facts. Score correctness and unknown handling separately from mere keyword mentions.

## Causal procedure

1. Record residual, attention output and MLP output across actual layer modules. Verify architecture: distinguish full attention heads from linear/gated attention output groups. Match donor positions and sequence lengths.
2. Compare baseline with L2 edit (same inputs); record clean and edited logits and intermediate contributions. For MLP, z = SiLU(gate_proj(x)) * up_proj(x); contribution of channel j is z_j times down_proj column j. Rank by norm and signed projection onto a preregistered answer direction separately.
3. Patch single components, then joint L18–L22, during prefill only and every autoregressive decoding step. For ongoing interventions, align donor to the recipient's generated prefix using teacher forcing; avoid copying a future token or reference answer into an earlier position. Inspect whether results depend on the donor category or donor identity.
4. Use matched random top-K and no-op hooks; distinguish activation-space restoration from permanent weight modification. Sweep K on discovery data; freeze K and thresholds before held-out evaluation.
5. Evaluate exact answer, factual rubric, abstention, entity specificity, unrelated prompt logits and KL divergence. Report numerator/denominator, uncertainty, paired effects, failures and original outputs.
6. Restore hook handles in finally blocks; compare exact underlying packed NF4 weights, quantization state and baseline outputs. Never report rollback without comparing actual tensors/bytes.

Acceptance criterion: improvement on held-out open questions and symmetric labels, donor specificity and unrelated control performance without material degradation; report any unsuccessful hypothesis. A perfect small development set does not establish generalization.
