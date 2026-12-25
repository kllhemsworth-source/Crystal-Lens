# Crystal Lens v0.36 — Semantic Integration

Independent notebook because original notebook source exceeded Kaggle's 1 MB limit. Historical notebook: [private notebook URL omitted]. The old draft was preserved; previous version commits may have failed.

Model Qwen/Qwen3.5-0.8B, revision 2fc06364715b967f1860aea9cf38778875588b17, NF4 with double quantization, FP16 compute. Install cell precedes experiment. Run only those two cells.

Four conditions: natural cobra; unknown Zaren (clean); Zaren after analytical L2 down_proj NF4 class-direction edit; Zaren with explicit fictional snake description on original weights. No origin, venom, specific habitat or unique traits are encoded. Classification direction learned from multiple natural snakes vs other reptiles, and reptiles vs other animals. Cobra excluded from edit donors. Natural probes use separate species from edit donors, with disjoint species test, and compare subject and answer positions. Q4/Q5 mention snakes/reptiles, so report these separately; probe decodability is not causal integration.

Greedy free generation for six questions, limit 36 tokens; diagnostic interventions use separate category completion prefix, not a multiple-choice QA test. Causal scan replaces a single component at subject or answer, selected sites also tested in free autoregressive generation. Explicit-prompt donor alignment uses positions, not full sequence. Causal replay needs reference activations and is not a deployable patch. Lexical flags are not semantic grading. Read raw answers and note unwarranted specific claims.

Files: Crystal_Lens_v0.36.py, crystal_semantic36.json (atomic partial report), crystal_semantic36_prefill.pt (all 24 layers x residual/attention/MLP, all prompt tokens, IDs and positions), crystal_semantic36_decode.pt (last-position outputs per generation step, generated IDs and attention masks), README.md and compact handoff ZIP. Raw .pt tensors are intentionally separate from compact ZIP. No persistent patch accepted; verify CL36_ROLLBACK_EXACT True. If failed, start a clean runtime.
