# Validation — local prototype
- Python 3.12, NumPy; no external model or model weights downloaded.
- 13 automated tests passed (10 engine tests, 3 localhost HTTP/API tests). One optional Hugging Face test skipped: torch/transformers not installed in this workspace.
- JavaScript syntax checked with Node.
- Attempted a headless browser UI test, but the executable was missing in this workspace. Browser rendering and interactive export are not independently verified here. The HTTP workflow itself was verified using requests, including invalid-patch and missing-session-token rejection.
- Actual demo report: see demo_report.json. Tiny bigram manual patch changes Zaren only, mean KL 0.6931803278244691 nats, controls 2/2 preserved, exact matrix rollback. This is a deliberately constructed demo, not evidence of transformer knowledge editing.
- No production, security audit, model-specific accuracy or GPU claims. These validation results predate publication; no GitHub modifications occurred during testing.
