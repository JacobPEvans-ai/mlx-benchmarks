# Our own agent checks on Qwen4-35B-A3B (2026-12-22)

Five promptfoo suites from `llm-prompt-evals`, each a consecutive pair at concurrency 2 with thinking on, under
load. Cells are the mean score in percent, first run / second run, read back from the dataset. The model leads
and lags as of 2 runs; one day of runs matures nothing.

| Suite | RTX PRO 6000 Max-Q, vLLM, FP8 | Mac Studio M4 Max, oMLX 0.8.5, oQ6e-mtp |
| --- | --- | --- |
| tool-queries | 70 / 70 | 70 / 70 |
| agentic | 88 / 80 | 90 / 90 |
| hermes (`framework-eval`) | 86 / 87 | 85 / 85 |
| spl | 98 / 100 | 100 / 100 |
| triage | 100 / 100 | 100 / 99 |

Both builds score alike, so the weaker quantization costs nothing measurable here. The weakest suite on both is
tool-queries.
