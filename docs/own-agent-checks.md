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

## One MacBook Pro M4 Max 128GB, oMLX 0.8.9, oQ6e-mtp (2026-12-24)

Under load, one run per cell, read back from the dataset. Total tokens per second on real code with the draft head on:
390 at 4K input and one request, 515 at four requests, 907 at 32K input and one request. 160 of 160 tool calls are
valid; with thinking on, the multi-turn track degraded in round 18.

The public set `nvats/codeskills-bench` (23 small Python repair tasks, mini-swe-agent, time limits times 4) gives 20 of
23 solved in the first attempt and 20 of 23 in the second, with a median of 6 and 6.5 added lines per solved task. The
first attempt is the score. One task failed only in the first attempt, another only in the second.

Not run: `access-control`, because its tasks forbid internet access and Harbor cannot enforce that with Apple
containers. No ready-made public set was found for Ansible, Cribl or Semaphore.

## DeepSeek V4.1 Flash oQ2e on two Macs, oMLX 0.8.9 (2026-12-24 to 2026-12-26)

One model split over two M4 Max 128GB Macs, draft head off, read back from the dataset. Total tokens per second on real
code: 332 at 8K input and one request, 275 at four requests, 493 at 32K input and one request. 160 of 160 tool calls
are valid.

| Set | DeepSeek V4.1 Flash oQ2e | Qwen4-35B oQ6e-mtp, one Mac |
| --- | --- | --- |
| `nvats/codeskills-bench`, first attempt | 21 / 23 | 20 / 23 |
| BigCodeBench-Hard, first 30 tasks, 29 scored | 14 / 29 | 13 / 29 |

One run each, so the differences rank nothing. On five private coding tasks from our own merged changes, 7 of 10
DeepSeek runs passed all hidden tests.

## Muse Glimmer 1.5 IQ3_S on an RTX 4080 SUPER 16GB (2026-12-24)

Read back from the dataset. 40 of 40 tool calls are valid. `nvats/codeskills-bench` gives 22 of 23 solved in the first
attempt, which is the score, and 22 of 23 in the second. BigCodeBench-Hard, first 30 tasks, gives 13 of 29 scored tasks
in one run.
