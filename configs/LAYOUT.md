# configs/ layout

TOML files define upstream suites and runbooks. The external Ansible dispatcher
consumes campaign recipes, reads the allow-list with `community.general.from_toml`,
and validates survey inputs against inventory and the model registry.

## Layout (as shipped)

```text
configs/
├── LAYOUT.md                 # this file
├── lm-eval/
│   ├── reasoning.toml        # registry-selected GSM8K campaign
│   ├── coding.toml           # registry-selected MBPP campaign
│   ├── ruler.toml            # registry-selected long-context RULER campaign
│   ├── math-hard.toml        # minerva_math500
│   ├── quick-intelligence.toml # registry-selected leaderboard_mmlu_pro quick pass
│   └── gpqa-diamond.toml     # registry-selected gpqa_diamond_cot_zeroshot pass
├── evalscope/
│   ├── hle.toml       # HLE
│   ├── scicode.toml   # SciCode
│   ├── aa-lcr.toml    # AA-LCR
│   ├── livecodebench.toml    # registry-selected LiveCodeBench v6 pass (EvalScope)
│   └── ifbench-openai.toml  # cloud-router IFBench run (EvalScope OpenAI API)
├── gbench/
│   ├── golden-smoke.toml     # gbench deterministic Golden Set -> --kind gbench
│   ├── stress-agentic.toml   # gbench open-loop agentic SLO stress -> --kind gbench
│   └── capability-unsat.toml # gbench deterministic/exec capability suites -> --kind gbench
├── vllm/
│   ├── benchmark_serving.toml # vllm throughput cross-check; no local install
│   ├── cross-card.toml       # declarative vllm bench serve matrix
│   └── agentic-throughput.toml # shared-prefix agent load, prefix cache on, plus two ceilings
├── guidellm/
│   └── thinking-on-sweep.toml # GuideLLM reasoning-on serving sweep (concurrency 1/2/4/8)
│                              # -> --kind guidellm; runner: scripts/run-guidellm-sweep.sh
├── agentic/
│   └── tool-calling.toml     # in-repo runner: harness/agentic/run.py
├── llama-cpp/
│   ├── throughput.toml       # registry-selected gbench serving campaign
│   ├── vllm-fixed-length.toml # fixed-output vLLM chat client cells for llama.cpp
│   └── cross-card.toml       # llama-bench/batched-bench diagnostics + gbench envelope
├── strata/
│   └── throughput.toml       # registry-selected gbench serving throughput
├── mlx/
│   ├── cross-card.toml       # mlx_lm.benchmark diagnostics + gbench envelope
│   ├── vlm-native.toml       # native mlx-vlm gbench serving envelope (MTP off)
│   ├── vlm-native-mtp.toml   # native mlx-vlm gbench serving envelope (MTP on)
│   └── vllm-mlx.toml         # vllm-mlx gbench serving envelope
├── medium-lane/              # medium-lane baseline campaign across two
│   │                         # OpenAI-compatible endpoints; see
│   │                         # medium-lane/README.md
│   ├── throughput.toml       # gbench serving throughput, concurrency 1 and 8
│   ├── coding.toml           # gbench lcb + bigcodebench capability evals
│   ├── math-hard.toml        # lm-eval minerva_math500
│   ├── reasoning.toml        # lm-eval gsm8k
│   └── tool-calling.toml     # in-repo runner: harness/agentic/run.py
├── nvidia/                   # NVIDIA/CUDA campaign; see "NVIDIA hosts" below
│   ├── throughput.toml       # closed/open-loop serving runs; see
│   │                         # docs/nvidia-campaign.md
│   ├── quality.toml          # lm-eval, non-saturated tasks only -> --kind lm-eval
│   ├── gpu-burn.toml         # sustained compute baseline -> --kind gpu-burn
│   ├── nvbandwidth.toml      # GPU copy bandwidth baseline -> --kind nvbandwidth
│   ├── mbw.toml              # host RAM bandwidth baseline -> --kind mbw
│   └── fio.toml              # storage baseline -> --kind fio
├── s1-routing/
│   └── s1-routing.toml       # in-repo runner: harness/s1-routing/run.py
├── coding-replay/
│   └── tasks.json            # in-repo runner: harness/coding-replay/run.py
├── tau2/
│   └── tau2.toml             # upstream `tau2 run` (tau2-bench); one run per domain -> --kind tau2
├── bigcodebench/
│   └── bigcodebench-hard.toml # upstream `bigcodebench` generate + evaluate -> --kind bigcodebench
├── harbor/
│   └── terminal-bench.toml   # upstream `harbor run` (Terminal-Bench 4.1); one job dir per run -> --kind harbor
└── shootout/
    └── candidates.toml       # agent-brain slate: model ids, measured weights,
                              # fit budget, and why each rejection was rejected
```

Two files here break the "(tool, suite) runbook" rule, deliberately:
`coding-replay/tasks.json` is **data read by its runner at run time**, not
documentation — freezing it here is what makes a score reproducible across runs. Each
`coding-replay` task pins a real merged PR (repo, PR number, base commit,
title/body, changed files, and a named repo check) so a replay always starts
from the same base and scores against the same file set; the repo-to-local-
clone-path map a run needs is environment-specific and passed via
`--clone-map-json`, never committed here. `shootout/candidates.toml` is a
slate, not a suite; it records what will be run and what was excluded, so the
next sweep does not re-litigate the same rejections.

## Where the run command lives (single source of truth)

The existing MLX suites use the thin `uvx` wrappers in the serving stack
(`modules/mlx/packages.nix`), **not** a script in this repo:

- `mlx-eval <tasks…>` — lm-eval against the live vllm-mlx server. It owns the
  connection args: `base_url`, `max_length=32768`, `num_concurrent`
  (`MLX_EVAL_CONCURRENT`, **default 1** — the wrapper sets `:-1` because
  production serving is intentionally serial while upstream concurrency is
  qualified; the coding suite raises it explicitly), `--apply_chat_template`.
  Do **not** re-specify those as authoritative here — the `[model_args]` blocks
  below mirror them only so the runbook reads standalone.
- `mlx-bench` / `mlx-bench-raw` — vllm-mlx / raw `mlx_lm.benchmark` throughput.
  **These are not interchangeable, and `mlx-bench` is conditional.** The serving
  stack gates it (and `mlx-bench-engine`) behind `vllm-mlx` being an enabled
  backend, commented there as "preserved for future requalification; absent from
  deployed hosts while the backend is disabled". Where that backend is disabled,
  `mlx-bench` is deliberately not installed — it is not a packaging oversight to
  report.

  The consequence for this repo is structural rather than incidental: the
  running-server throughput path in the RUNBOOK depends on a backend a host may
  have retired, while the load path (`mlx-bench-raw`, trap 4 — server must be
  down) does not. On such a host there is no non-destructive throughput route,
  so a throughput row cannot be produced without either requalifying that
  backend or adding a path that measures the serving engine actually in use.
  Confirm which backend a host runs before planning a throughput suite.
- `mlx-wait` — health-gate the server before a run.

The parameterized campaign TOMLs are inputs for a separate Ansible consumer;
its inventory, endpoint, cache, and power contract is documented in
[`docs/benchmark-campaign-target-inputs.md`](../docs/benchmark-campaign-target-inputs.md).

The repo owns conversion after a supported run: `vllm bench serve` output uses
the existing `--kind vllm` converter; `gbench` `summary.json` output uses
`--kind gbench` (retaining `--kind throughput-probe` for historical shards only); lm-eval
JSON uses `--kind lm-eval`; the `results.json` from `tau2 run` uses `--kind tau2`
([tau2 guide](../docs/tau2.md)); a Harbor job directory from `harbor run` uses
`--kind harbor` ([runbook](harbor/terminal-bench.toml)); and the `*_eval_results.json`
from `bigcodebench.evaluate` uses `--kind bigcodebench`
([runbook](bigcodebench/bigcodebench-hard.toml)). `llama-bench -o json` and
`mlx_lm.benchmark` produce raw stdout diagnostics only; no existing converter
accepts either format. The campaign recipes do not claim those native outputs
as envelope data. The llama.cpp native rows use the source procedure's 512 and
8192 prompt sizes; the 32768-token depth row declares a `requires_capability`
check for `llama-bench -d 32768`. Before that row dispatches, the external
consumer must prove the selected target's `llama-bench` supports `-d` and the
authoritative model/target context window is at least 41088 tokens (32768
depth + 8192 prompt + 128 output); otherwise it marks the row N/A or rejects
it without dispatch. The batched diagnostic is limited to SMALL/MEDIUM models
by the external consumer. See the top-level
[README](../README.md) → "Run + publish a benchmark".

## TOML shape

Keep configs declarative and tool-native. Campaign entries use `[[run]]` tables
with `executable`, `argv`, `dimensions`, `repetitions`, and the symbolic
`artifact_id = "selected_model"`. The consumer supplies the selected registry
artifact, endpoint, repetition number, and output paths. `run_on` is either
`benchmark_target` (native tools and the vLLM client) or `controller` (tools
that require the pinned benchmark checkout). Converter metadata also names its
controller execution location. Argv contains no shell commands. Only runs with
an existing compatible converter declare converter metadata. Raw stdout
diagnostics set `capture_stdout = true` and omit converter metadata; the
consumer captures and fetches them as supplemental files.

## NVIDIA hosts (`configs/nvidia/`)

Runbooks for a vLLM serving host with an NVIDIA GPU: [`nvidia/README.md`](nvidia/README.md).

## Medium-lane baseline (`configs/medium-lane/`)

Runbooks for the medium-lane primary — the baseline a host role points at —
measured on two OpenAI-compatible endpoints, a GPU host and a Mac Studio:
[`medium-lane/README.md`](medium-lane/README.md). Like the NVIDIA runbooks,
these carry the upstream command and the publish step as shell commands with
`$ENV_VAR` placeholders, and they name no hostname, IP, or key. The baseline
is named by **role**, never by model version, so a baseline swap leaves every
file here valid.

## Local vs cloud execution

**Default: local models only** — they share the vllm-mlx backend via llama-swap
and run sequentially (one model resident at a time on the MacBook; the Studio
keeps a resident pair). Cloud comparison models go through the Bifrost gateway
(`http://localhost:30080/v1/chat/completions`) and only belong in a sweep when
`cloud`/`full` is explicitly requested. Always verify model names against the
live catalog first:
`curl -s http://localhost:30080/v1/models | grep -o '"id":"[^"]*"'`.

## Adding a new config

1. Identify which upstream tool covers the measurement.
2. Add a TOML under the matching subdirectory; keep options tool-native — a
   wrapper shim is a signal the wrong tool is being used.
3. Smoke it against one model, confirm the envelope validates against
   `schema.json`, publish the Parquet to the HF dataset.
4. Open a PR adding a row to the README upstream-tools table if new.
