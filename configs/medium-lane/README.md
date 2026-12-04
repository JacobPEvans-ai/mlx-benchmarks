# Medium-lane baseline runbooks (`configs/medium-lane/`)

Runbooks for the **medium-lane primary** — the baseline a host role points at.
Baseline selection follows the role map
([homelab-contracts `model-roles.json`](https://github.com/jpe-ansible/homelab-contracts/blob/main/ansible/roles/llm_roles/files/model-roles.json)),
so this directory names the **role**, never a model version: swapping the
baseline leaves every file here valid, because the served model arrives at run
time as `$MODEL` ([`docs/model-currency.md`](../../docs/model-currency.md)).

These are the five suites a "fully benchmarked" row needs
([`docs/RUNBOOK.md`](../../docs/RUNBOOK.md)), run against **two
OpenAI-compatible endpoints**:

| Endpoint | Base-URL variable | Serving stack | Declared server facts |
| --- | --- | --- | --- |
| GPU (llama.cpp on an RTX PRO 6000) | `$GPU_BASE_URL` | `llama.cpp` | parallel slots, MTP draft depth |
| Studio (oMLX on a Mac Studio M4 Max 128 GB) | `$STUDIO_BASE_URL` | `omlx` | in-flight cap 4 |

Both variables carry the endpoint's `/v1` root — the same shape
`../llama-cpp/throughput.toml` and `../mlx/cross-card.toml` hand to
`--remote-endpoint`. **No hostname, IP, port, or key is committed here.**

## Suites

| Suite | File | Upstream tool | `--kind` / `--suite` |
| --- | --- | --- | --- |
| Throughput | [`throughput.toml`](throughput.toml) | `gbench` | `gbench` / `throughput` |
| Coding | [`coding.toml`](coding.toml) | `gbench` | `gbench` / `coding` |
| Math | [`math-hard.toml`](math-hard.toml) | `lm_eval` | `lm-eval` / `math-hard` |
| Reasoning | [`reasoning.toml`](reasoning.toml) | `lm_eval` | `lm-eval` / `reasoning` |
| Agentic | [`tool-calling.toml`](tool-calling.toml) | `harness/agentic/run.py` | `agentic` / `tool-calling` |

Every suite runs **both** thinking tracks where the suite has them
([trap 5](../../docs/benchmark-traps.md#trap-5-both-thinking-tracks)) and a
**consecutive pair** per cell ([verdict policy](../../docs/verdict-policy.md),
Gate 2): REP 1 and REP 2 are back-to-back, and a pair that diverges past the
threshold is discarded, not averaged.

## Environment

Export before running. The GPU half also needs the `MLX_BENCH_GPU_*` system
block from [`../nvidia/README.md`](../nvidia/README.md) — export it on the GPU
host and publish from there, so `os` / `chip` / `memory_gb` describe the card
that ran the benchmark.

```sh
# Model identity. $MODEL is the id the endpoint advertises; $MODEL_ID is the
# registry id the tokenizer is resolved from. They differ when the endpoint
# serves the artifact under an alias.
export MODEL="<served model id>"
export MODEL_ID="<registry model id>"
export MODEL_SLUG="<short slug for run-output paths>"

# Endpoints: the /v1 root of each OpenAI-compatible server.
export GPU_BASE_URL="<gpu endpoint>/v1"
export STUDIO_BASE_URL="<studio endpoint>/v1"

# API key: the NAME of the variable that holds it. The value never appears in
# a command line (--api-key-env takes the name).
export OPENAI_API_KEY="<key>"

# Run shape.
export ENV_CLASS="isolated"     # or under-load
export NUM_CONCURRENT="4"       # client concurrency; never above the endpoint cap
export CONTEXT_LEN="32768"      # the server's configured window, not the prompt length
export PROMPT_TOKENS="8192"     # prompt length of the throughput cells
export MAX_GEN_TOKENS="1024"    # generation cap for the lm-eval suites
export MAX_OUTPUT_TOKENS="16384" # generation cap for the gbench evals
```

Server settings are **declared at publish, never probed**: the MTP arm, the
draft depth, the slot count and the served window are tags on the row, the
same way the NVIDIA campaign declares `prefix_caching=disabled`.

```sh
export MTP="on"                 # or off
export DRAFT_DEPTH="2"          # MTP draft depth in tokens
export PARALLEL_SLOTS="16"      # the endpoint's parallel-slot count
```

| Variable | Meaning |
| --- | --- |
| `$MODEL` | Model id as advertised by the endpoint (`--serving-model`). |
| `$MODEL_ID` | Registry id of the served artifact; the tokenizer source for `gbench`. |
| `$MODEL_SLUG` | Short slug used in `run-output/` paths. |
| `$GPU_BASE_URL` | GPU endpoint `/v1` root. |
| `$STUDIO_BASE_URL` | Studio endpoint `/v1` root. |
| `$OPENAI_API_KEY` | Name of the variable holding the key. |
| `$ENV_CLASS` | `isolated` or `under-load` — a final verdict needs both. |
| `$NUM_CONCURRENT` | Client concurrency. Cap it at the endpoint's in-flight limit or lm-eval dies on a 429 burst ([trap 11](../../docs/benchmark-traps.md#trap-11-concurrency-cascade-masquerades-as-a-serving-failure)). |
| `$CONTEXT_LEN` | The server's configured window, in tokens. Tagged as `context_len`; never the prompt length. |
| `$PROMPT_TOKENS` | Prompt length of the throughput cells. Must fit `$CONTEXT_LEN`. |
| `$CARD_SAMPLING` | Model-card sampling, passed to lm-eval's `gen_kwargs`. |
| `$TEMPERATURE` / `$TOP_P` / `$TOP_K` / `$MIN_P` | The same sampling, one key per variable, so a publish can tag each one. |
| `$MAX_GEN_TOKENS` | Generation cap for the lm-eval suites. |
| `$MAX_OUTPUT_TOKENS` | Generation cap for the `gbench` evals. |
| `$MTP` | MTP arm in force for the run: `on` or `off`. Declared, not probed. |
| `$DRAFT_DEPTH` | MTP draft depth in tokens. |
| `$PARALLEL_SLOTS` | The endpoint's parallel-slot count. |
| `$GPU_MODEL_REVISION` / `$STUDIO_MODEL_REVISION` | 40-hex Hub revision of the artifact each endpoint serves. They differ: the two endpoints serve different builds of the same role. |
| `$GPU_ENGINE_VERSION` / `$GPU_ENGINE_BUILD` | llama.cpp release and its build tag. |
| `$STUDIO_ENGINE_VERSION` | oMLX release. |

Server settings are **declared at publish, never probed**: MTP arm, draft
depth, slot count and the served window are tags on the row, the same way the
NVIDIA campaign declares `prefix_caching=disabled`.

## Sampling parity

The role occupant's model card carries its own sampling recipe; it is the
parity target for every suite here ([trap 6](../../docs/benchmark-traps.md#trap-6-sampling-parity)).
Re-read the card of whatever model currently fills the role and export its
values:

```sh
export TEMPERATURE="1.0"
export TOP_P="0.95"
export TOP_K="20"
export MIN_P="0.0"
export CARD_SAMPLING="temperature=$TEMPERATURE,top_p=$TOP_P,top_k=$TOP_K,min_p=$MIN_P"
```

lm-eval suites pass it through `--gen_kwargs`; the agentic runner takes
`--temperature` and has no top-p/top-k switch, so those two keys come from
the serving stack's default sampling parameters. If an endpoint rejects a key,
drop it from `$CARD_SAMPLING` and record the deviation — a silent mismatch
between the bench and the live serving config is the failure this prevents.

## Dry-run entry

Every publish command in this directory is dry-run first: add `--dry-run`,
review the planned envelope, then drop the flag for the real publish. The
ambient `HF_TOKEN` is **read-only** and the real publish needs the write token
([trap 9](../../docs/benchmark-traps.md#trap-9-publish-token)); a dry run
validates the envelope but never calls the Hub, so it cannot catch a
read-only token.

```sh
# 1. Dry run: validate + plan, no upload.
mlx-bench-publish run-output/gbench_<slug>_gpu_c8_r1/summary.json \
  --kind gbench --suite throughput --model "$MODEL" \
  --env-class "$ENV_CLASS" --concurrency 8 \
  --serving-stack llama.cpp --serving-model "$MODEL" \
  --published-metadata run-output/published-metadata.json --dry-run

# 2. Real publish: write token, same command without --dry-run.
HF_TOKEN="$HF_WRITE_TOKEN" \
  mlx-bench-publish run-output/gbench_<slug>_gpu_c8_r1/summary.json \
  --kind gbench --suite throughput --model "$MODEL" \
  --env-class "$ENV_CLASS" --concurrency 8 \
  --serving-stack llama.cpp --serving-model "$MODEL" \
  --published-metadata run-output/published-metadata.json
```

Publish **both** halves of a pair, then judge them together: a pair that
diverges past the threshold is discarded and re-run, never averaged.

## Traps this campaign inherits

- **Throughput: the server stays up.** These cells measure a running
  OpenAI-compatible endpoint. `mlx-bench` is the *load* path and it loads the
  model itself — the server must be down for it
  ([trap 4](../../docs/benchmark-traps.md#trap-4-mlx-bench-loads-directly)).
- **Coding executes model-generated code.** Read
  [`../../SECURITY.md`](../../SECURITY.md) before running `coding.toml` outside
  a sandbox.
- **Coding: prefer the gbench evals.** Plain lm-eval `humaneval`/`mbpp` score
  ~0 on chat-served models because the extractor grabs the echoed prompt
  ([trap 1](../../docs/benchmark-traps.md#trap-1-plain-coding-extractors-misfire-on-chat-output)).
- **Math: read `math_verify`**, not `exact_match`
  ([trap 2](../../docs/benchmark-traps.md#trap-2-read-math_verify)).
- **lm-eval needs `--tasks a,b`.** A positional task name selects zero tasks
  and the run reports success with no data
  ([trap 3](../../docs/benchmark-traps.md#trap-3-lm-eval-tasks-flag)).
- **One actor per host.** Never restart serving or edit the serving config
  while a bench is in flight
  ([trap 10](../../docs/benchmark-traps.md#trap-10-run-hygiene)).
- **Warm before measuring.** A cold first request folds the load cost into the
  first row ([trap 12](../../docs/benchmark-traps.md#trap-12-cold-start-folds-into-row-1--warm-before-measuring)).
- **Tool-call parser.** The serving stack's tool-call parser must match the
  served family's chat-template surface; the map in
  [`../../docs/benchmark-traps.md`](../../docs/benchmark-traps.md#parser-map)
  covers the families measured so far. Smoke one agentic cell before the pair
  and confirm the calls are parsed, not echoed.
