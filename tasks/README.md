# Agent tasks

Small, realistic jobs for a coding agent in the native task format of
[Harbor](https://harborframework.com/docs). One directory per area, one
directory per task. Harbor runs them; this repository adds no runner.

## Rules for a task

- The instruction states every behaviour the grader checks and nothing about the
  grader.
- The grader runs in its own container and tests behaviour, never source text.
  The reward is 1 only when every test passes.
- The reference solution earns reward 1 and an idle agent earns 0. The
  `Task Check` job proves both on every change.
- Base images are pinned by digest and packages by exact version. The grader
  installs nothing at run time.
- All data is invented. Host names come from `example.com`, addresses from the
  documentation ranges.

## Installation

Install [uv](https://docs.astral.sh/uv/) and a container runtime: Docker, or
Apple's `container` on Apple silicon. `uvx` fetches Harbor on the first run.

## Usage

```sh
uvx --from harbor==0.28.0 harbor run --path tasks/python \
  --agent mini-swe-agent --model <provider>/<model>
```

On Apple silicon add `--env apple-container`. Publish the results with
`mlx-bench-publish --kind harbor` as the [runbook](../docs/RUNBOOK.md)
describes.
