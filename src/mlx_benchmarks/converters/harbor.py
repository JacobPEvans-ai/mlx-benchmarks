"""Harbor job directory (``harbor run``) -> envelope v1 converter.

One job directory holds one job: ``config.json`` (JobConfig), ``result.json``
(JobResult — Harbor always writes it without the embedded trial results), and
one subdirectory per trial holding that trial's ``config.json`` and
``result.json``. :func:`read_harbor_job` assembles those files into one raw
dict; the converter parses them as plain JSON — Harbor is not a dependency of
this repo.

Aggregation follows Harbor 0.28.0 (harbor-framework/harbor):

- Only trials with a valid reward feed ``mean_reward``. ``reward_valid`` is
  Harbor's own serialized verdict on each trial: false when the verifier
  produced no rewards or a recorded exception's error policy withholds a
  valid reward — container failures, setup and verifier timeouts, and connection
  errors land here. Broken trials are counted (``broken_trials``) and noted
  in ``errors``; they are never silently dropped and never averaged as zero.
- A trial's reward is the mean of its verifier reward values. Terminal-Bench
  verifiers write a single ``reward`` of 1 or 0, so the mean over graded
  trials is the mean reward over trials.
- A trial counts as passed when its reward is within 1e-6 of 1 (the tau2
  converter's tolerance for the same reward convention).

Harbor computes no uncertainty, so the converter adds the sample count, the
standard error and a 95% interval of ``mean_reward`` to
``campaign_dimensions.quality``.

Dataset name and version come from the job config's ``datasets`` entry; agent
name and version from each trial's ``agent_info``. Prompt and completion token
counts are published only when Harbor recorded them (``agent_result`` token
fields, summed across trials the way ``TrialResult.compute_token_cost_totals``
does).
"""

from __future__ import annotations

import datetime
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

from mlx_benchmarks.converters.base import ConverterContext, apply_optional_fields
from mlx_benchmarks.envelope import CampaignDimensions, Envelope, Result, System

RESULT_NAME = "harbor"
# A reward within 1e-6 of 1 counts as a pass (same convention as the tau2
# converter for the same 0/1 reward scale).
_SUCCESS_TOLERANCE = 1e-6


def read_harbor_job(job_dir: Path) -> dict[str, Any]:
    """Read one Harbor job directory into the dict :class:`HarborConverter` consumes.

    Raises :class:`ValueError` when ``job_dir`` is not a job directory (no
    ``config.json`` or ``result.json``) or when any result file is malformed.
    """
    if not job_dir.is_dir():
        raise ValueError(f"{job_dir} is not a Harbor job directory")
    config = _read_json_object(job_dir / "config.json", "Harbor job config")
    result = _read_json_object(job_dir / "result.json", "Harbor job result")

    trials: list[dict[str, Any]] = []
    for child in sorted(job_dir.iterdir()):
        # Harbor keeps its cache of regraded trials in the hidden directory `.sources`.
        if not child.is_dir() or child.name.startswith("."):
            continue
        if not (child / "result.json").is_file():
            raise ValueError(f"Harbor trial directory {child.name} has no result.json")
        trials.append(_read_json_object(child / "result.json", f"Harbor trial result for {child.name}"))

    raw: dict[str, Any] = {"config": config, "result": result, "trials": trials}
    model_name = _config_model_name(config) or _trial_model_name(trials)
    if model_name:
        raw["model_name"] = model_name
    return raw


class HarborConverter:
    kind = "harbor"

    def build_envelope(self, raw: dict[str, Any], ctx: ConverterContext) -> Envelope:
        if not isinstance(raw, dict):
            raise ValueError("harbor results must be a Harbor job directory read by read_harbor_job")
        config = _mapping(raw.get("config"), "harbor job config")
        job_result = _mapping(raw.get("result"), "harbor job result")
        trials = raw.get("trials")
        if not isinstance(trials, list) or not trials:
            raise ValueError("harbor job has no trial results — nothing to publish")

        timestamp = ctx.timestamp_override or _job_timestamp(job_result)
        n_samples = _positive_int(config.get("n_samples"), "n_samples")
        n_concurrent_trials = _positive_int(config.get("n_concurrent_trials"), "n_concurrent_trials")
        dataset, dataset_version = _dataset(config)

        agent_name, agent_version = _agent(trials)

        # (trial, reward) for graded trials; broken trials keep their own count.
        graded: list[tuple[dict[str, Any], float]] = []
        broken: list[dict[str, Any]] = []
        for index, trial in enumerate(trials):
            if not isinstance(trial, dict):
                raise ValueError(f"harbor trial {index} is not a JSON object")
            reward = _graded_reward(trial)
            if reward is None:
                broken.append(trial)
            else:
                graded.append((trial, reward))
        if not graded:
            raise ValueError(
                "harbor job has no trials with a valid reward — mean_reward is undefined — nothing to publish"
            )

        task_names: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for trial, _ in graded:
            task_names[_task_name(trial)].append(trial)
        for trial in broken:
            task_names[_task_name(trial)].append(trial)

        tags = {
            "dataset": dataset,
            "dataset_version": dataset_version,
            "agent": agent_name,
            "agent_version": agent_version,
            "n_samples": str(n_samples),
            "n_concurrent": str(n_concurrent_trials),
        }
        prompt_tokens, completion_tokens = _token_totals(trials)
        if prompt_tokens is not None:
            tags["prompt_tokens"] = str(prompt_tokens)
        if completion_tokens is not None:
            tags["completion_tokens"] = str(completion_tokens)
        tags.update({k: str(v) for k, v in ctx.extra_tags.items()})

        passed = sum(1 for _, reward in graded if _is_pass(reward))
        mean_reward = sum(reward for _, reward in graded) / len(graded)

        results: list[Result] = [
            {
                "name": RESULT_NAME,
                "metric": "mean_reward",
                "value": mean_reward,
                "unit": "ratio",
                "tags": dict(tags),
            },
            {
                "name": RESULT_NAME,
                "metric": "n_tasks",
                "value": float(len(task_names)),
                "unit": "count",
                "tags": dict(tags),
            },
            {
                "name": RESULT_NAME,
                "metric": "trials_per_task",
                "value": float(n_samples),
                "unit": "count",
                "tags": dict(tags),
            },
            {
                "name": RESULT_NAME,
                "metric": "passed_trials",
                "value": float(passed),
                "unit": "count",
                "tags": dict(tags),
            },
            {
                "name": RESULT_NAME,
                "metric": "failed_trials",
                "value": float(len(graded) - passed),
                "unit": "count",
                "tags": dict(tags),
            },
            {
                "name": RESULT_NAME,
                "metric": "broken_trials",
                "value": float(len(broken)),
                "unit": "count",
                "tags": dict(tags),
            },
        ]
        for task_name in sorted(task_names):
            task_trials = task_names[task_name]
            task_tags = {**tags, "task": task_name}
            task_passed = sum(
                1 for trial, reward in graded if _task_name(trial) == task_name and _is_pass(reward)
            )
            duration = _task_duration(task_trials)
            trial_row: Result = {
                "name": RESULT_NAME,
                "metric": "task_trials",
                "value": float(len(task_trials)),
                "unit": "count",
                "tags": dict(task_tags),
            }
            pass_row: Result = {
                "name": RESULT_NAME,
                "metric": "task_passes",
                "value": float(task_passed),
                "unit": "count",
                "tags": dict(task_tags),
            }
            if duration is not None:
                trial_row["duration_seconds"] = duration
                pass_row["duration_seconds"] = duration
            results.extend([trial_row, pass_row])

        errors: list[str] = []
        if broken:
            errors.append(_broken_note(broken))
        for task_name in sorted(task_names):
            if not any(_task_name(trial) == task_name for trial, _ in graded):
                errors.append(f"task {task_name} has no graded trials")

        system: System = ctx.system or {}  # type: ignore[assignment]
        envelope: Envelope = {
            "schema_version": "1",
            "timestamp": timestamp,
            "git_sha": ctx.git_sha,
            "trigger": ctx.trigger,
            "suite": ctx.suite,
            "model": ctx.model,
            "system": system,
            "results": results,
            "errors": errors,
        }
        envelope = apply_optional_fields(envelope, ctx)
        dimensions = cast("CampaignDimensions", dict(envelope.get("campaign_dimensions") or {}))
        # A quality field the caller declared stays as declared.
        dimensions["quality"] = {**_score_quality(graded, mean_reward), **(dimensions.get("quality") or {})}
        envelope["campaign_dimensions"] = dimensions
        return envelope


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        text = path.read_text()
    except OSError as exc:
        raise ValueError(f"{label} {path} could not be read: {exc}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} {path} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} {path} must be a JSON object")
    return value


def _config_model_name(config: dict[str, Any]) -> str | None:
    agents = config.get("agents")
    if isinstance(agents, list):
        for agent in agents:
            if isinstance(agent, dict):
                value = agent.get("model_name")
                if isinstance(value, str) and value:
                    return value
    return None


def _trial_model_name(trials: list[Any]) -> str | None:
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        info = trial.get("agent_info")
        model_info = info.get("model_info") if isinstance(info, dict) else None
        if isinstance(model_info, dict):
            value = model_info.get("name")
            if isinstance(value, str) and value:
                return value
    return None


def _graded_reward(trial: dict[str, Any]) -> float | None:
    """The trial's reward, or ``None`` when Harbor recorded no valid reward.

    ``reward_valid`` is Harbor's own serialized verdict (a computed field on
    TrialResult): false when the verifier produced no rewards or when a
    recorded exception's error policy withholds a valid reward.
    """
    if trial.get("reward_valid") is not True:
        return None
    verifier = trial.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    if not isinstance(rewards, dict) or not rewards:
        return None
    values = [
        value for value in rewards.values() if isinstance(value, int | float) and not isinstance(value, bool)
    ]
    if not values:
        return None
    # Harbor aggregates a single reward key as its value; for verifiers that
    # record several keys the mean of the keys is the per-trial scalar.
    return sum(values) / len(values)


def _score_quality(graded: list[tuple[dict[str, Any], float]], score: float) -> dict[str, Any]:
    """Sample count, standard error and 95% interval of the mean reward.

    Attempts at one task are not independent. The standard error is therefore
    clustered by task (https://arxiv.org/abs/2411.00640), and the Wilson interval
    counts tasks instead of attempts, so repeating a task never narrows it.
    """
    deviations: dict[str, float] = defaultdict(float)
    for trial, reward in graded:
        deviations[_task_name(trial)] += reward - score
    n = len(deviations)
    quality: dict[str, Any] = {"sample_count": len(graded), "score": score}
    if n > 1:  # one task shows no spread between tasks
        quality["standard_error"] = math.hypot(*deviations.values()) / len(graded)
    if all(0 <= reward <= 1 for _, reward in graded):
        z = 1.96
        center = (score + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * math.sqrt(score * (1 - score) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        quality["confidence_interval_low"] = max(center - half, 0.0)
        quality["confidence_interval_high"] = min(center + half, 1.0)
    return quality


def _exception_types(trial: dict[str, Any]) -> list[str]:
    """Exception types the trial recorded, trial-level first then per step."""
    types: list[str] = []
    sources: list[Any] = [trial, *(trial.get("step_results") or [])]
    for source in sources:
        if not isinstance(source, dict):
            continue
        info = source.get("exception_info")
        if isinstance(info, dict):
            value = info.get("exception_type")
            if isinstance(value, str) and value:
                types.append(value)
    return types


def _broken_note(broken: list[dict[str, Any]]) -> str:
    counts = Counter(exception_type for trial in broken for exception_type in _exception_types(trial))
    detail = ", ".join(f"{kind} x{count}" for kind, count in sorted(counts.items()))
    return (
        f"{len(broken)} broken trial(s) excluded from mean_reward (container failure, harness "
        f"setup or verifier timeout, connection error, or no valid verifier reward): {detail or 'no recorded exception'}"
    )


def _task_name(trial: dict[str, Any]) -> str:
    value = trial.get("task_name")
    if not isinstance(value, str) or not value:
        raise ValueError("harbor trial has no task_name")
    return value


def _task_duration(task_trials: list[dict[str, Any]]) -> float | None:
    """Sum of the task's trial durations; ``None`` when no trial has both timestamps."""
    total: float | None = None
    for trial in task_trials:
        started = _optional_timestamp(trial.get("started_at"))
        finished = _optional_timestamp(trial.get("finished_at"))
        if started is None or finished is None:
            continue
        duration = max((finished - started).total_seconds(), 0.0)
        total = duration if total is None else total + duration
    return total


def _token_totals(trials: list[Any]) -> tuple[int | None, int | None]:
    """Sum (prompt, completion) tokens across trials, mirroring TrialResult.

    ``compute_token_cost_totals`` takes the trial's ``agent_result`` when
    present and the per-step contexts otherwise; ``n_input_tokens`` includes
    cached tokens.
    """
    totals: dict[str, int] = {}
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        agent_result = trial.get("agent_result")
        if isinstance(agent_result, dict):
            contexts: list[Any] = [agent_result]
        else:
            contexts = [
                step["agent_result"]
                for step in trial.get("step_results") or []
                if isinstance(step, dict) and isinstance(step.get("agent_result"), dict)
            ]
        for context in contexts:
            for key in ("n_input_tokens", "n_output_tokens"):
                value = context.get(key)
                if isinstance(value, bool) or not isinstance(value, int):
                    continue
                totals[key] = totals.get(key, 0) + value
    return totals.get("n_input_tokens"), totals.get("n_output_tokens")


def _dataset(config: dict[str, Any]) -> tuple[str, str]:
    datasets = config.get("datasets")
    if isinstance(datasets, list):
        for entry in datasets:
            if isinstance(entry, dict):
                name = entry.get("name")
                if isinstance(name, str) and name:
                    version = entry.get("version") or entry.get("ref")
                    return name, str(version) if version else "unstated"
    raise ValueError("harbor job config has no named dataset")


def _agent(trials: list[Any]) -> tuple[str, str]:
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        info = trial.get("agent_info")
        if isinstance(info, dict):
            name = info.get("name")
            if isinstance(name, str) and name:
                version = info.get("version")
                return name, version if isinstance(version, str) and version else "unstated"
    raise ValueError("harbor trials record no agent_info name")


def _job_timestamp(job_result: dict[str, Any]) -> str:
    value = job_result.get("started_at")
    if not isinstance(value, str) or not value:
        raise ValueError("harbor job result has no started_at timestamp")
    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"harbor job result started_at is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError("harbor job result started_at has no UTC offset; Harbor records UTC")
    return parsed.astimezone(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _optional_timestamp(value: Any) -> datetime.datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"harbor trial timestamp is not ISO-8601: {value!r}") from exc


def _is_pass(reward: float) -> bool:
    return (1 - _SUCCESS_TOLERANCE) <= reward <= (1 + _SUCCESS_TOLERANCE)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"harbor job config {label} must be a positive integer")
    return value


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value
