"""Harbor job directory -> envelope v1 converter tests.

The fixture (``tests/fixtures/harbor_job/``) is a two-task Terminal-Bench 4.1
job run with Harbor 0.28.0's oracle agent: ``terminal-bench/interleaved-
vigenere`` passes (reward 1.0) and ``terminal-bench/html-js-filter`` fails
(reward 0.0). This runtime has no Docker, so instead of executing Harbor
containers the fixture was built by serializing Harbor 0.28.0's own result
models (``JobConfig``, ``JobResult``, ``TrialConfig``, ``TrialResult``) exactly
as ``harbor run`` writes them; the pull request records this. The task digests
come from the v4.1.0 dataset manifest in harbor-framework/terminal-bench.

Each test below proves one behaviour no other test covers: the mixed result
record, per-task detail rows, broken trials, missing or malformed result
files, conditional token publication, the all-broken refusal, and the CLI
registration/round trip.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from mlx_benchmarks.cli import build_parser, main
from mlx_benchmarks.converters import get_converter
from mlx_benchmarks.converters.base import ConverterContext
from mlx_benchmarks.converters.harbor import HarborConverter, read_harbor_job
from mlx_benchmarks.envelope import Envelope, validate_envelope

FIXTURE = Path(__file__).parent / "fixtures" / "harbor_job"
MODEL = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit"
PASSING_TASK = "terminal-bench/interleaved-vigenere"
FAILING_TASK = "terminal-bench/html-js-filter"


def _ctx(**overrides: object) -> ConverterContext:
    defaults: dict = {
        "suite": "agentic",
        "model": MODEL,
        "git_sha": "deadbeef",
        "system": {"os": "macOS", "chip": "Apple M4", "memory_gb": 64},
    }
    defaults.update(overrides)
    return ConverterContext(**defaults)


def _one(envelope: Envelope, metric: str, **tags: str) -> dict[str, Any]:
    matches = [
        result
        for result in envelope["results"]
        if result["metric"] == metric and all(result["tags"].get(key) == value for key, value in tags.items())
    ]
    assert len(matches) == 1, f"expected one {metric} row for {tags}, found {len(matches)}"
    return matches[0]


@pytest.fixture
def harbor_raw() -> dict[str, Any]:
    return read_harbor_job(FIXTURE)


def test_mixed_results_report_mean_and_counts(harbor_raw: dict[str, Any]) -> None:
    envelope = HarborConverter().build_envelope(harbor_raw, _ctx())
    validate_envelope(envelope)

    assert envelope["schema_version"] == "1"
    assert envelope["suite"] == "agentic"
    assert envelope["model"] == MODEL
    assert envelope["timestamp"] == "2026-12-22T14:00:00Z"
    assert envelope["errors"] == []

    mean = _one(envelope, "mean_reward")
    assert mean["value"] == pytest.approx(0.5)
    assert mean["unit"] == "ratio"
    assert _one(envelope, "n_tasks")["value"] == 2.0
    assert _one(envelope, "trials_per_task")["value"] == 1.0
    assert _one(envelope, "passed_trials")["value"] == 1.0
    assert _one(envelope, "failed_trials")["value"] == 1.0
    assert _one(envelope, "broken_trials")["value"] == 0.0

    tags = mean["tags"]
    assert tags["dataset"] == "terminal-bench/terminal-bench"
    assert tags["dataset_version"] == "4.1.0"
    assert tags["agent"] == "oracle"
    assert tags["agent_version"] == "1.0.0"
    assert tags["n_samples"] == "1"
    assert tags["n_concurrent"] == "2"


def test_per_task_rows_carry_name_trials_passes_and_duration(harbor_raw: dict[str, Any]) -> None:
    envelope = HarborConverter().build_envelope(harbor_raw, _ctx())

    passing_trials = _one(envelope, "task_trials", task=PASSING_TASK)
    assert passing_trials["value"] == 1.0
    assert passing_trials["duration_seconds"] == pytest.approx(750.0)
    passing_passes = _one(envelope, "task_passes", task=PASSING_TASK)
    assert passing_passes["value"] == 1.0
    assert passing_passes["duration_seconds"] == pytest.approx(750.0)

    failing_passes = _one(envelope, "task_passes", task=FAILING_TASK)
    assert failing_passes["value"] == 0.0
    assert failing_passes["duration_seconds"] == pytest.approx(580.0)


def test_broken_trial_is_counted_and_excluded_from_the_mean(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    shutil.copytree(FIXTURE, job_dir)
    trial_dir = job_dir / "html-js-filter__q7rt4wn"
    result = json.loads((trial_dir / "result.json").read_text())
    result["reward_valid"] = False
    result["verifier_result"] = {"rewards": None}
    result["exception_info"] = {
        "exception_type": "SandboxBuildFailedError",
        "exception_message": "sandbox build failed",
        "exception_traceback": "Traceback (most recent call last): ...",
        "occurred_at": "2026-12-22T14:02:00Z",
        "policy": {"should_retry": True, "should_grade": False, "has_valid_reward": False},
    }
    (trial_dir / "result.json").write_text(json.dumps(result, indent=4))

    envelope = HarborConverter().build_envelope(read_harbor_job(job_dir), _ctx())
    validate_envelope(envelope)

    # The broken trial leaves the mean: only the graded pass trial remains.
    assert _one(envelope, "mean_reward")["value"] == pytest.approx(1.0)
    assert _one(envelope, "broken_trials")["value"] == 1.0
    assert _one(envelope, "passed_trials")["value"] == 1.0
    assert _one(envelope, "failed_trials")["value"] == 0.0
    # Two notes: the broken trial itself, and the task losing its only trial.
    assert len(envelope["errors"]) == 2
    assert "SandboxBuildFailedError x1" in envelope["errors"][0]
    assert envelope["errors"][1] == "task terminal-bench/html-js-filter has no graded trials"
    # The broken task keeps its per-task rows.
    assert _one(envelope, "task_trials", task=FAILING_TASK)["value"] == 1.0
    assert _one(envelope, "task_passes", task=FAILING_TASK)["value"] == 0.0


def test_interval_counts_tasks_not_attempts(harbor_raw: dict[str, Any]) -> None:
    harbor_raw["trials"] *= 2  # a second attempt at each task, with the same outcome

    envelope = HarborConverter().build_envelope(harbor_raw, _ctx())
    validate_envelope(envelope)

    # 1 of 2 tasks solved: four attempts give the interval of two tasks.
    assert envelope["campaign_dimensions"]["quality"] == pytest.approx(
        {
            "sample_count": 4,
            "score": 0.5,
            "standard_error": 0.353553,
            "confidence_interval_low": 0.094529,
            "confidence_interval_high": 0.905471,
        },
        abs=1e-5,
    )


def test_extra_tags_reach_every_row(harbor_raw: dict[str, Any]) -> None:
    envelope = HarborConverter().build_envelope(harbor_raw, _ctx(extra_tags={"mtp": "on"}))

    assert {result["tags"].get("mtp") for result in envelope["results"]} == {"on"}


def test_hidden_cache_directory_is_not_a_trial(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    shutil.copytree(FIXTURE, job_dir)
    (job_dir / ".sources").mkdir()

    assert len(read_harbor_job(job_dir)["trials"]) == 2


def test_missing_or_malformed_result_files_raise_clear_errors(tmp_path: Path) -> None:
    missing_result = tmp_path / "missing-result"
    shutil.copytree(FIXTURE, missing_result)
    (missing_result / "result.json").unlink()
    with pytest.raises(ValueError, match=r"result\.json could not be read"):
        read_harbor_job(missing_result)

    missing_config = tmp_path / "missing-config"
    shutil.copytree(FIXTURE, missing_config)
    (missing_config / "config.json").unlink()
    with pytest.raises(ValueError, match=r"config\.json could not be read"):
        read_harbor_job(missing_config)

    malformed = tmp_path / "malformed"
    shutil.copytree(FIXTURE, malformed)
    (malformed / "interleaved-vigenere__hv9k2mp" / "result.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_harbor_job(malformed)

    empty_trial_dir = tmp_path / "empty-trial-dir"
    shutil.copytree(FIXTURE, empty_trial_dir)
    (empty_trial_dir / "stray-dir").mkdir()
    with pytest.raises(ValueError, match=r"has no result\.json"):
        read_harbor_job(empty_trial_dir)

    with pytest.raises(ValueError, match="not a Harbor job directory"):
        read_harbor_job(tmp_path / "no-such-job")


def test_token_counts_are_published_only_when_harbor_recorded_them(harbor_raw: dict[str, Any]) -> None:
    # The fixture's oracle trials record an empty AgentContext, so no token tags.
    base = HarborConverter().build_envelope(harbor_raw, _ctx())
    assert "prompt_tokens" not in _one(base, "mean_reward")["tags"]
    assert "completion_tokens" not in _one(base, "mean_reward")["tags"]

    raw = copy.deepcopy(harbor_raw)
    for trial in raw["trials"]:
        trial["agent_result"]["n_input_tokens"] = 1000
        trial["agent_result"]["n_output_tokens"] = 250
    envelope = HarborConverter().build_envelope(raw, _ctx())
    validate_envelope(envelope)

    tags = _one(envelope, "mean_reward")["tags"]
    assert tags["prompt_tokens"] == "2000"
    assert tags["completion_tokens"] == "500"


def test_job_with_only_broken_trials_is_refused(harbor_raw: dict[str, Any]) -> None:
    raw = copy.deepcopy(harbor_raw)
    for trial in raw["trials"]:
        trial["reward_valid"] = False

    with pytest.raises(ValueError, match="nothing to publish"):
        HarborConverter().build_envelope(raw, _ctx())


def test_cli_accepts_harbor_kind_and_writes_a_valid_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mlx_benchmarks.cli.detect_system",
        lambda: {"os": "macOS", "chip": "Apple M4", "memory_gb": 64},
    )
    output_dir = tmp_path / "out"

    exit_code = main(
        [
            str(FIXTURE),
            "--kind",
            "harbor",
            "--suite",
            "agentic",
            "--git-sha",
            "deadbeef",
            "--timestamp",
            "2026-12-24T00:00:00Z",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    (written,) = output_dir.glob("run-*.json")
    envelope = json.loads(written.read_text())
    validate_envelope(envelope)
    assert envelope["suite"] == "agentic"
    # No --model passed: the job config's agents[0].model_name supplies it.
    assert envelope["model"] == MODEL


def test_harbor_is_a_registered_cli_kind() -> None:
    kind_action = next(action for action in build_parser()._actions if action.dest == "kind")
    assert "harbor" in (kind_action.choices or ())
    assert isinstance(get_converter("harbor"), HarborConverter)
