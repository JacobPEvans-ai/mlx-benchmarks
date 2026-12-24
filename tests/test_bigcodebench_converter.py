"""bigcodebench.evaluate ``*_eval_results.json`` -> envelope v1."""

from __future__ import annotations

from typing import Any

import pytest

from mlx_benchmarks.converters import get_converter
from mlx_benchmarks.converters.base import ConverterContext

CTX = ConverterContext(
    suite="coding", model="example/model", git_sha="deadbeef", extra_tags={"subset": "hard"}
)


def test_only_passed_tasks_count(bigcodebench_sample: dict[str, Any]) -> None:
    """A timeout stays in the denominator, and every task keeps its own row."""
    envelope = get_converter("bigcodebench").build_envelope(bigcodebench_sample, CTX)

    assert [(row["metric"], row["tags"], row["value"]) for row in envelope["results"]] == [
        ("pass_at_1", {"subset": "hard", "task": "BigCodeBench/13"}, 1.0),
        ("pass_at_1", {"subset": "hard", "task": "BigCodeBench/15"}, 1.0),
        ("pass_at_1", {"subset": "hard", "task": "BigCodeBench/17"}, 0.0),
        ("pass_at_1", {"subset": "hard", "task": "BigCodeBench/19"}, 0.0),
        ("pass_rate", {"subset": "hard"}, 0.5),
    ]


@pytest.mark.parametrize("raw", [{"pass@1": 0.5, "model": "answers.jsonl"}, {"eval": {}}])
def test_refuses_a_file_without_scored_tasks(raw: dict[str, Any]) -> None:
    """The neighbouring ``*_pass_at_k.json`` holds a score but no tasks."""
    with pytest.raises(ValueError, match="no scored tasks"):
        get_converter("bigcodebench").build_envelope(raw, CTX)
