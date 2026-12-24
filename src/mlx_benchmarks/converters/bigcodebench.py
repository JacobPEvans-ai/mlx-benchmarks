"""``bigcodebench.evaluate`` ``*_eval_results.json`` -> envelope v1 converter.

The file maps each task to its attempts, each with a ``status``. Only ``pass``
counts as solved, as upstream counts it: a timeout is a failure. Every task
becomes a ``pass_at_1`` row, so two models can be compared task by task, and one
``pass_rate`` row covers all attempts. Upstream computes no uncertainty, so the
converter adds it to ``campaign_dimensions.quality``.

The file names neither model nor subset, and its ``date`` is the time of scoring
without a zone. The caller declares them: ``--model``, ``--tag subset=hard`` and
``--timestamp``.
"""

from __future__ import annotations

from typing import Any

from mlx_benchmarks.converters.base import ConverterContext, add_score_quality, simple_envelope
from mlx_benchmarks.envelope import Envelope, Result

RESULT_NAME = "bigcodebench"


class BigCodeBenchConverter:
    kind = "bigcodebench"

    def build_envelope(self, raw: dict[str, Any], ctx: ConverterContext) -> Envelope:
        tasks = raw.get("eval") if isinstance(raw, dict) else None
        if not isinstance(tasks, dict) or not tasks:
            raise ValueError("no scored tasks: expected the *_eval_results.json of bigcodebench.evaluate")

        tags = {k: str(v) for k, v in ctx.extra_tags.items()}
        scores: list[tuple[str, float]] = []
        results: list[Result] = []
        for task, attempts in sorted(tasks.items()):
            passes = [float(attempt["status"] == "pass") for attempt in attempts]
            scores += [(task, value) for value in passes]
            results.append(_row("pass_at_1", passes, {**tags, "task": task}))
        results.append(_row("pass_rate", [value for _, value in scores], tags))
        return add_score_quality(simple_envelope(ctx, results), scores)


def _row(metric: str, passes: list[float], tags: dict[str, str]) -> Result:
    return {
        "name": RESULT_NAME,
        "metric": metric,
        "value": sum(passes) / len(passes),
        "unit": "ratio",
        "tags": tags,
    }
