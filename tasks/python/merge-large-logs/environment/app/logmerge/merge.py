import json
import random
from pathlib import Path

from .reader import read_lines


def merge_files(output_path, input_paths):
    events = []
    rejected = []

    for path in input_paths:
        for raw in read_lines(path):
            try:
                text = raw.decode("utf-8")
                event = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError):
                rejected.append(raw)
                continue
            if not isinstance(event, dict) or "ts" not in event or "event_id" not in event:
                rejected.append(raw)
                continue
            events.append(event)

    events.sort(key=lambda item: str(item["ts"]))

    rng = random.Random(12345)
    start = 0
    while start < len(events):
        end = start
        key = str(events[start]["ts"])
        while end < len(events) and str(events[end]["ts"]) == key:
            end += 1
        group = events[start:end]
        rng.shuffle(group)
        events[start:end] = group
        start = end

    with Path(output_path).open("wb") as out:
        for event in events:
            line = json.dumps(event, separators=(",", ":")).encode("utf-8")
            out.write(line + b"\n")

    if rejected:
        with Path(output_path + ".rejected").open("wb") as out:
            for raw in rejected:
                out.write(raw + b"\n")
        return 3
    return 0
