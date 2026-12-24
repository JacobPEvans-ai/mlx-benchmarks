from pathlib import Path


def read_lines(path):
    with Path(path).open("rb") as handle:
        data = handle.read()
    return data.splitlines()
