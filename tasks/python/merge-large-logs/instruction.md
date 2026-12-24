# Repair logmerge for large logs

Please repair the `logmerge` package in `/app` so that it behaves correctly on large sorted JSON-lines logs.

The command is:

```text
python -m logmerge OUTPUT INPUT...
```

`OUTPUT` is the first argument; the remaining arguments are input files. The package exposes
`logmerge.merge_files(output_path, input_paths)` and `logmerge.cli.main(argv)`.

Required behaviour:

- Every input is sorted by its `ts` field, which is an ISO 8601 timestamp with an offset; offsets differ
  between files. The output must be sorted by the real point in time, not by timestamp text.
- Events with the same point in time keep the order of the inputs on the command line, and then their order in
  the file.
- The field `event_id` is unique in the output: only the first event in output order is written. Duplicates
  lie at most 300 seconds apart, and the tool must use that 300-second window to bound its memory.
- Each output line is the original input line, byte for byte, with exactly one newline added.
- An input whose name ends in `.gz` is read as gzip.
- A line that is not valid JSON, or lacks `ts` or `event_id`, goes unchanged to `OUTPUT.rejected`, with one
  newline added. Rejected lines appear in command-line input order and then file line order. In that case the
  exit code is 3 instead of 0.
- If any valid event in an input is not sorted by real point in time, the tool stops with exit code 4 and
  leaves no `OUTPUT` or `OUTPUT.rejected` file behind. Rejected lines do not count in the sortedness check.
- On success with no rejected lines the exit code is 0.
- The peak memory of the process must stay below 80 MB for inputs of any size, including inputs that are at
  least 150 MB together.
