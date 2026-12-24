# logmerge

Merge sorted JSON-lines log files into one file.

## Command line

```text
python -m logmerge OUTPUT INPUT...
```

`OUTPUT` is the destination file and `INPUT...` are the input files.

## Public API

- `logmerge.cli.main(argv)` runs the command with arguments after the program name and returns the exit code.
- `logmerge.merge_files(output_path, input_paths)` performs the merge and returns the exit code.

Each JSON-lines event has a `ts` timestamp string and an `event_id` string. Lines that cannot be parsed or
lack those fields are written to `OUTPUT.rejected`.
