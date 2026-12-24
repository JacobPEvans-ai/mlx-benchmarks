# Repair how confkit resolves its settings

The `confkit` package in `/app/confkit` powers `python -m confkit show [flags]`, which prints the final
settings as JSON. Please repair it so it behaves exactly as follows.

Settings and defaults:

- `host`: string; default `"example.com"`.
- `port`: integer from 1 to 65535; default `8080`.
- `timeout`: float greater than 0; default `30.0`.
- `tags`: list of strings; default `[]`.
- `verbose`: boolean; default `false`.
- `retry.max`: integer from 0 upward, stored as a nested table `retry` in TOML and nested under `retry` in
  `show` output; default `3`.

Sources and precedence:

- From weakest to strongest: defaults, TOML file, environment variables, flags.
- Environment variables are named `CONFKIT_HOST`, `CONFKIT_PORT`, `CONFKIT_TIMEOUT`, `CONFKIT_TAGS`,
  `CONFKIT_VERBOSE`, and `CONFKIT_RETRY__MAX`; two underscores in a variable name mean a nested table.
- Tags from the environment are split on commas with surrounding whitespace trimmed. An empty `CONFKIT_TAGS`
  means an empty list (it counts as set and overrides weaker sources). An empty value of every other
  environment variable counts as not set.
- Booleans accept `1`, `true`, `yes`, `on` for true and `0`, `false`, `no`, `off` for false, in any case; any
  other token is an error.
- Flags `--verbose` and `--no-verbose` set verbose to true and false respectively. If neither flag is given,
  verbose must not be overridden by a flag; weaker sources stay in effect.

TOML file resolution:

- The TOML file comes from `--config PATH` first, then from `CONFKIT_CONFIG`, then from `./confkit.toml` in
  the current working directory.
- A named file (from `--config` or `CONFKIT_CONFIG`) that is missing is an error. A missing `./confkit.toml`
  is not an error; it simply contributes nothing.
- An empty `CONFKIT_CONFIG` counts as not set.
- Unknown keys in the TOML file are an error naming the unknown key and the closest known setting name (by
  edit similarity over `host`, `port`, `timeout`, `tags`, `verbose`, `retry.max`). Nested keys are flattened
  with dots, so an unknown key under `[retry]` is named `retry.<key>`.

Output:

- `show` prints a JSON object with `host`, `port`, `timeout`, `tags`, `verbose`, and `retry` containing `max`.
- `show --origin` prints a JSON object mapping each setting name (`host`, `port`, `timeout`, `tags`,
  `verbose`, `retry.max`) to `{"value": ..., "source": ...}`, where `source` is one of `defaults`, `toml`,
  `environment`, or `flag`.

Errors:

- Every configuration error exits with code 2 and prints exactly one line to stderr with no traceback, in the
  form `confkit: <setting> from <source>: bad value <value>`, where `<source>` is one of `toml`,
  `environment`, or `flag`.
- For an unknown TOML key `<key>`, the line is
  `confkit: <key> from toml: bad value <key> (closest known key: <closest>)`.
- For a missing named config file, the setting is `config`, the source is `flag` for `--config` or
  `environment` for `CONFKIT_CONFIG`, and the bad value is the missing path.
- Invalid values from environment variables and TOML use the original value as `<value>`.
