# confkit

`confkit` is the configuration component of a small command line tool. Run it as
`python -m confkit show [flags]` to print the final settings as JSON.

## Public API

- `confkit.settings.SETTING_NAMES` — tuple of setting names.
- `confkit.settings.DEFAULTS` — mapping of default values.
- `confkit.settings.ENV_NAMES` — mapping from setting names to environment variable names.
- `confkit.settings.validate_value(name, value)` — validates and coerces one value, raising `ValueError` for a
  bad value.
- `confkit.settings.parse_env_value(name, raw)` — parses one environment variable string into a setting value.
- `confkit.sources.ConfigError` — configuration error carrying setting, source, bad value, and optional
  closest key.
- `confkit.sources.resolve_settings(config_flag=None, verbose_flag=None, env=None)` — resolves the final
  settings from defaults, TOML file, environment variables, and flags.
- `confkit.cli.render(settings, origin=False)` — renders settings as JSON; `origin=True` renders value and
  source per setting.
- `confkit.cli.main(argv=None)` — command line entry point returning the exit code.

## Flags

- `--config PATH` — select the TOML file.
- `--verbose` / `--no-verbose` — set verbose to true or false.
- `--origin` — include the source of each setting in the output.

## Development tests

The package includes simple tests under `tests/`; run them with `python -m pytest tests` from the package
directory.
