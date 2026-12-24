# fetchkit

A small HTTP client library built on `urllib` from the Python standard library.

## Public API

`fetchkit` exports `RetryPolicy`, `Client` and `Response`.

### `RetryPolicy`

A dataclass with these fields and defaults:

- `max_attempts: int = 4`
- `base_delay: float = 0.5`
- `cap: float = 8.0`
- `max_retry_after: float = 60.0`

### `Client`

```python
Client(policy=None, sleep=time.sleep, now=time.time, random=random)
```

`policy` defaults to `RetryPolicy()`. `sleep`, `now` and `random` are optional injection points used instead of the real clock, sleep function and random module.

```python
client.request(method, url, data=None, headers=None, idempotency_key=None)
```

`method` is the HTTP method (for example `"GET"`, `"POST"` or `"PATCH"`). `url` is the target URL. `data` may be `bytes`, `str` or `None`. `headers` is an optional mapping of request headers. `idempotency_key` is an optional string sent as the `Idempotency-Key` header. The method returns a `Response`, or raises the final connection error when no response was received.

### `Response`

A dataclass with these fields:

- `status_code: int`
- `headers: dict[str, str]`
- `body: bytes`

## Modules

- `fetchkit/policy.py` defines `RetryPolicy`.
- `fetchkit/client.py` defines `Client`.
- `fetchkit/response.py` defines `Response`.
- `fetchkit/__init__.py` re-exports the public names.
