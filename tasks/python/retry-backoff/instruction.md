# Fix the retry behaviour of fetchkit

We need fetchkit's retry behaviour fixed in `/app/fetchkit`. Keep the public names, signatures, fields and
defaults documented in `/app/README.md`: `RetryPolicy` (`max_attempts=4`, `base_delay=0.5`, `cap=8.0`,
`max_retry_after=60.0`), `Client` and `Response`.

The retry logic should behave as follows:

- Retry only connection errors (`urllib.error.URLError` and `http.client.RemoteDisconnected`) and responses
  with status `429` or status from `500` to `599` inclusive. Do not retry other statuses such as `400`, `404`
  or `499`.
- `max_attempts` is the total number of attempts, numbered starting at `0`. Before retry number `attempt + 1`,
  wait `min(cap, base_delay * 2 ** attempt)` seconds multiplied by a random factor between `0.5` and `1.0`,
  drawn from the injected random object via `uniform(0.5, 1.0)`.
- On a `429` or `503` response with a `Retry-After` header, that header replaces the normal wait. Both forms
  count: a numeric number of seconds, and an HTTP date. For a numeric value, wait that many seconds without
  applying the random factor. For a date, wait the seconds from `now()` until the date; a date in the past or
  exactly now means a wait of `0.0` seconds (still calling `sleep(0.0)`). A `Retry-After` value that cannot be
  parsed falls back to the normal backoff wait. If the numeric value or the date-derived wait exceeds the
  policy's `max_retry_after`, stop retrying immediately and return that response without sleeping.
- `POST` and `PATCH` requests are not retried unless the caller passes an `idempotency_key`. When one is
  passed, send it as the header `Idempotency-Key`, with the same value on every attempt. Other methods retry
  normally.
- After the last attempt, return the last response received, or raise the last connection error if no response
  was ever received.
- `Client` accepts optional `sleep`, `now` and `random` arguments (defaulting to `time.sleep`, `time.time` and
  the standard `random` module), and `Client.request` keeps the signature in the README.
