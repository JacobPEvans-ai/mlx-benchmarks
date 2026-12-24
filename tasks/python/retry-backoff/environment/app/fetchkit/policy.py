from dataclasses import dataclass


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5
    cap: float = 8.0
    max_retry_after: float = 60.0
