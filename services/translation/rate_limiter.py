"""Thread-safe sliding-window rate limiter for concurrent API requests."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Limits dispatch rate across worker threads to at most `requests_per_minute` calls."""

    def __init__(
        self,
        requests_per_minute: int = 60,
        window_seconds: float = 60.0,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm = max(1, int(requests_per_minute))
        self._window = max(0.1, float(window_seconds))
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    @property
    def requests_per_minute(self) -> int:
        return self._rpm

    def acquire(self, is_cancelled: Callable[[], bool] | None = None) -> bool:
        """Block until a request slot is available or cancellation is requested.

        Returns False if cancelled before acquiring a slot.
        """
        while True:
            if is_cancelled is not None and is_cancelled():
                return False

            wait_for = 0.0
            with self._lock:
                now = self._time_fn()
                cutoff = now - self._window
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) < self._rpm:
                    self._timestamps.append(now)
                    return True

                oldest = self._timestamps[0]
                wait_for = max(0.01, (oldest + self._window) - now)

            if self._sleep_fn is not time.sleep:
                self._sleep_fn(wait_for)
            else:
                self._sleep_fn(min(0.1, wait_for))
