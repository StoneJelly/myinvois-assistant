"""In-memory rate limiting for the public demo, so strangers can't drain a free LLM quota.

Single-process only (one Space / one container). Resets on restart, which is acceptable here.
"""

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, global_per_day: int,
                 clock=time.monotonic):
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_per_day = global_per_day
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._global: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self, key: str) -> str | None:
        """Record a request. Returns None if allowed, else a reason it was refused."""
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            for q in (hits, self._global):
                while q and now - q[0] > 86_400:
                    q.popleft()
            if len(self._global) >= self.global_per_day:
                return "The demo's daily limit has been reached. Please try again tomorrow."
            if len(hits) >= self.per_day:
                return "You've reached today's question limit for this demo."
            if sum(1 for t in hits if now - t <= 60) >= self.per_minute:
                return "Too many questions in a minute. Please wait a moment."
            hits.append(now)
            self._global.append(now)
            return None
