from __future__ import annotations

import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    """Protects your free API quota from runaway clients (e.g. a stuck retry loop)."""

    def __init__(self, max_events: int, window_seconds: float, clock=time.monotonic):
        self.max, self.window, self.clock = max_events, window_seconds, clock
        self._events: dict[str, deque] = defaultdict(deque)

    def check(self, key: str = "global") -> float:
        """Return 0 if allowed (and record it), else seconds until the next slot."""
        t, q = self.clock(), self._events[key]
        while q and t - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.max:
            return max(self.window - (t - q[0]), 0.1)
        q.append(t)
        return 0.0
