"""High-resolution latency tracking utility for NeuroRoute executions."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass
class LatencySpan:
    name: str
    elapsed_ms: float = 0.0


class LatencyTracker:
    """Measures per-component and total request latency in milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.spans: list[LatencySpan] = []

    @contextmanager
    def measure(self, name: str) -> Iterator[LatencySpan]:
        span = LatencySpan(name=name)
        t0 = time.perf_counter()
        try:
            yield span
        finally:
            span.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.spans.append(span)

    def total_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000.0, 2)
