"""Latency benchmarking with honest measurement discipline.

The rules this module enforces, because they're the difference between a
benchmark you can trust and one you can't:

* fixed warmup iterations are run and *discarded* before timing starts, so the
  first-call graph compilation / allocator warmup never contaminates the sample;
* every timed iteration uses the same input batch, so we measure the runtime,
  not data variance;
* we collect enough iterations to make p95/p99 meaningful and report the full
  percentile spread, not just a mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .stats import LatencySummary, summarize_latencies


@dataclass(frozen=True)
class BenchmarkConfig:
    warmup: int = 10
    iterations: int = 100
    batch_size: int = 1

    def __post_init__(self):
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")


def benchmark_callable(
    fn: Callable[[np.ndarray], object],
    batch: np.ndarray,
    config: BenchmarkConfig,
    timer: Callable[[], float] | None = None,
) -> LatencySummary:
    """Time ``fn(batch)`` under ``config`` and summarize the latencies.

    ``timer`` defaults to ``time.perf_counter``; tests inject a deterministic
    clock. Warmup calls are executed but their timings are dropped.
    """
    if timer is None:
        import time

        timer = time.perf_counter

    for _ in range(config.warmup):
        fn(batch)

    latencies_ms: list[float] = []
    for _ in range(config.iterations):
        start = timer()
        fn(batch)
        latencies_ms.append((timer() - start) * 1000.0)

    return summarize_latencies(latencies_ms, batch_size=config.batch_size)


def benchmark_backend(backend, batch: np.ndarray, config: BenchmarkConfig):
    """Convenience wrapper to benchmark a :class:`~quantbench.runtimes.Backend`."""
    return benchmark_callable(backend.infer, batch, config)
