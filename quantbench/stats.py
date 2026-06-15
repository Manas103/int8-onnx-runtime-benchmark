"""Latency statistics.

The measurement story is the whole point of this harness, so the percentile
math lives in its own module with no heavy dependencies. That keeps it fast to
test and easy to reason about: warmup iterations are dropped *before* anything
reaches here, and every reported number is computed from the same sorted
sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LatencySummary:
    """Summary of a batch of per-iteration latencies, in milliseconds.

    ``throughput_ips`` is items per second derived from the *median* latency and
    the batch size, which is the number I trust most when a run has a couple of
    slow tail iterations from the OS scheduler.
    """

    count: int
    batch_size: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    throughput_ips: float

    def as_row(self) -> dict[str, float | int]:
        """Flat dict for table/CSV emission."""
        return {
            "count": self.count,
            "batch_size": self.batch_size,
            "mean_ms": round(self.mean_ms, 4),
            "median_ms": round(self.median_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "std_ms": round(self.std_ms, 4),
            "throughput_ips": round(self.throughput_ips, 2),
        }


def percentile(sorted_samples: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (the ``numpy.percentile`` default).

    ``q`` is in [0, 100]. ``sorted_samples`` must already be sorted ascending;
    callers in this module sort once and reuse, so we don't re-sort here.
    """
    if not sorted_samples:
        raise ValueError("percentile of an empty sample is undefined")
    if q < 0.0 or q > 100.0:
        raise ValueError(f"percentile q must be in [0, 100], got {q}")
    n = len(sorted_samples)
    if n == 1:
        return float(sorted_samples[0])
    rank = (q / 100.0) * (n - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_samples[int(rank)])
    frac = rank - low
    return float(sorted_samples[low] * (1.0 - frac) + sorted_samples[high] * frac)


def summarize_latencies(
    latencies_ms: Sequence[float], batch_size: int = 1
) -> LatencySummary:
    """Build a :class:`LatencySummary` from raw per-iteration latencies.

    The caller is responsible for excluding warmup iterations; everything passed
    in here counts toward the reported statistics.
    """
    if not latencies_ms:
        raise ValueError("cannot summarize an empty latency sample")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if any(x < 0 for x in latencies_ms):
        raise ValueError("latencies must be non-negative")

    s = sorted(float(x) for x in latencies_ms)
    n = len(s)
    mean = sum(s) / n
    median = percentile(s, 50.0)
    # Population variance: we observed the whole sample, not an estimate of a
    # larger one, so dividing by n (not n-1) is the honest choice here.
    var = sum((x - mean) ** 2 for x in s) / n
    std = math.sqrt(var)

    # Throughput from the median latency. Median ms -> items/sec.
    throughput = (batch_size * 1000.0 / median) if median > 0 else math.inf

    return LatencySummary(
        count=n,
        batch_size=batch_size,
        mean_ms=mean,
        median_ms=median,
        p95_ms=percentile(s, 95.0),
        p99_ms=percentile(s, 99.0),
        min_ms=s[0],
        max_ms=s[-1],
        std_ms=std,
        throughput_ips=throughput,
    )
