import math

import pytest

from quantbench.stats import percentile, summarize_latencies


def test_percentile_matches_known_values():
    s = [1.0, 2.0, 3.0, 4.0]
    assert percentile(s, 0.0) == 1.0
    assert percentile(s, 100.0) == 4.0
    # linear interpolation: rank = 0.5 * 3 = 1.5 -> between 2 and 3
    assert percentile(s, 50.0) == pytest.approx(2.5)


def test_percentile_single_element():
    assert percentile([7.5], 50.0) == 7.5
    assert percentile([7.5], 99.0) == 7.5


def test_percentile_rejects_empty_and_bad_q():
    with pytest.raises(ValueError):
        percentile([], 50.0)
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)
    with pytest.raises(ValueError):
        percentile([1.0], -1.0)


def test_summarize_basic_stats():
    lat = [10.0, 12.0, 11.0, 13.0, 100.0]  # one tail outlier
    summary = summarize_latencies(lat, batch_size=1)
    assert summary.count == 5
    assert summary.min_ms == 10.0
    assert summary.max_ms == 100.0
    assert summary.median_ms == pytest.approx(12.0)
    # mean is dragged up by the outlier well above the median
    assert summary.mean_ms > summary.median_ms
    # p99 sits near the tail
    assert summary.p99_ms > summary.p95_ms


def test_summarize_throughput_uses_median_and_batch():
    summary = summarize_latencies([10.0, 10.0, 10.0], batch_size=4)
    # 4 items / 10ms median = 400 items/sec
    assert summary.throughput_ips == pytest.approx(400.0)


def test_summarize_rejects_bad_input():
    with pytest.raises(ValueError):
        summarize_latencies([])
    with pytest.raises(ValueError):
        summarize_latencies([1.0], batch_size=0)
    with pytest.raises(ValueError):
        summarize_latencies([-1.0])


def test_as_row_is_rounded_and_complete():
    summary = summarize_latencies([1.23456, 2.34567], batch_size=2)
    row = summary.as_row()
    for key in (
        "count", "batch_size", "mean_ms", "median_ms",
        "p95_ms", "p99_ms", "min_ms", "max_ms", "std_ms", "throughput_ips",
    ):
        assert key in row
    assert row["count"] == 2


def test_std_is_population_std():
    # values 0 and 2 -> mean 1, population variance 1, std 1
    summary = summarize_latencies([0.0, 2.0], batch_size=1)
    assert summary.std_ms == pytest.approx(1.0)
    assert not math.isnan(summary.std_ms)
