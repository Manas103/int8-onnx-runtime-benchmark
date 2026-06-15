import numpy as np
import pytest

from quantbench.benchmark import BenchmarkConfig, benchmark_callable


def test_config_validation():
    with pytest.raises(ValueError):
        BenchmarkConfig(warmup=-1)
    with pytest.raises(ValueError):
        BenchmarkConfig(iterations=0)
    with pytest.raises(ValueError):
        BenchmarkConfig(batch_size=0)


def test_warmup_calls_excluded_from_timing():
    calls = {"n": 0}

    def fn(_batch):
        calls["n"] += 1

    # A clock that advances 1.0 (i.e. 1000 ms) per timer() read.
    ticks = iter(range(10_000))

    def timer():
        return float(next(ticks))

    config = BenchmarkConfig(warmup=3, iterations=4, batch_size=1)
    summary = benchmark_callable(fn, np.zeros((1, 3, 4, 4)), config, timer=timer)

    # 3 warmup + 4 timed calls
    assert calls["n"] == 7
    # only 4 timed iterations contribute to the sample
    assert summary.count == 4


def test_timed_latency_is_measured_from_injected_clock():
    # Each timed iteration: start=t, end=t+1 -> 1.0 unit = 1000 ms.
    ticks = iter([0.0, 1.0, 10.0, 11.0])  # 2 iterations, 1 unit each

    def timer():
        return next(ticks)

    config = BenchmarkConfig(warmup=0, iterations=2, batch_size=1)
    summary = benchmark_callable(lambda b: None, np.zeros((1,)), config, timer=timer)
    assert summary.median_ms == pytest.approx(1000.0)


def test_zero_warmup_allowed():
    ticks = iter([float(i) for i in range(100)])
    config = BenchmarkConfig(warmup=0, iterations=3, batch_size=1)
    summary = benchmark_callable(
        lambda b: None, np.zeros((1,)), config, timer=lambda: next(ticks)
    )
    assert summary.count == 3
