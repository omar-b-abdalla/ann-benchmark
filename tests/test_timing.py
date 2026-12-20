"""measure_qps, summarize_repeats and time_call, driven by fake searches and fake clocks."""

import gc
import math
import time

import numpy as np
import pytest

from annbench.timing import measure_qps, summarize_repeats, time_call

QUERIES = np.zeros((20, 4), dtype=np.float32)
K = 3


def fake_ids(xq: np.ndarray, k: int) -> np.ndarray:
    return np.zeros((len(xq), k), dtype=np.int64)


def busy_wait(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:  # keeps one core busy
        pass


def busy_search(xq: np.ndarray, k: int) -> np.ndarray:
    busy_wait(0.002)
    return fake_ids(xq, k)


def sleeping_search(xq: np.ndarray, k: int) -> np.ndarray:
    time.sleep(0.002)  # wall time passes, CPU time does not
    return fake_ids(xq, k)


def test_busy_search_has_cpu_wall_near_one() -> None:
    result = measure_qps(busy_search, QUERIES, K, repeats=2)
    assert 0.5 < result.cpu_wall_ratio < 1.15  # 0.5: see test_time_call_ratio_is_nan_...


def test_sleeping_search_has_cpu_wall_near_zero() -> None:
    result = measure_qps(sleeping_search, QUERIES, K, repeats=2)
    assert result.cpu_wall_ratio < 0.2


def test_slow_first_call_is_not_timed() -> None:
    calls = []

    def slow_first(xq: np.ndarray, k: int) -> np.ndarray:
        if not calls:
            time.sleep(0.3)
        calls.append(1)
        return fake_ids(xq, k)

    result = measure_qps(slow_first, QUERIES, K, repeats=3)
    assert max(result.repeat_seconds) < 0.1
    assert len(calls) == 4 * len(QUERIES)  # warm-up + 3 timed passes, one call per query


def test_batch_mode_calls_once_per_pass() -> None:
    calls = []

    def counting(xq: np.ndarray, k: int) -> np.ndarray:
        calls.append(len(xq))
        return fake_ids(xq, k)

    measure_qps(counting, QUERIES, K, repeats=2, mode="batch")
    assert calls == [20, 20, 20]


def test_warm_up_ids_are_returned_in_query_order() -> None:
    queries = np.arange(5, dtype=np.float32).reshape(5, 1)

    def echo(xq: np.ndarray, k: int) -> np.ndarray:
        return np.repeat(xq.astype(np.int64), k, axis=1)

    result = measure_qps(echo, queries, k=2, repeats=1)
    assert result.ids.tolist() == [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]


def test_summarize_repeats_on_known_times() -> None:
    stats = summarize_repeats([1.0, 2.0, 4.0, 5.0, 10.0], [1, 1, 1, 1, 2], n_queries=100)
    # QPS per repeat: 100, 50, 25, 20, 20 -> sorted 20, 20, 25, 50, 100.
    assert (stats.slowest, stats.second_slowest, stats.median) == (20.0, 20.0, 25.0)
    assert (stats.second_fastest, stats.fastest) == (50.0, 100.0)


def test_one_repeat_has_equal_extremes() -> None:
    stats = summarize_repeats([2.0], [1], n_queries=100)
    assert stats.slowest == stats.second_slowest == stats.second_fastest == stats.fastest == 50.0


def test_gc_is_restored_even_after_an_error() -> None:
    calls = []

    def fails_when_timed(xq: np.ndarray, k: int) -> np.ndarray:
        calls.append(1)
        if len(calls) > 1:  # batch mode: call 1 is the warm-up, call 2 is timed
            raise RuntimeError("boom")
        return fake_ids(xq, k)

    with pytest.raises(RuntimeError):
        measure_qps(fails_when_timed, QUERIES, K, repeats=1, mode="batch")
    assert gc.isenabled()


def test_bad_mode_and_repeats_raise() -> None:
    with pytest.raises(ValueError):
        measure_qps(fake_ids, QUERIES, K, mode="parallel")
    with pytest.raises(ValueError):
        measure_qps(fake_ids, QUERIES, K, repeats=0)
    with pytest.raises(ValueError):
        measure_qps(fake_ids, QUERIES, K, min_window_seconds=-0.1)


def test_time_call_ratio_is_nan_for_tiny_calls() -> None:
    seconds, ratio = time_call(lambda: None)
    assert seconds < 1e-3 and math.isnan(ratio)
    # A busy call gives a ratio near 1, a sleeping one near 0. The lower bound is 0.5, not
    # 0.85: on the laptop the process is sometimes paused for a few ms (P6a: ratios 0.75 and
    # 0.80 over a 20 ms busy wait), which is the machine, not the code under test.
    seconds, ratio = time_call(lambda: busy_wait(0.02))
    assert seconds >= 2e-2 and 0.5 < ratio < 1.15


class FakeClock:
    """A clock that moves only when the fake search says so, so tests need no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def clocked_search(clock: FakeClock, seconds_per_call: float):
    """A search that advances the fake clock by a fixed time per call."""

    def search(xq: np.ndarray, k: int) -> np.ndarray:
        clock.now += seconds_per_call
        return fake_ids(xq, k)

    return search


def test_window_runs_whole_passes_until_it_is_reached() -> None:
    # 20 queries at 1.5 ms each: 30 ms per pass. 6 passes = 0.18 s < 0.2 s, 7 = 0.21 s.
    clock = FakeClock()
    result = measure_qps(clocked_search(clock, 0.0015), QUERIES, K, repeats=3,
                         min_window_seconds=0.2, wall_clock=clock, cpu_clock=clock)  # fmt: skip
    assert result.passes_per_repeat == [7, 7, 7]
    assert result.repeat_seconds == pytest.approx([0.21, 0.21, 0.21])
    assert result.qps_median == pytest.approx(7 * 20 / 0.21)
    assert result.cpu_wall_ratio == pytest.approx(1.0)


def test_window_reached_exactly_stops_there() -> None:
    # Batch mode, 1/32 s per pass (exact in binary): 4 passes reach 0.125 s exactly.
    clock = FakeClock()
    result = measure_qps(clocked_search(clock, 1 / 32), QUERIES, K, repeats=1, mode="batch",
                         min_window_seconds=0.125, wall_clock=clock, cpu_clock=clock)  # fmt: skip
    assert result.passes_per_repeat == [4]


def test_zero_window_is_one_pass_per_repeat() -> None:
    clock = FakeClock()
    result = measure_qps(clocked_search(clock, 0.001), QUERIES, K, repeats=2,
                         wall_clock=clock, cpu_clock=clock)  # fmt: skip
    assert result.passes_per_repeat == [1, 1]
    assert result.qps_median == pytest.approx(20 / 0.02)


def test_pass_longer_than_window_is_one_pass() -> None:
    clock = FakeClock()
    result = measure_qps(clocked_search(clock, 0.05), QUERIES, K, repeats=1,
                         min_window_seconds=0.2, wall_clock=clock, cpu_clock=clock)  # fmt: skip
    assert result.passes_per_repeat == [1]  # one pass of 1 s is already past the window


def test_window_keeps_warm_up_ids_and_search_call_count() -> None:
    calls = []
    clock = FakeClock()
    inner = clocked_search(clock, 0.01)

    def counting(xq: np.ndarray, k: int) -> np.ndarray:
        calls.append(1)
        return inner(xq, k)

    result = measure_qps(counting, QUERIES, K, repeats=2, min_window_seconds=0.5,
                         wall_clock=clock, cpu_clock=clock)  # fmt: skip
    # Each pass is 0.2 s, so 3 passes per repeat: warm-up + 2 x 3 passes, 20 calls each.
    assert result.passes_per_repeat == [3, 3]
    assert len(calls) == (1 + 2 * 3) * len(QUERIES)
    assert result.ids.shape == (len(QUERIES), K)
