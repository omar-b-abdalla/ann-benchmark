"""The nlist and training-size rules (D30, D31)."""

import math

import pytest

from annbench.sizing import (
    default_nlist,
    default_train_size,
    largest_power_of_two_at_most,
    nearest_power_of_two,
    too_few_points_warning,
)


@pytest.mark.parametrize(("n", "nlist"), [(20_000, 512), (100_000, 1024), (1_000_000, 4096)])
def test_default_nlist_at_the_three_sizes(n: int, nlist: int) -> None:
    assert default_nlist(n) == nlist


def test_cap_keeps_39_points_per_cell_at_small_n() -> None:
    # 4 * sqrt(2000) = 179 -> 256, but 2000 / 39 = 51.3 -> cap 32.
    assert default_nlist(2_000) == 32
    for n in (500, 2_000, 10_000, 20_000, 50_000):
        assert n / default_nlist(n) >= 39


@pytest.mark.parametrize(
    ("n", "rule", "capped"),
    [(19_000, 512, 256), (19_967, 512, 256), (19_968, 512, 512), (35_000, 1024, 512)],
)
def test_cap_binds_below_19968_and_between_32768_and_39936(n: int, rule: int, capped: int) -> None:
    assert nearest_power_of_two(4 * math.sqrt(n)) == rule
    assert default_nlist(n) == capped


def test_power_of_two_helpers() -> None:
    assert nearest_power_of_two(724) == 512 and nearest_power_of_two(725) == 1024
    assert largest_power_of_two_at_most(512.8) == 512
    assert largest_power_of_two_at_most(0.5) == 1


def test_default_train_size() -> None:
    assert default_train_size(20_000, 512) == 20_000
    assert default_train_size(100_000, 1024) == 65_536
    assert default_train_size(1_000_000, 4096) == 262_144


def test_warning_only_below_39_points_per_cell() -> None:
    assert too_few_points_warning(39 * 1024, 1024) is None
    message = too_few_points_warning(20_000, 1024)
    assert message is not None and "19.5 per cell" in message
