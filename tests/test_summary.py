"""Selection at the target recall, the noisy rule, and the summary text."""

import numpy as np
import pytest

from annbench.metrics import recall_at_k
from annbench.summary import (
    format_summary,
    is_noisy,
    is_noisy_old_rule,
    select_all,
    select_fastest,
)


@pytest.fixture
def three_rows(make_row):
    """The hand-made table from the P5 prompt."""
    return [
        make_row(knob_value=8, recall=0.85, qps=25_000.0),
        make_row(knob_value=16, recall=0.91, qps=20_000.0),
        make_row(knob_value=32, recall=0.95, qps=18_000.0),
    ]


def test_target_090_picks_nprobe_16(three_rows) -> None:
    selection = select_fastest(three_rows, "ivf_flat", 0.9)
    assert selection.chosen is not None and selection.chosen.knob_value == 16


def test_target_096_is_never_reached(three_rows) -> None:
    selection = select_fastest(three_rows, "ivf_flat", 0.96)
    assert selection.chosen is None
    assert (selection.best.recall, selection.best.knob_value) == (0.95, 32)
    text = format_summary(three_rows, [selection], 0.96)
    assert "never reaches 0.96; best recall 0.9500 at nprobe=32" in text


def test_recall_exactly_at_target_is_selected(make_row) -> None:
    # Recall as the runner computes it: per-query hits / k, averaged over queries.
    # Hits per query 10, 8, 9, 9 -> mean 9 -> recall 0.9 exactly.
    true_ids = np.arange(40, dtype=np.int64).reshape(4, 10)
    found = true_ids.copy()
    found[1, :2] = -1
    found[2, :1] = -1
    found[3, 9] = -1
    recall = recall_at_k(found, true_ids)
    assert recall == 0.9
    rows = [make_row(knob_value=4, recall=recall, qps=5_000.0),
            make_row(knob_value=2, recall=0.8, qps=9_000.0)]  # fmt: skip
    selection = select_fastest(rows, "ivf_flat", 0.9)
    assert selection.chosen is not None and selection.chosen.knob_value == 4


def test_factor_sweep_rows_are_never_selected(make_row) -> None:
    rerank = dict(method="ivf_pq_rerank", family="compression + re-ranking")
    rows = [
        make_row(**rerank, knob_name="nprobe", knob_value=16, recall=0.92, qps=10_000.0),
        # Faster and above the target, but from the other sweep.
        make_row(**rerank, knob_name="rerank_factor", knob_value=5, recall=0.95, qps=50_000.0),
    ]
    selection = select_fastest(rows, "ivf_pq_rerank", 0.9)
    assert selection.chosen is not None and selection.chosen.knob_name == "nprobe"
    assert selection.best.knob_name == "nprobe"


def test_ties_do_not_depend_on_row_order(make_row) -> None:
    a = make_row(knob_value=8, recall=0.93, qps=1_000.0)
    b = make_row(knob_value=16, recall=0.95, qps=1_000.0)
    assert select_fastest([a, b], "ivf_flat", 0.9).chosen == b
    assert select_fastest([b, a], "ivf_flat", 0.9).chosen == b


@pytest.mark.parametrize(
    ("cpu_wall", "second_fastest", "noisy"),
    [
        (0.95, 100.0, False),  # on the CPU/wall limit: not noisy
        (0.9499, 100.0, True),  # just below it
        (1.0, 110.0, False),  # second-extreme spread exactly 1.10: not noisy
        (1.0, 110.01, True),  # just above it
    ],
)
def test_noisy_rule_boundaries(make_row, cpu_wall, second_fastest, noisy) -> None:
    row = make_row(search_cpu_wall=cpu_wall, qps_second_slowest=100.0,
                   qps_second_fastest=second_fastest, qps_min=50.0, qps_max=200.0)  # fmt: skip
    assert is_noisy(row) is noisy


def test_one_outlier_repeat_is_noisy_only_under_the_old_rule(make_row) -> None:
    # D61: one slow repeat of five does not move the median, so the new rule ignores it.
    row = make_row(qps_min=70.0, qps_second_slowest=99.0, qps_second_fastest=101.0,
                   qps_max=102.0)  # fmt: skip
    assert is_noisy_old_rule(row) and not is_noisy(row)


def test_noisy_chosen_row_is_flagged_in_the_summary(make_row) -> None:
    rows = [make_row(recall=0.95, qps_min=100.0, qps_max=200.0, qps_second_slowest=100.0,
                     qps_second_fastest=200.0)]  # fmt: skip
    text = format_summary(rows, select_all(rows, 0.9), 0.9)
    assert "noisy timing, rerun before reporting" in text
    assert "1 of 1 points in panel (c)" in text
    assert "Under the old max/min rule (D45): 1 of 1 main-sweep points" in text


def test_select_all_follows_method_order(make_row) -> None:
    rows = [
        make_row(method="hnsw", knob_name="efSearch", recall=0.99),
        make_row(method="exact", knob_name="none", knob_value=0, recall=1.0),
    ]
    assert [s.method for s in select_all(rows, 0.9)] == ["exact", "hnsw"]
