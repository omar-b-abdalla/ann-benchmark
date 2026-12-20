"""Numbers and figures of the nlist and scaling experiments, on hand-made rows."""

import json

import pytest

from annbench.experiment_plots import darken, draw_nlist_figure, draw_scale_figure
from annbench.experiments import (
    format_nlist_report,
    format_scale_table,
    full_scan_row,
    nlist_values,
    scale_lines,
    scanned_fraction,
)

FAMILY = {"ivf_flat": "partitioning", "ivf_pq": "compression",
          "ivf_pq_rerank": "compression + re-ranking"}  # fmt: skip


@pytest.fixture
def nlist_rows(make_row):
    """Two cell counts; at nlist 4, IVF+PQ is faster than IVF-Flat at the full scan."""

    def row(method, nlist, nprobe, recall, qps, memory_mb=10.0):
        return make_row(method=method, family=FAMILY[method], knob_value=nprobe, recall=recall,
                        qps=qps, memory_mb=memory_mb,
                        params=json.dumps({"nlist": nlist}))  # fmt: skip

    return [
        row("ivf_flat", 2, 1, 0.80, 2_000.0), row("ivf_flat", 2, 2, 1.00, 1_000.0),
        row("ivf_pq", 2, 1, 0.50, 3_000.0, 2.0), row("ivf_pq", 2, 2, 0.60, 1_500.0, 2.0),
        row("ivf_flat", 4, 1, 0.60, 4_000.0), row("ivf_flat", 4, 2, 0.92, 2_500.0),
        row("ivf_flat", 4, 4, 1.00, 800.0),
        row("ivf_pq", 4, 1, 0.40, 5_000.0, 3.0), row("ivf_pq", 4, 4, 0.60, 1_000.0, 3.0),
    ]  # fmt: skip


def test_nlist_and_fraction_come_from_params(nlist_rows) -> None:
    assert nlist_values(nlist_rows) == [2, 4]
    assert scanned_fraction(nlist_rows[5]) == 0.5  # nprobe 2 of nlist 4


def test_full_scan_row_is_nprobe_equal_nlist(nlist_rows) -> None:
    assert full_scan_row(nlist_rows, "ivf_flat", 4).qps == 800.0
    assert full_scan_row(nlist_rows, "ivf_pq", 2).qps == 1_500.0
    assert full_scan_row(nlist_rows, "ivf_pq_rerank", 4) is None


def test_nlist_report_gives_ratios_to_ivf_flat(nlist_rows) -> None:
    report = format_nlist_report(nlist_rows, 0.9)
    lines = report.splitlines()
    pq_at_4 = [line for line in lines if line.strip().startswith("IVF+PQ")][-1]
    # Full scan at nlist 4: 1,000 / 800 = 1.25; 1e6 / 1,000 = 1000.0 us per query.
    assert "1.25" in pq_at_4 and "1000.0" in pq_at_4 and "3.00" in pq_at_4
    assert "never reaches the target" in pq_at_4
    flat_at_4 = [line for line in lines if line.strip().startswith("IVF-Flat")][-1]
    assert "nprobe=2 0.9200 2,500" in flat_at_4  # fastest with recall >= 0.9


def test_scale_ratio_uses_the_setting_chosen_at_each_size(make_row) -> None:
    small = [make_row(n=100, knob_value=1, recall=0.95, qps=1_000.0),
             make_row(n=100, knob_value=2, recall=0.99, qps=500.0)]  # fmt: skip
    large = [make_row(n=1000, knob_value=1, recall=0.85, qps=400.0),
             make_row(n=1000, knob_value=2, recall=0.93, qps=200.0)]  # fmt: skip
    (line,) = scale_lines(small, large, 0.9)
    assert (line.small.chosen.knob_value, line.large.chosen.knob_value) == (1, 2)
    assert line.ratio == pytest.approx(0.2)  # 200 / 1,000
    table = format_scale_table([line], 0.9)
    assert "0.200" in table and "n grows 10x" in table


def test_scale_ratio_is_na_when_a_size_misses_the_target(make_row) -> None:
    small = [make_row(n=100, recall=0.95, qps=1_000.0)]
    large = [make_row(n=1000, recall=0.85, qps=400.0)]
    (line,) = scale_lines(small, large, 0.9)
    assert line.ratio is None
    assert "never (best 0.8500)" in format_scale_table([line], 0.9)


def test_darken() -> None:
    assert darken("#88CCEE", 0.0) == "#88CCEE"
    assert darken("#88CCEE", 1.0) == "#000000"
    assert darken("#808080", 0.5) == "#404040"


def test_nlist_figure_has_one_curve_per_cell_count(nlist_rows) -> None:
    fig = draw_nlist_figure(nlist_rows, 0.9)
    assert len(fig.axes) == 4  # two methods present, two rows
    top_flat = fig.axes[0]
    curves = [line for line in top_flat.lines if line.get_linestyle() in ("-", "--")
              and len(line.get_xdata()) > 1]  # fmt: skip
    assert len(curves) == 2


def test_scale_figure_draws_both_sizes(make_row) -> None:
    small = [make_row(n=100, knob_value=v, recall=r, qps=q)
             for v, r, q in ((1, 0.5, 900.0), (2, 0.95, 500.0))]  # fmt: skip
    large = [make_row(n=1000, knob_value=v, recall=r, qps=q)
             for v, r, q in ((1, 0.4, 300.0), (2, 0.92, 100.0))]  # fmt: skip
    fig = draw_scale_figure(small, large, 0.9)
    curves = [line for line in fig.axes[0].lines if line.get_linestyle() == "-"]
    assert sorted(line.get_alpha() or 1.0 for line in curves) == [0.35, 1.0]
