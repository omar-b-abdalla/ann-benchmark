"""Build bars, bar labels, the two re-rank sweeps, and the written files."""

from pathlib import Path

import pytest

from annbench.outputs import target_text, write_outputs
from annbench.plots import build_bars, draw_main_figure, format_build_label
from annbench.results import write_csv
from annbench.style import METHOD_STYLES
from annbench.summary import select_all


@pytest.fixture
def run_rows(make_row):
    """A small run with every kind of method, including both re-rank sweeps."""
    rerank = dict(method="ivf_pq_rerank", family="compression + re-ranking",
                  train_seconds=3.0, add_seconds=2.0)  # fmt: skip
    return [
        make_row(method="exact", family="exact baseline", knob_name="none", knob_value=0,
                 recall=1.0, qps=1_200.0, train_seconds=6e-7, add_seconds=0.0042),
        make_row(method="lsh", family="hashing", knob_name="nbits", knob_value=64,
                 recall=0.2, qps=5_000.0, memory_mb=0.8, train_seconds=0.003,
                 add_seconds=0.009),
        make_row(method="lsh", family="hashing", knob_name="nbits", knob_value=128,
                 recall=0.3, qps=4_900.0, memory_mb=1.6, train_seconds=0.001,
                 add_seconds=0.014),
        make_row(knob_value=1, recall=0.5, qps=50_000.0),
        make_row(knob_value=16, recall=0.95, qps=10_000.0),
        make_row(**rerank, fixed_knobs="rerank_factor=10", knob_name="nprobe", knob_value=1,
                 recall=0.4, qps=20_000.0),
        make_row(**rerank, fixed_knobs="rerank_factor=10", knob_name="nprobe", knob_value=16,
                 recall=0.93, qps=9_000.0),
        make_row(**rerank, fixed_knobs="nprobe=4", knob_name="rerank_factor", knob_value=1,
                 recall=0.6, qps=30_000.0),
        make_row(**rerank, fixed_knobs="nprobe=4", knob_name="rerank_factor", knob_value=50,
                 recall=0.97, qps=4_000.0),
        make_row(method="hnsw", family="graph", knob_name="efSearch", knob_value=16,
                 recall=0.94, qps=30_000.0, train_seconds=2.8e-6, add_seconds=23.64,
                 qps_min=100.0, qps_max=200.0, qps_second_slowest=100.0,
                 qps_second_fastest=200.0),
    ]  # fmt: skip


def test_exact_gets_its_measured_build_bar(run_rows) -> None:
    exact = [bar for bar in build_bars(run_rows) if bar.method == "exact"]
    assert len(exact) == 1
    assert (exact[0].train_seconds, exact[0].add_seconds) == (6e-7, 0.0042)
    assert format_build_label(6e-7, 0.0042) == "0 + 0.0042 = 0.0042 s"


def test_one_bar_per_lsh_code_length_and_per_other_method(run_rows) -> None:
    labels = [bar.label for bar in build_bars(run_rows)]
    assert labels == ["Exact", "LSH 64 bits", "LSH 128 bits", "IVF-Flat", "IVF+PQ+rerank",
                      "HNSW"]  # fmt: skip


def test_lsh_bits_keeps_only_the_chosen_code_lengths(run_rows) -> None:
    labels = [bar.label for bar in build_bars(run_rows, lsh_bits=(128,))]
    assert labels == ["Exact", "LSH 128 bits", "IVF-Flat", "IVF+PQ+rerank", "HNSW"]


def test_build_bars_do_not_depend_on_row_order(run_rows) -> None:
    assert build_bars(run_rows) == build_bars(list(reversed(run_rows)))


@pytest.mark.parametrize(
    ("train", "add", "text"),
    [
        (2.8e-6, 23.64, "0 + 23.6 = 23.6 s"),
        (0.0029, 0.0089, "0.0029 + 0.0089 = 0.0118 s"),
        (2.931, 1.766, "2.93 + 1.77 = 4.70 s"),
        (0.0, 0.0, "0 + 0 = 0 s"),
    ],
)
def test_build_label_format(train, add, text) -> None:
    assert format_build_label(train, add) == text


def test_rerank_curve_holds_only_the_nprobe_sweep(run_rows) -> None:
    fig = draw_main_figure(run_rows, select_all(run_rows, 0.9), 0.9)
    panel_a = fig.axes[0]
    colour = METHOD_STYLES["ivf_pq_rerank"].colour
    curves = [line for line in panel_a.lines
              if line.get_linestyle() == "-" and line.get_color() == colour]  # fmt: skip
    assert len(curves) == 1
    assert list(curves[0].get_xdata()) == [0.4, 0.93]  # nprobe 1 and 16, not the factors
    assert list(curves[0].get_ydata()) == [20_000.0, 9_000.0]


def test_noisy_chosen_point_is_hollow_in_panel_c(run_rows) -> None:
    fig = draw_main_figure(run_rows, select_all(run_rows, 0.9), 0.9)
    panel_c = fig.axes[2]
    colour = METHOD_STYLES["hnsw"].colour
    hnsw = [line for line in panel_c.lines if line.get_markeredgecolor() == colour]
    assert len(hnsw) == 1 and hnsw[0].get_markerfacecolor() == "white"
    texts = [t.get_text() for t in panel_c.texts]
    assert "Exact\nno knob" in texts
    assert "Never reach the target: LSH" in texts


def test_target_text() -> None:
    assert (target_text(0.9), target_text(0.95), target_text(0.925)) == ("0.90", "0.95", "0.925")


def test_write_outputs_names_files_by_target(run_rows, tmp_path: Path) -> None:
    csv_path = tmp_path / "clustered_n20000" / "clustered_n20000_d128_k10.csv"
    write_csv(run_rows, csv_path)
    written = write_outputs(csv_path, 0.9)
    names = sorted(path.name for path in written)
    assert names == [
        "clustered_n20000_d128_k10_rerank_factor.pdf",
        "clustered_n20000_d128_k10_rerank_factor.png",
        "clustered_n20000_d128_k10_target0.90.pdf",
        "clustered_n20000_d128_k10_target0.90.png",
        "clustered_n20000_d128_k10_target0.90_summary.txt",
    ]
    assert all(path.stat().st_size > 0 for path in written)


def test_panel_c_labels_do_not_overlap(make_row) -> None:
    # The chosen points of clustered 100k at target 0.95 (P5), where two labels touched.
    rows = [
        make_row(method="exact", family="exact baseline", knob_name="none", knob_value=0,
                 recall=1.0, qps=1_232.0, memory_mb=51.2),
        make_row(knob_value=32, recall=0.9504, qps=18_104.0, memory_mb=52.53),
        make_row(method="ivf_pq_rerank", knob_value=32, recall=0.9504, qps=11_944.0,
                 memory_mb=71.04, fixed_knobs="rerank_factor=10"),
        make_row(method="hnsw", knob_name="efSearch", knob_value=32, recall=0.9873,
                 qps=17_578.0, memory_mb=78.41),
    ]  # fmt: skip
    fig = draw_main_figure(rows, select_all(rows, 0.95), 0.95)
    fig.draw_without_rendering()  # run the layout, so text positions are final
    boxes = [t.get_window_extent() for t in fig.axes[2].texts]
    assert len(boxes) == 5  # four point labels and the "never reach" line
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not a.overlaps(b)


def test_figure_note_from_env_json_reaches_the_figure(run_rows, tmp_path: Path) -> None:
    # D66: SIFT 1M is a single run; its env.json carries the note, so a redraw keeps it.
    from annbench.outputs import read_figure_note

    csv_path = tmp_path / "sift1m_n1000000" / "sift1m_n1000000_d128_k10.csv"
    write_csv(run_rows, csv_path)
    (csv_path.parent / "env.json").write_text('{"figure_note": "single run"}')
    note = read_figure_note(csv_path.parent / "env.json")
    fig = draw_main_figure(run_rows, select_all(run_rows, 0.9), 0.9, note)
    assert fig._supxlabel.get_text().endswith("\nsingle run")
    assert read_figure_note(tmp_path / "missing.json") is None
