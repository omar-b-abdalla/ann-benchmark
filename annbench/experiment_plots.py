"""Figures of the two P6 experiments, drawn with the P5 style (annbench.style, plot_rc).

Each curve is still one sweep of one method, with its method's marker and hollow markers
for noisy timing. What changes per experiment is shown by shade and line style (nlist) or
by opacity (n), never by a new colour, so the method colours keep their meaning.
"""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from annbench.experiments import NLIST_METHODS, nlist_values, rows_at_nlist, scanned_fraction
from annbench.plots import (
    draw_series,
    drawing_order,
    plain_log_ticks,
    recall_axis,
    style_axes,
    target_line,
)
from annbench.results import ResultRow
from annbench.style import (
    EDGE_PT,
    FONT_TITLE_PT,
    LINE_WIDTH_PT,
    MARKER_SIZE_PT,
    METHOD_STYLES,
)
from annbench.summary import main_sweep

NLIST_FIGURE_SIZE_IN = (7.0, 4.6)
SCALE_FIGURE_SIZE_IN = (5.0, 3.0)  # wider: the legend sits right of the axes
# Darkening per cell count, smallest nlist first: mixing with black keeps even the light
# IVF+PQ cyan visible, where mixing with white would fade it.
NLIST_DARKEN = (0.0, 0.35, 0.6)
NLIST_LINESTYLES = ("-", "--", ":")
SMALL_N_ALPHA = 0.35  # the smaller n is drawn faded behind the larger one


def darken(colour: str, amount: float) -> str:
    """Mix a hex colour with black.

    Args:
        colour: "#RRGGBB".
        amount: 0 keeps the colour, 1 gives black.

    Returns:
        The mixed colour as "#RRGGBB".
    """
    channels = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(c * (1.0 - amount)) for c in channels]
    return "#" + "".join(f"{c:02X}" for c in mixed)


def _hollow_handle() -> Line2D:
    """Legend entry explaining hollow markers."""
    return Line2D([], [], color="#4D4D4D", marker="o", markerfacecolor="white",
                  linestyle="none", markersize=MARKER_SIZE_PT, markeredgewidth=EDGE_PT,
                  label="hollow = noisy timing")  # fmt: skip


def draw_nlist_figure(
    rows: list[ResultRow],
    target_recall: float,
    size_in: tuple[float, float] = NLIST_FIGURE_SIZE_IN,
    titled: bool = True,
) -> Figure:
    """The nlist figure: one column per IVF method, one curve per cell count.

    Top row: recall vs QPS (log), as panel (a): which cell count is fastest at a recall.
    Bottom row: recall vs nprobe / nlist (log), the share of the cells searched: how much of
    the database each cell count must scan to reach a recall.

    Args:
        rows: Rows of the nlist experiment (nprobe sweeps only).
        target_recall: Drawn as a dotted vertical line.
        size_in: Width and height in inches.
        titled: False leaves out the run title, for the report, whose caption has it.

    Returns:
        The figure.
    """
    nlists = nlist_values(rows)
    if len(nlists) > len(NLIST_DARKEN):
        raise ValueError(f"at most {len(NLIST_DARKEN)} cell counts, got {nlists}")
    methods = [m for m in NLIST_METHODS if main_sweep(rows, m)]
    fig = Figure(figsize=size_in, layout="constrained")
    axes = fig.subplots(2, len(methods), squeeze=False, sharex=True)
    for col, method in enumerate(methods):
        top, bottom = axes[0][col], axes[1][col]
        for i, nlist in enumerate(nlists):
            sweep = sorted(main_sweep(rows_at_nlist(rows, nlist), method),
                           key=lambda row: row.knob_value)  # fmt: skip
            if not sweep:
                continue
            colour = darken(METHOD_STYLES[method].colour, NLIST_DARKEN[i])
            recalls = [row.recall for row in sweep]
            draw_series(top, sweep, recalls, [row.qps for row in sweep], colour,
                        NLIST_LINESTYLES[i])  # fmt: skip
            draw_series(bottom, sweep, recalls, [scanned_fraction(row) for row in sweep],
                        colour, NLIST_LINESTYLES[i])  # fmt: skip
        label = METHOD_STYLES[method].label
        if titled:
            style_axes(top, f"{label}\nup and right is better", "", "queries per second (log)")
            style_axes(bottom, f"{label}\ndown and right is better", f"recall@{rows[0].k}",
                       "nprobe / nlist (log)")  # fmt: skip
        else:  # report: short titles, y labels on the left column only; the caption says more
            style_axes(top, label, "", "QPS (log)" if col == 0 else "")
            style_axes(bottom, "", f"recall@{rows[0].k}",
                       "nprobe / nlist (log)" if col == 0 else "")  # fmt: skip
        for ax in (top, bottom):
            recall_axis(ax)
            ax.set_yscale("log")
            ax.margins(y=0.08)
            plain_log_ticks(ax.yaxis)
            target_line(ax, target_recall, labelled=False)  # named in the title instead
    handles = [Line2D([], [], color="#4D4D4D", linestyle=NLIST_LINESTYLES[i],
                      linewidth=LINE_WIDTH_PT, label=f"nlist={nlist}")
               for i, nlist in enumerate(nlists)]  # fmt: skip
    handles.append(_hollow_handle())
    first = rows[0]
    title = (f"{first.dataset}, n={first.n:,}, {first.n_queries} queries, k={first.k}; "
             f"darker = more cells; dotted vertical line = target recall "
             f"{target_recall:.2f}")  # fmt: skip
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
               title=title if titled else None,
               title_fontproperties={"size": FONT_TITLE_PT})  # fmt: skip
    return fig


def draw_scale_figure(
    small_rows: list[ResultRow],
    large_rows: list[ResultRow],
    target_recall: float,
    size_in: tuple[float, float] = SCALE_FIGURE_SIZE_IN,
    titled: bool = True,
) -> Figure:
    """Recall vs QPS at two sizes overlaid, in the style of panel (a): small n faded.

    Args:
        small_rows: Rows of the smaller run.
        large_rows: Rows of the larger run.
        target_recall: Drawn as a dotted vertical line.
        size_in: Width and height in inches.
        titled: False leaves out the panel title and puts the legend below the axes, for a
            one-column report figure whose caption names the sizes.

    Returns:
        The figure.
    """
    fig = Figure(figsize=size_in, layout="constrained")
    ax = fig.subplots()
    handles = []
    for method in drawing_order():
        for rows, alpha in ((small_rows, SMALL_N_ALPHA), (large_rows, 1.0)):
            sweep = sorted(main_sweep(rows, method), key=lambda row: row.knob_value)
            if sweep:
                draw_series(ax, sweep, [r.recall for r in sweep], [r.qps for r in sweep],
                            alpha=alpha)  # fmt: skip
        if main_sweep(large_rows, method) or main_sweep(small_rows, method):
            style = METHOD_STYLES[method]
            handles.append(Line2D([], [], color=style.colour, marker=style.marker,
                                  linestyle=style.linestyle, linewidth=LINE_WIDTH_PT,
                                  markersize=MARKER_SIZE_PT, label=style.label))  # fmt: skip
    recall_axis(ax)
    ax.set_yscale("log")
    ax.margins(y=0.08)
    plain_log_ticks(ax.yaxis)
    target_line(ax, target_recall)
    n_small, n_large = small_rows[0].n, large_rows[0].n
    title = (f"{large_rows[0].dataset}: n={n_small:,} faded, n={n_large:,} full\n"
             "up and right is better") if titled else ""  # fmt: skip
    style_axes(ax, title, f"recall@{large_rows[0].k}", "queries per second (log)")
    faded = Line2D([], [], color="#4D4D4D", alpha=SMALL_N_ALPHA, linewidth=LINE_WIDTH_PT,
                   label=f"faded = smaller n ({n_small:,})" if titled
                   else f"faded = n={n_small:,}")  # fmt: skip
    # Outside the axes: inside, it covered the low-recall LSH curves. A narrow report column
    # has no room for the method entries; its caption points to the main figure, whose
    # colours and markers are the same, and only the two styles stay, below the axes.
    if titled:
        handles += [faded, _hollow_handle()]
        fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize="small")
    else:
        fig.legend(handles=[faded, _hollow_handle()], loc="outside lower center", ncol=2,
                   frameon=False, fontsize="small")  # fmt: skip
    return fig
