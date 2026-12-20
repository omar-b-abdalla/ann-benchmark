"""The four-panel figure and the re-rank factor figure, drawn from the rows of one CSV.

Uses matplotlib's object interface (Figure, Axes) and never pyplot, so no figure is kept in a
hidden global registry. Every drawing and saving call runs inside plot_rc(), so the font sizes
apply only to our figures.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter
from matplotlib.transforms import Bbox

from annbench.names import MAIN_KNOB
from annbench.results import MergedRow, ResultRow
from annbench.style import (
    EDGE_PT,
    FONT_NORMAL_PT,
    FONT_SMALL_PT,
    FONT_TITLE_PT,
    GRID_COLOUR,
    LINE_WIDTH_PT,
    MARKER_SIZE_PT,
    METHOD_ORDER,
    METHOD_STYLES,
    STAR_SIZE_PT,
    TARGET_LINE_COLOUR,
    hollow_edge_pt,
)
from annbench.summary import Selection, is_noisy, main_sweep, run_title, setting_text

MAIN_FIGURE_SIZE_IN = (7.0, 6.4)  # full text width of an ACM sigconf page
FACTOR_FIGURE_SIZE_IN = (3.4, 2.6)  # one ACM column
PNG_DPI = 200
RERANK_METHOD = "ivf_pq_rerank"
RERANK_FACTOR_KNOB = "rerank_factor"
HATCH = "////"
LABEL_GAP_PT = 5  # distance from a point to its label in panel (c)
# Extra room below the lowest point of a recall panel, as a share of its log range, so the
# "target" text at the bottom of the axes does not touch the markers.
TARGET_TEXT_ROOM = 0.06
POINT_LABEL_GID = "point-label"  # marks the movable labels of panel (c)
BAR_HEIGHT = 0.7
BAR_LABEL_ROOM = 1.9  # x axis of panel (d) reaches 1.9 x the longest bar, room for labels
# Panel (d) needs about this much height per bar so 7 pt bar labels do not touch; the panel is
# about BUILD_PANEL_IN high at MAIN_FIGURE_SIZE_IN, and the figure grows when more is needed.
BAR_PITCH_IN = 0.15
BUILD_PANEL_IN = 1.9
MAX_LEGEND_ROW = 6  # more entries than this do not fit in one row at text width

PLOT_RC = {
    "font.size": FONT_NORMAL_PT,
    "axes.titlesize": FONT_TITLE_PT,
    "axes.labelsize": FONT_NORMAL_PT,
    "xtick.labelsize": FONT_SMALL_PT,
    "ytick.labelsize": FONT_SMALL_PT,
    "legend.fontsize": FONT_SMALL_PT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,  # embed TrueType fonts, as ACM's PDF checks require
    "hatch.linewidth": 0.6,
}


@contextmanager
def plot_rc() -> Iterator[None]:
    """Apply PLOT_RC for the duration of a block, then restore the previous settings.

    Yields:
        Nothing; the settings hold inside the with-block.
    """
    with matplotlib.rc_context(PLOT_RC):
        yield


def _marker_size(marker: str) -> float:
    """The star needs a larger nominal size to look as big as the other markers."""
    return STAR_SIZE_PT if marker == "*" else MARKER_SIZE_PT


def _plain_number(value: float, _position: int) -> str:
    """Tick text without powers of ten: 20,000 rather than 2 x 10^4; 0.5 stays 0.5."""
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"


def plain_log_ticks(axis: Axis) -> None:
    """Label a log axis with plain numbers.

    Major ticks (powers of ten) are always labelled. Minor ticks (2, 3, ... 9 times a power of
    ten) are labelled only when the axis spans less than one decade, where no major tick, or
    only one, would be visible.

    Args:
        axis: ax.xaxis or ax.yaxis of a log-scaled axes.
    """
    low, high = sorted(axis.get_view_interval())
    axis.set_major_formatter(FuncFormatter(_plain_number))
    spans_a_decade = high / low >= 10
    axis.set_minor_formatter(NullFormatter() if spans_a_decade else FuncFormatter(_plain_number))


def drawing_order() -> list[str]:
    """METHOD_ORDER with exact moved to the end: drawn last, its single point is never hidden.

    Returns:
        Method names in drawing order.
    """
    return [m for m in METHOD_ORDER if m != "exact"] + ["exact"]


def _overlaps_any(text: Text, others: list[Text], boxes: list[Bbox]) -> bool:
    """Whether a text's on-screen box overlaps any of the other texts or any of the boxes."""
    box = text.get_window_extent()
    return (any(box.overlaps(other.get_window_extent()) for other in others)
            or any(box.overlaps(other) for other in boxes))  # fmt: skip


def _marker_boxes(fig: Figure, ax: Axes, labels: list[Text]) -> list[Bbox]:
    """On-screen boxes of the points the labels belong to, so no label covers a marker.

    The star is the largest marker, so its size bounds every marker's box.
    """
    half_px = STAR_SIZE_PT / 2 * fig.dpi / 72
    centres = [ax.transData.transform(label.xy) for label in labels]
    return [Bbox.from_extents(x - half_px, y - half_px, x + half_px, y + half_px)
            for x, y in centres]  # fmt: skip


def separate_labels(fig: Figure, ax: Axes) -> None:
    """Move panel (c) labels that overlap, trying six positions around each point.

    The order is right of the point, left, above, below, then further above and further
    below (for two points almost on top of each other).

    Labels are handled from left to right; each one keeps the first position that stays
    inside the panel and touches no label already placed, no marker and not the panel's own
    fixed text. Text boxes are only known
    after layout, so the layout runs first (draw_without_rendering draws nothing).

    Args:
        fig: The finished figure.
        ax: Panel (c).
    """
    fig.draw_without_rendering()
    labels = [t for t in ax.texts if t.get_gid() == POINT_LABEL_GID]
    placed = [t for t in ax.texts if t.get_gid() != POINT_LABEL_GID]
    markers = _marker_boxes(fig, ax, labels)
    panel = ax.get_window_extent()
    # (offset in points, horizontal and vertical alignment) for right, left, above, below,
    # further above, further below. The last two only matter when the first four all overlap.
    positions = [
        ((LABEL_GAP_PT, 0), "left", "center"),
        ((-LABEL_GAP_PT, 0), "right", "center"),
        ((0, LABEL_GAP_PT), "center", "bottom"),
        ((0, -LABEL_GAP_PT), "center", "top"),
        ((0, 3 * LABEL_GAP_PT), "center", "bottom"),
        ((0, -3 * LABEL_GAP_PT), "center", "top"),
    ]
    for label in sorted(labels, key=lambda t: t.xy[0]):
        for offset, ha, va in positions:
            label.set_position(offset)
            label.set_horizontalalignment(ha)
            label.set_verticalalignment(va)
            box = label.get_window_extent()
            inside = panel.x0 <= box.x0 and box.x1 <= panel.x1 and panel.y0 <= box.y0 \
                and box.y1 <= panel.y1
            if inside and not _overlaps_any(label, placed, markers):
                break
        placed.append(label)  # kept at its last try even if every position overlaps


def _plot_points(
    ax: Axes,
    xs: list[float],
    ys: list[float],
    method: str,
    hollow: bool,
    colour: str | None = None,
    alpha: float = 1.0,
) -> None:
    """Draw markers of one method: filled, or hollow (white inside) for noisy timing.

    colour replaces the method's colour (the nlist figure uses shades of it).
    """
    style = METHOD_STYLES[method]
    colour = style.colour if colour is None else colour
    ax.plot(
        xs,
        ys,
        linestyle="none",
        marker=style.marker,
        markersize=_marker_size(style.marker),
        markeredgecolor=colour,
        markerfacecolor="white" if hollow else colour,
        markeredgewidth=hollow_edge_pt(method) if hollow else EDGE_PT,
        alpha=alpha,
        zorder=4 if method == "exact" else 3,  # the single exact point stays on top
    )


def draw_series(
    ax: Axes,
    rows: list[ResultRow],
    xs: list[float],
    ys: list[float],
    colour: str | None = None,
    linestyle: str | None = None,
    alpha: float = 1.0,
) -> None:
    """Draw one sweep from given coordinates: a line, and a filled or hollow marker per point.

    The marker shape always comes from the method; colour and line style default to the
    method's own and are replaced only by the experiment figures.

    Args:
        ax: Target axes.
        rows: Rows of one method's single sweep, in the order of xs and ys.
        xs: x value of each row.
        ys: y value of each row.
        colour: Replaces the method's colour.
        linestyle: Replaces the method's line style.
        alpha: Opacity of line and markers (the scale figure fades the smaller n).
    """
    method = rows[0].method
    style = METHOD_STYLES[method]
    colour = style.colour if colour is None else colour
    linestyle = style.linestyle if linestyle is None else linestyle
    ax.plot(xs, ys, color=colour, linestyle=linestyle, linewidth=LINE_WIDTH_PT, alpha=alpha,
            zorder=2)  # fmt: skip
    for hollow in (False, True):
        points = [(x, y) for x, y, row in zip(xs, ys, rows, strict=True)
                  if is_noisy(row) == hollow]  # fmt: skip
        if points:
            _plot_points(ax, [p[0] for p in points], [p[1] for p in points], method, hollow,
                         colour, alpha)  # fmt: skip


def draw_curve(ax: Axes, rows: list[ResultRow], x_field: str, y_field: str) -> None:
    """Draw one sweep as a line through its points, with a filled or hollow marker per point.

    The caller passes the rows of exactly one sweep, so a line never joins two sweeps.

    Args:
        ax: Target axes.
        rows: Rows of one method's single sweep.
        x_field: ResultRow field for x, e.g. "recall".
        y_field: ResultRow field for y, e.g. "qps".
    """
    ordered = sorted(rows, key=lambda row: row.knob_value)
    xs = [getattr(row, x_field) for row in ordered]
    ys = [getattr(row, y_field) for row in ordered]
    draw_series(ax, ordered, xs, ys)


def style_axes(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Title, labels and a thin light grid behind the data, at the major ticks only.

    Minor grid lines (one per 2, 3, ... 9 on a log axis) are left out: they add clutter
    without helping to read a value.
    """
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color=GRID_COLOUR, linewidth=0.5)
    ax.set_axisbelow(True)


def target_line(ax: Axes, target_recall: float, labelled: bool = True) -> None:
    """Dotted vertical line at the target recall, labelled at the bottom left of the line.

    Args:
        ax: The panel.
        target_recall: Where the line goes.
        labelled: False leaves out the text, for figures that name the target elsewhere
            because their markers can sit where the text would go.
    """
    ax.axvline(target_recall, color=TARGET_LINE_COLOUR, linestyle=":", linewidth=0.9, zorder=1)
    if not labelled:
        return
    ax.annotate(
        f"target {target_recall:.2f}",
        xy=(target_recall, 0.0),
        xycoords=("data", "axes fraction"),
        xytext=(-2, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=FONT_SMALL_PT,
        color=TARGET_LINE_COLOUR,
    )


def recall_axis(ax: Axes) -> None:
    """A recall x axis from 0 to just past 1, with a tick every 0.2.

    The fixed step keeps the same ticks in every figure; matplotlib's automatic choice
    changes with the panel width (0.2 or 0.25).
    """
    ax.set_xlim(0.0, 1.03)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))


def _recall_panel(ax: Axes, rows: list[ResultRow], y_field: str, target_recall: float) -> None:
    """Panels (a) and (b): one main-sweep curve per method against recall."""
    for method in drawing_order():
        sweep = main_sweep(rows, method)
        if sweep:
            draw_curve(ax, sweep, "recall", y_field)
    recall_axis(ax)
    ax.set_yscale("log")
    ax.margins(y=0.08)  # markers at the extremes are not cut by the frame
    low, high = ax.get_ylim()  # the autoscaled limits, margins included
    ax.set_ylim(low * (low / high) ** TARGET_TEXT_ROOM, high)
    plain_log_ticks(ax.yaxis)
    target_line(ax, target_recall)


def _target_panel(ax: Axes, selections: list[Selection], target_recall: float) -> None:
    """Panel (c): the chosen point of every method that reaches the target, labelled.

    Labels start to the right of their points; separate_labels() moves any that overlap
    once the figure's layout is final.
    """
    order = {method: i for i, method in enumerate(drawing_order())}
    for selection in sorted(selections, key=lambda s: order[s.method]):
        row = selection.chosen
        if row is None:
            continue
        _plot_points(ax, [row.memory_mb], [row.qps], row.method, is_noisy(row))
        label = ax.annotate(
            f"{METHOD_STYLES[row.method].label}\n{setting_text(row)}",
            xy=(row.memory_mb, row.qps),
            xytext=(LABEL_GAP_PT, 0),
            textcoords="offset points",
            va="center",
            fontsize=FONT_SMALL_PT,
        )
        label.set_gid(POINT_LABEL_GID)
        # Left out of the layout, so moving a label later cannot change the panel sizes.
        label.set_in_layout(False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.35, y=0.25)  # room for the labels on log axes
    plain_log_ticks(ax.xaxis)
    plain_log_ticks(ax.yaxis)
    missing = [METHOD_STYLES[s.method].label for s in selections if s.chosen is None]
    text = "Never reach the target: " + (", ".join(missing) if missing else "none")
    ax.text(0.02, 0.03, text, transform=ax.transAxes, fontsize=FONT_SMALL_PT, va="bottom")


@dataclass(frozen=True)
class BuildBar:
    """One bar of panel (d): one built index.

    Attributes:
        label: Bar label, e.g. "LSH 256 bits" or "HNSW".
        method: Method name (colour).
        train_seconds: Training time.
        add_seconds: Adding time.
    """

    label: str
    method: str
    train_seconds: float
    add_seconds: float


def build_bars(rows: list[ResultRow], lsh_bits: tuple[int, ...] | None = None) -> list[BuildBar]:
    """One bar per built index, in METHOD_ORDER.

    A rebuild knob (LSH nbits) gives one index per value, so one bar per value. Every other
    method builds one index and all its rows carry the same build times, so its first
    main-sweep row stands for it. Times are the measured ones, also for exact (no index: its
    add time is the copy of the vectors).

    Args:
        rows: All rows of a run.
        lsh_bits: If given, only these LSH code lengths get a bar (both variants), so a
            printed panel stays readable; None keeps every code length.

    Returns:
        The bars, top to bottom.
    """
    bars = []
    for method in METHOD_ORDER:
        sweep = sorted(main_sweep(rows, method), key=lambda row: row.knob_value)
        if not sweep:
            continue
        label = METHOD_STYLES[method].label
        if MAIN_KNOB[method] == "nbits":  # LSH, centred or not: one build per code length
            bars.extend(BuildBar(f"{label} {row.knob_value} bits", method, row.train_seconds,
                                 row.add_seconds) for row in sweep
                        if lsh_bits is None or row.knob_value in lsh_bits)  # fmt: skip
        else:
            bars.append(BuildBar(label, method, sweep[0].train_seconds, sweep[0].add_seconds))
    return bars


def format_build_label(train_seconds: float, add_seconds: float) -> str:
    """The "train + add = total s" text of a bar, every number with the same decimals.

    The decimals give the total three significant figures (at most 4 decimals); a part that
    rounds to zero at that precision is written "0".

    Args:
        train_seconds: Training time.
        add_seconds: Adding time.

    Returns:
        E.g. "0 + 23.6 = 23.6 s" or "0.0029 + 0.0089 = 0.0118 s".
    """
    total = train_seconds + add_seconds
    if total <= 0:
        return "0 + 0 = 0 s"
    decimals = min(4, max(0, 2 - math.floor(math.log10(total))))

    def number(value: float) -> str:
        text = f"{value:.{decimals}f}"
        return "0" if float(text) == 0 else text

    return f"{number(train_seconds)} + {number(add_seconds)} = {number(total)} s"


def _build_panel(ax: Axes, bars: list[BuildBar]) -> None:
    """Panel (d): stacked horizontal bars, train solid and add hatched, labelled with times."""
    # First bar at the top: y positions count down, so the axis itself is not inverted.
    positions = list(range(len(bars) - 1, -1, -1))
    for y, bar in zip(positions, bars, strict=True):
        colour = METHOD_STYLES[bar.method].colour
        ax.barh(y, bar.train_seconds, height=BAR_HEIGHT, color=colour, edgecolor=colour)
        ax.barh(y, bar.add_seconds, left=bar.train_seconds, height=BAR_HEIGHT, color="white",
                edgecolor=colour, hatch=HATCH, linewidth=0.6)  # fmt: skip
        text = format_build_label(bar.train_seconds, bar.add_seconds)
        if bar.method == "exact":
            text = "no index: " + text
        ax.annotate(text, xy=(bar.train_seconds + bar.add_seconds, y), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=FONT_SMALL_PT)  # fmt: skip
    ax.set_yticks(positions, [bar.label for bar in bars])
    longest = max(bar.train_seconds + bar.add_seconds for bar in bars)
    ax.set_xlim(0.0, BAR_LABEL_ROOM * longest if longest > 0 else 1.0)
    ax.grid(False, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor="#888888", edgecolor="#888888", label="train"),
            Patch(facecolor="white", edgecolor="#888888", hatch=HATCH, label="add"),
        ],
        loc="upper right",
        frameon=False,
    )


def _method_legend(fig: Figure, rows: list[ResultRow], titled: bool = True) -> None:
    """One legend for the whole figure: methods in the run, plus the hollow-marker meaning.

    The run description is the legend's title, so title and legend are one block that the
    layout engine places above the panels (a separate suptitle would overlap the legend).

    Args:
        fig: The figure.
        rows: Rows of the run (or of several runs: every method present gets an entry).
        titled: False leaves out the run description, for the report, whose caption has it.
    """
    handles = []
    for method in METHOD_ORDER:
        if main_sweep(rows, method):
            style = METHOD_STYLES[method]
            handles.append(Line2D([], [], color=style.colour, marker=style.marker,
                                  markersize=_marker_size(style.marker), label=style.label,
                                  linestyle=style.linestyle,
                                  linewidth=LINE_WIDTH_PT))  # fmt: skip
    handles.append(Line2D([], [], color="#4D4D4D", marker="o", markerfacecolor="white",
                          linestyle="none", markersize=MARKER_SIZE_PT,
                          markeredgewidth=EDGE_PT,
                          label="hollow = noisy timing"))  # fmt: skip
    # "outside" makes the constrained layout reserve room for the legend above the panels.
    # Without the title the legend is the widest element, so the report uses two rows; a
    # run with many methods (SIFT, with uncentred LSH) needs two rows in any case.
    one_row = titled and len(handles) <= MAX_LEGEND_ROW
    ncol = len(handles) if one_row else (len(handles) + 1) // 2
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol, frameon=False,
               handlelength=1.8, title=run_title(rows) if titled else None,
               title_fontproperties={"size": FONT_TITLE_PT})  # fmt: skip


def factor_rows(rows: list[ResultRow]) -> list[ResultRow]:
    """The rows of the re-rank factor sweep (not part of the main figure).

    Args:
        rows: All rows of a run.

    Returns:
        ivf_pq_rerank rows whose knob is rerank_factor; empty if the run has none.
    """
    return [r for r in rows if r.method == RERANK_METHOD and r.knob_name == RERANK_FACTOR_KNOB]


def run_note(rows: list[ResultRow]) -> str:
    """How QPS and build times were obtained, for the figure note.

    Args:
        rows: All rows of the run.

    Returns:
        The sentence for a merged run (D63) or for a single run.
    """
    first = rows[0]
    if isinstance(first, MergedRow):
        return (f"QPS and build times: median of {first.n_runs} runs; hollow = the {first.n_runs} "
                "run medians differ by more than 10%.")  # fmt: skip
    return "Build times: single measurement."


def draw_main_figure(
    rows: list[ResultRow],
    selections: list[Selection],
    target_recall: float,
    figure_note: str | None = None,
    size_in: tuple[float, float] = MAIN_FIGURE_SIZE_IN,
    report: bool = False,
    lsh_bits: tuple[int, ...] | None = None,
) -> Figure:
    """The brief's four panels (section 3.6) for one run.

    Args:
        rows: All rows of the run.
        selections: select_all(rows, target_recall), the same list the summary prints.
        target_recall: Target recall for the dotted lines and panel (c).
        figure_note: An extra line for the note under the panels, e.g. that SIFT 1M is a
            single run (D66); taken from the run's env.json.
        size_in: Width and height in inches; the report draws at the printed size, so the
            fonts keep their size on the page.
        report: True leaves out the run title and the note under the panels, because the
            report's caption carries both.
        lsh_bits: LSH code lengths shown in panel (d); None shows all. Without a filter the
            figure grows in height until every bar has BAR_PITCH_IN of room.

    Returns:
        The figure.
    """
    with plot_rc():
        bars = build_bars(rows, lsh_bits)
        extra_in = max(0.0, len(bars) * BAR_PITCH_IN - BUILD_PANEL_IN) if not report else 0.0
        fig = Figure(figsize=(size_in[0], size_in[1] + extra_in), layout="constrained")
        # The extra height goes to the bottom row only, where panel (d) is.
        ratios = [BUILD_PANEL_IN, BUILD_PANEL_IN + extra_in]
        (ax_a, ax_b), (ax_c, ax_d) = fig.subplots(2, 2, height_ratios=ratios)
        k = rows[0].k

        _recall_panel(ax_a, rows, "qps", target_recall)
        style_axes(ax_a, "(a) Speed vs accuracy\nup and right is better",
                    f"recall@{k}", "queries per second (log)")  # fmt: skip
        _recall_panel(ax_b, rows, "memory_mb", target_recall)
        style_axes(ax_b, "(b) Memory vs accuracy\ndown and right is better",
                    f"recall@{k}", "index size, MB (log)")  # fmt: skip
        _target_panel(ax_c, selections, target_recall)
        style_axes(ax_c, f"(c) Fastest setting with recall@{k} >= {target_recall:.2f}\n"
                    "up and left is better", "index size, MB (log)",
                    "queries per second (log)")  # fmt: skip
        _build_panel(ax_d, bars)
        threads = rows[0].build_threads
        plural = "" if threads == 1 else "s"
        style_axes(ax_d, "(d) Build time (train + add)\nshorter is better",
                    f"seconds ({threads} build thread{plural})", "")  # fmt: skip

        _method_legend(fig, rows, titled=not report)
        if report:
            separate_labels(fig, ax_c)
            return fig
        note = ("Curves show each method's main sweep. "
                "Memory: in-RAM index size, MB = 10^6 bytes.\n" + run_note(rows))  # fmt: skip
        extra = factor_rows(rows)
        if extra:
            note += (f"\nIVF+PQ+rerank's rerank-factor sweep ({extra[0].fixed_knobs}) "
                     "is left out here; it has its own figure.")  # fmt: skip
        if figure_note:
            note += f"\n{figure_note}"
        # A figure-level x label is placed by the layout engine, so the note never overlaps.
        fig.supxlabel(note, x=0.01, ha="left", fontsize=FONT_SMALL_PT, multialignment="left")
        separate_labels(fig, ax_c)
    return fig


def draw_recall_row(
    runs: list[list[ResultRow]], target_recall: float, size_in: tuple[float, float]
) -> Figure:
    """Panel (a) of several runs side by side, with one shared method legend (report only).

    Args:
        runs: Rows of each run, left to right.
        target_recall: Drawn as the dotted vertical line.
        size_in: Width and height in inches, the printed size.

    Returns:
        The figure.
    """
    with plot_rc():
        fig = Figure(figsize=size_in, layout="constrained")
        axes = fig.subplots(1, len(runs), squeeze=False)[0]
        for ax, rows in zip(axes, runs, strict=True):
            _recall_panel(ax, rows, "qps", target_recall)
            first = rows[0]
            style_axes(ax, f"{first.dataset}, n={first.n:,}", f"recall@{first.k}", "")
        axes[0].set_ylabel("queries per second (log)")
        _method_legend(fig, [row for rows in runs for row in rows], titled=False)
    return fig


def draw_factor_figure(rows: list[ResultRow]) -> Figure | None:
    """Recall vs QPS of the re-rank factor sweep at its fixed nprobe, points labelled.

    Args:
        rows: All rows of a run.

    Returns:
        The figure, or None if the run has no factor sweep.
    """
    sweep = factor_rows(rows)
    if not sweep:
        return None
    with plot_rc():
        fig = Figure(figsize=FACTOR_FIGURE_SIZE_IN, layout="constrained")
        ax = fig.subplots()
        draw_curve(ax, sweep, "recall", "qps")
        # Large factors sit almost on top of each other (recall saturates), so labels
        # alternate right and left of their points.
        for i, row in enumerate(sorted(sweep, key=lambda r: r.knob_value)):
            right = i % 2 == 0
            ax.annotate(f"{row.knob_value}", xy=(row.recall, row.qps),
                        xytext=(5 if right else -5, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center",
                        fontsize=FONT_SMALL_PT)  # fmt: skip
        ax.set_yscale("log")
        ax.margins(x=0.08, y=0.15)
        plain_log_ticks(ax.yaxis)
        first = rows[0]
        style_axes(ax, f"IVF+PQ+rerank, {first.dataset} n={first.n:,}, {sweep[0].fixed_knobs}\n"
                    "labels = rerank factor; up and right is better",
                    f"recall@{first.k}", "queries per second (log)")  # fmt: skip
        ax.legend(handles=[Line2D([], [], color="#4D4D4D", marker="o", markerfacecolor="white",
                                  linestyle="none", markersize=MARKER_SIZE_PT,
                                  markeredgewidth=EDGE_PT,
                                  label="hollow = noisy timing")],
                  loc="lower left", frameon=False)  # fmt: skip
    return fig


def save_figure(fig: Figure, stem: Path) -> list[Path]:
    """Write the figure as vector PDF and as PNG.

    The suffix is appended as text, because the stem itself contains a dot
    ("..._target0.90") that Path.with_suffix would treat as a suffix.

    Args:
        fig: The figure.
        stem: Output path without the file extension.

    Returns:
        The PDF and PNG paths.
    """
    paths = [Path(f"{stem}.pdf"), Path(f"{stem}.png")]
    with plot_rc():
        fig.savefig(paths[0])
        fig.savefig(paths[1], dpi=PNG_DPI)
    return paths
