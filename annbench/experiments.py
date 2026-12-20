"""Numbers of the two P6 experiments: the cell-count (nlist) study and the 100k-to-1M scaling.

Pure functions over result rows, without matplotlib or faiss, so they are easy to test. The
figures are drawn by annbench.experiment_plots; the scripts in scripts/ tie them together.
"""

import json
import math
from dataclasses import dataclass

from annbench.results import ResultRow
from annbench.style import METHOD_ORDER, METHOD_STYLES
from annbench.summary import Selection, main_sweep, select_fastest, setting_text

NLIST_METHODS: tuple[str, ...] = ("ivf_flat", "ivf_pq", "ivf_pq_rerank")


def nlist_of(row: ResultRow) -> int:
    """The cell count a row was built with, read from its params column (D30).

    Args:
        row: A row of an IVF method.

    Returns:
        nlist.
    """
    return int(json.loads(row.params)["nlist"])


def rows_at_nlist(rows: list[ResultRow], nlist: int) -> list[ResultRow]:
    """The rows built with this cell count.

    Args:
        rows: Rows of the nlist experiment.
        nlist: Cell count.

    Returns:
        The matching rows, in their original order.
    """
    return [row for row in rows if nlist_of(row) == nlist]


def nlist_values(rows: list[ResultRow]) -> list[int]:
    """The cell counts present in the rows, smallest first.

    Args:
        rows: Rows of the nlist experiment.

    Returns:
        Sorted distinct nlist values.
    """
    return sorted({nlist_of(row) for row in rows})


def scanned_fraction(row: ResultRow) -> float:
    """Share of the cells searched, nprobe / nlist; about the share of the database scanned.

    Args:
        row: A row of the nprobe sweep.

    Returns:
        nprobe / nlist, between 0 and 1.
    """
    return row.knob_value / nlist_of(row)


def full_scan_row(rows: list[ResultRow], method: str, nlist: int) -> ResultRow | None:
    """The row of a method with nprobe = nlist: every cell, hence every vector, is searched.

    Args:
        rows: Rows of the nlist experiment.
        method: Method name.
        nlist: Cell count.

    Returns:
        That row, or None when the sweep did not reach nprobe = nlist.
    """
    for row in main_sweep(rows_at_nlist(rows, nlist), method):
        if row.knob_value == nlist:
            return row
    return None


def _ratio_text(value: float | None, reference: float | None) -> str:
    """Return value / reference with two decimals, or "n/a" when either is missing."""
    if value is None or reference is None or reference == 0:
        return "n/a"
    return f"{value / reference:.2f}"


def format_nlist_report(rows: list[ResultRow], target_recall: float) -> str:
    """Text tables of the nlist experiment, one block per cell count.

    Columns per method: index memory; QPS and microseconds per query at nprobe = nlist (all
    vectors scanned, so differences are overhead per list and per vector); QPS relative to
    IVF-Flat at that point; the fastest setting with recall >= target and its QPS relative
    to IVF-Flat's fastest. The two relative columns test the P4 prediction that PQ catches up
    as lists get longer; the microseconds column across blocks tests the P3 hypothesis that
    a full scan gets slower as nlist grows.

    Args:
        rows: Rows of the nlist experiment.
        target_recall: Recall threshold for the fastest-setting columns.

    Returns:
        The report, ready to print.
    """
    lines = [
        f"nlist experiment: {rows[0].dataset}, n={rows[0].n:,}, {rows[0].n_queries} queries, "
        f"k={rows[0].k}, target recall {target_recall:.2f}",
        "full scan = nprobe = nlist; 'vs IVF-Flat' = QPS / IVF-Flat's QPS",
    ]
    header = (f"  {'method':14s} {'MB':>8s} {'full-scan QPS':>13s} {'us/query':>9s} "
              f"{'vs IVF-Flat':>11s}   {'fastest at target':28s} {'vs IVF-Flat':>11s}")  # fmt: skip
    for nlist in nlist_values(rows):
        at_nlist = rows_at_nlist(rows, nlist)
        lines += ["", f"nlist = {nlist}", header]
        flat_full = full_scan_row(rows, "ivf_flat", nlist)
        flat_fast = select_fastest(at_nlist, "ivf_flat", target_recall).chosen
        for method in NLIST_METHODS:
            sweep = main_sweep(at_nlist, method)
            if not sweep:
                continue
            full = full_scan_row(rows, method, nlist)
            fast = select_fastest(at_nlist, method, target_recall).chosen
            full_qps = full.qps if full else None
            fast_ratio = _ratio_text(fast.qps if fast else None,
                                     flat_fast.qps if flat_fast else None)  # fmt: skip
            micro = f"{1e6 / full.qps:9.1f}" if full else f"{'n/a':>9s}"
            if fast is None:
                fast_text = "never reaches the target"
            else:
                fast_text = f"{setting_text(fast)} {fast.recall:.4f} {fast.qps:,.0f}"
            lines.append(
                f"  {METHOD_STYLES[method].label:14s} {sweep[0].memory_mb:8.2f} "
                f"{(f'{full_qps:,.0f}' if full_qps else 'n/a'):>13s} {micro} "
                f"{_ratio_text(full_qps, flat_full.qps if flat_full else None):>11s}   "
                f"{fast_text:28s} "
                f"{fast_ratio:>11s}"
            )
    return "\n".join(lines)


@dataclass(frozen=True)
class ScaleLine:
    """One method at the target recall, at the small and at the large n.

    Attributes:
        method: Method name.
        small: Selection at the small n.
        large: Selection at the large n.
        ratio: QPS(large) / QPS(small) at the target, or None if either size misses it.
    """

    method: str
    small: Selection
    large: Selection
    ratio: float | None


def scale_lines(
    small_rows: list[ResultRow], large_rows: list[ResultRow], target_recall: float
) -> list[ScaleLine]:
    """Compare each method's fastest setting at the target recall between two sizes.

    The setting is chosen separately at each size (select_fastest, as in panel (c)), so the
    ratio is the cost of keeping the same recall, not of keeping the same knob value.

    Args:
        small_rows: Rows of the smaller run.
        large_rows: Rows of the larger run.
        target_recall: Recall threshold.

    Returns:
        One line per method present in both runs, in METHOD_ORDER.
    """
    lines = []
    for method in METHOD_ORDER:
        if not main_sweep(small_rows, method) or not main_sweep(large_rows, method):
            continue
        small = select_fastest(small_rows, method, target_recall)
        large = select_fastest(large_rows, method, target_recall)
        ratio = None
        if small.chosen is not None and large.chosen is not None:
            ratio = large.chosen.qps / small.chosen.qps
        lines.append(ScaleLine(method, small, large, ratio))
    return lines


def _selection_text(selection: Selection) -> str:
    """'setting recall QPS', or the best recall when the target is never reached."""
    if selection.chosen is None:
        return f"never (best {selection.best.recall:.4f})"
    row = selection.chosen
    return f"{setting_text(row)} {row.recall:.4f} {row.qps:,.0f}"


def format_scale_table(lines: list[ScaleLine], target_recall: float) -> str:
    """The scaling table: per method, the fastest setting at both sizes and the QPS ratio.

    Args:
        lines: Output of scale_lines.
        target_recall: Recall threshold, for the heading.

    Returns:
        The table, ready to print.
    """
    first = lines[0]
    n_small, n_large = first.small.best.n, first.large.best.n
    out = [
        f"{first.small.best.dataset}: fastest setting with recall@{first.small.best.k} >= "
        f"{target_recall:.2f} at n={n_small:,} and n={n_large:,}",
        f"ratio = QPS(n={n_large:,}) / QPS(n={n_small:,}); n grows {n_large / n_small:g}x; "
        "settings are chosen at each size",
        f"  {'method':14s} {f'n={n_small:,}':32s} {f'n={n_large:,}':32s} {'ratio':>6s}",
    ]
    for line in lines:
        ratio = "n/a" if line.ratio is None or math.isnan(line.ratio) else f"{line.ratio:.3f}"
        out.append(f"  {METHOD_STYLES[line.method].label:14s} {_selection_text(line.small):32s} "
                   f"{_selection_text(line.large):32s} {ratio:>6s}")  # fmt: skip
    return "\n".join(out)
