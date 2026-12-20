"""Per-method choice at the target recall, the noisy-timing rule, and the printed summary.

Panel (c) of the figure and the printed summary both call select_all(), so the point a
method gets in the figure is always the setting the summary names.
"""

from collections.abc import Callable
from dataclasses import dataclass

from annbench.names import MAIN_KNOB
from annbench.results import NO_KNOB_NAME, MergedRow, ResultRow
from annbench.style import METHOD_ORDER, METHOD_STYLES

# Within one run (D61): a row's timing is "noisy" if the process was often not running during
# the timed repeats, or if the second-fastest and the second-slowest repeat differ by more than
# 10 percent (changed from fastest vs slowest, D45, after the 20k data of P6a).
NOISY_CPU_WALL_MIN = 0.95
NOISY_QPS_SPREAD_MAX = 1.10
# Across runs (D63): a merged point is noisy if its run medians differ by more than 10 percent.
NOISY_RUN_SPREAD_MAX = 1.10


def is_noisy_within_run(row: ResultRow) -> bool:
    """The within-run rule (D61), for a single-run row or for any run of a merged row.

    The spread test ignores the fastest and the slowest repeat: one unlucky repeat of five does
    not move the median. It is written as a product, not a ratio: in floating point 110 / 100
    is 1.1000000000000001, which would flag a row exactly on the limit.

    Args:
        row: One result row.

    Returns:
        For a single-run row: search_cpu_wall < 0.95 or qps_second_fastest > 1.10 x
        qps_second_slowest. For a merged row: whether this rule flagged it in any run.
    """
    if isinstance(row, MergedRow):
        return row.noisy_runs > 0
    return (
        row.search_cpu_wall < NOISY_CPU_WALL_MIN
        or row.qps_second_fastest > NOISY_QPS_SPREAD_MAX * row.qps_second_slowest
    )


def is_noisy(row: ResultRow) -> bool:
    """Whether a row's reported QPS should be distrusted: the rule behind hollow markers.

    A merged row (D63) uses the between-run rule, because between-run variation was the larger
    noise in P6a; a single-run row uses the within-run rule (D61).

    Args:
        row: One result row.

    Returns:
        True if the row is drawn hollow and noted in the summary.
    """
    if isinstance(row, MergedRow):
        return row.qps_run_max > NOISY_RUN_SPREAD_MAX * row.qps_run_min
    return is_noisy_within_run(row)


def is_noisy_old_rule(row: ResultRow) -> bool:
    """The D45 rule (fastest vs slowest repeat), kept so counts can be reported under both.

    Args:
        row: One single-run result row.

    Returns:
        True if search_cpu_wall < 0.95 or qps_max > 1.10 * qps_min.
    """
    return (
        row.search_cpu_wall < NOISY_CPU_WALL_MIN
        or row.qps_max > NOISY_QPS_SPREAD_MAX * row.qps_min
    )


def noise_count_lines(plotted: list[ResultRow], chosen: list[ResultRow]) -> list[str]:
    """The flag-count lines of the summary: the hollow-marker rule and its companion rule.

    Merged runs: hollow = between-run rule, companion = within-run rule in any run. Single
    runs: hollow = within-run rule (D61), companion = old max/min rule (D45).

    Args:
        plotted: Main-sweep rows of panels (a) and (b).
        chosen: Rows chosen for panel (c).

    Returns:
        Two lines of text.
    """
    def counts(rule: Callable[[ResultRow], bool]) -> str:
        in_ab, in_c = sum(map(rule, plotted)), sum(map(rule, chosen))
        return (f"{in_ab} of {len(plotted)} main-sweep points in panels (a) and (b); "
                f"{in_c} of {len(chosen)} points in panel (c)")  # fmt: skip

    if plotted and isinstance(plotted[0], MergedRow):
        runs = plotted[0].n_runs
        return [
            f"Hollow markers (run medians differ by more than 10% across {runs} runs): "
            + counts(is_noisy),
            "Within-run rule (D61) flagged in at least one run: " + counts(is_noisy_within_run),
        ]
    return [
        "Noisy timing (hollow markers): " + counts(is_noisy),
        "Under the old max/min rule (D45): " + counts(is_noisy_old_rule),
    ]


def main_sweep(rows: list[ResultRow], method: str) -> list[ResultRow]:
    """The rows of one method's main sweep, in file order.

    The main sweep is the one over the method's first knob (MAIN_KNOB). For ivf_pq_rerank
    this keeps the nprobe sweep and leaves out the rerank_factor sweep, so the two are never
    mixed in a curve or in the selection.

    Args:
        rows: All rows of a run.
        method: Method name.

    Returns:
        That method's main-sweep rows; empty if the method is not in the run.
    """
    knob = MAIN_KNOB[method]
    return [row for row in rows if row.method == method and row.knob_name == knob]


@dataclass(frozen=True)
class Selection:
    """What one method achieves at the target recall.

    Attributes:
        method: Method name.
        chosen: Fastest main-sweep row with recall >= target, or None if no row reaches it.
        best: Main-sweep row with the highest recall (reported when chosen is None).
    """

    method: str
    chosen: ResultRow | None
    best: ResultRow


def select_fastest(rows: list[ResultRow], method: str, target_recall: float) -> Selection:
    """Pick a method's fastest main-sweep setting that reaches the target recall.

    Ties in QPS go to the higher recall, then to the smaller knob value, so the choice never
    depends on row order.

    Args:
        rows: All rows of a run.
        method: Method name; it must have at least one main-sweep row.
        target_recall: Recall a row must reach (>=).

    Returns:
        The selection.

    Raises:
        ValueError: If the method has no main-sweep rows.
    """
    sweep = main_sweep(rows, method)
    if not sweep:
        raise ValueError(f"no {MAIN_KNOB[method]} rows for {method}")
    reaching = [row for row in sweep if row.recall >= target_recall]
    chosen = None
    if reaching:
        chosen = max(reaching, key=lambda row: (row.qps, row.recall, -row.knob_value))
    best = max(sweep, key=lambda row: (row.recall, row.qps, -row.knob_value))
    return Selection(method=method, chosen=chosen, best=best)


def select_all(rows: list[ResultRow], target_recall: float) -> list[Selection]:
    """select_fastest for every method present in the run, in METHOD_ORDER.

    Args:
        rows: All rows of a run.
        target_recall: Recall a row must reach.

    Returns:
        One selection per method that has main-sweep rows.
    """
    return [
        select_fastest(rows, method, target_recall)
        for method in METHOD_ORDER
        if main_sweep(rows, method)
    ]


def setting_text(row: ResultRow) -> str:
    """The knob setting of a row as people read it, e.g. "nprobe=16" or "no knob".

    Args:
        row: One result row.

    Returns:
        The text.
    """
    if row.knob_name == NO_KNOB_NAME:
        return "no knob"
    return f"{row.knob_name}={row.knob_value}"


def run_title(rows: list[ResultRow]) -> str:
    """One line describing the run, from the first row's run columns.

    Args:
        rows: All rows of a run (they share these columns).

    Returns:
        E.g. "clustered, n=100,000, d=128, k=10, 1,000 queries, 1 search thread, single".
    """
    row = rows[0]
    threads = "thread" if row.search_threads == 1 else "threads"
    return (
        f"{row.dataset}, n={row.n:,}, d={row.d}, k={row.k}, {row.n_queries:,} queries, "
        f"{row.search_threads} search {threads}, {row.query_mode}-query timing"
    )


def format_summary(rows: list[ResultRow], selections: list[Selection], target_recall: float) -> str:
    """The printed summary: per method, its fastest setting at the target, or that it fails.

    Args:
        rows: All rows of a run (for the title line).
        selections: Output of select_all.
        target_recall: The target used for the selections.

    Returns:
        The summary text, ending with a newline.
    """
    k = rows[0].k
    lines = [
        run_title(rows),
        f"Fastest setting with recall@{k} >= {target_recall:.2f} (main sweep of each method)",
        f"{'method':15s} {'setting':16s} {'recall':>7s} {'QPS':>9s} {'MB':>8s}  note",
    ]
    for selection in selections:
        label = METHOD_STYLES[selection.method].label
        row = selection.chosen
        if row is None:
            best = selection.best
            lines.append(
                f"{label:15s} never reaches {target_recall:.2f}; best recall "
                f"{best.recall:.4f} at {setting_text(best)}"
            )
            continue
        note = "noisy timing, rerun before reporting" if is_noisy(row) else ""
        lines.append(
            f"{label:15s} {setting_text(row):16s} {row.recall:7.4f} {row.qps:9,.0f} "
            f"{row.memory_mb:8.2f}  {note}".rstrip()
        )
    plotted = [row for method in METHOD_ORDER for row in main_sweep(rows, method)]
    chosen = [s.chosen for s in selections if s.chosen is not None]
    lines += noise_count_lines(plotted, chosen)
    return "\n".join(lines) + "\n"
