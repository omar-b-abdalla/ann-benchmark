"""Turn one results CSV into the figure, the factor figure and the summary file.

Both `benchmark` (at the end of a run) and `benchmark-plot` (on an existing CSV) call
write_outputs, so a regenerated figure is made by exactly the same code as the original.
"""

import json
from pathlib import Path

from annbench.plots import draw_factor_figure, draw_main_figure, save_figure
from annbench.results import read_csv
from annbench.summary import format_summary, select_all


def target_text(target_recall: float) -> str:
    """The target as used in file names: two decimals, more only if needed.

    Args:
        target_recall: Target recall.

    Returns:
        E.g. "0.90", "0.95", or "0.925".
    """
    text = f"{target_recall:.2f}"
    return text if float(text) == target_recall else f"{target_recall:g}"


def read_figure_note(env_path: Path) -> str | None:
    """The run's figure note (benchmark --figure-note, D66), so a redraw keeps it.

    Args:
        env_path: env.json next to the CSV.

    Returns:
        The note, or None if there is no env.json or no note.
    """
    if not env_path.exists():
        return None
    return json.loads(env_path.read_text()).get("figure_note")


def write_outputs(csv_path: Path, target_recall: float) -> list[Path]:
    """Read a results CSV; print the summary; write summary, figure and factor figure.

    Files go next to the CSV. The figure and summary names carry the target recall, because
    panel (c) and the summary depend on it; the factor figure does not.

    Args:
        csv_path: Results CSV, e.g. results/clustered_n100000/clustered_n100000_d128_k10.csv.
        target_recall: Target recall for panel (c) and the summary.

    Returns:
        The files written.

    Raises:
        ValueError: If the CSV has no rows or has columns of another harness version.
    """
    rows = read_csv(csv_path)
    if not rows:
        raise ValueError(f"{csv_path} has no rows")
    figure_note = read_figure_note(csv_path.parent / "env.json")
    selections = select_all(rows, target_recall)
    summary = format_summary(rows, selections, target_recall)
    print(summary, end="")

    stem = csv_path.with_name(f"{csv_path.stem}_target{target_text(target_recall)}")
    summary_path = Path(f"{stem}_summary.txt")
    summary_path.write_text(summary)
    written = [summary_path]
    written += save_figure(draw_main_figure(rows, selections, target_recall, figure_note), stem)
    factor_figure = draw_factor_figure(rows)
    if factor_figure is not None:
        written += save_figure(factor_figure, csv_path.with_name(f"{csv_path.stem}_rerank_factor"))
    return written
