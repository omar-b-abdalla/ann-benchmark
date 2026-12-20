"""SIFT 1M before and after the chunked LSH add (D68): what changed between the two runs.

Output saved to docs/p6b_d68_compare.txt.

Usage:
    uv run python scripts/p6b_d68_compare.py

Reads the SIFT 1M CSV kept from before D68 (results/archive/p6b/before_d68/), the rerun's CSV and
the merged SIFT 100k CSV; runs no search. D68 changes only how LSH adds its codes, so recall
must be identical at every point; only times can differ. Reported: recall check, LSH build
times, other build times, QPS ratio per method, fastest setting at 0.90 and 0.95, hollow
points under both rules, and the 100k -> 1M scale ratios.
"""

import statistics
import sys
from collections.abc import Callable
from pathlib import Path

from annbench.experiments import scale_lines
from annbench.results import ResultRow, read_csv
from annbench.summary import is_noisy, is_noisy_old_rule, main_sweep, select_all

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "p6b_d68_compare.txt"
CSV_NAME = "sift1m_n1000000_d128_k10.csv"
OLD_CSV = ROOT / "results" / "archive" / "p6b" / "before_d68" / "sift1m_n1000000" / CSV_NAME
NEW_CSV = ROOT / "results" / "sift1m_n1000000" / CSV_NAME
SMALL_CSV = ROOT / "results" / "sift1m_n100000" / "sift1m_n100000_d128_k10.csv"
TARGETS = (0.90, 0.95)
LINES: list[str] = []

# A point is one row: method, knob and the fixed knobs (e.g. rerank factor) together.
Key = tuple[str, str, float, str]


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def by_point(rows: list[ResultRow]) -> dict[Key, ResultRow]:
    """Rows keyed by point, so the two runs can be matched row by row."""
    return {(r.method, r.knob_name, r.knob_value, r.fixed_knobs): r for r in rows}


def methods_of(rows: list[ResultRow]) -> list[str]:
    """Method names in the order they appear in the CSV (the run order)."""
    return list(dict.fromkeys(r.method for r in rows))


def hollow(rows: list[ResultRow], rule: Callable[[ResultRow], bool]) -> list[str]:
    """Main-sweep points flagged by a noise rule, as 'method knob=value'."""
    return [f"{r.method} {r.knob_name}={r.knob_value:g}"
            for m in methods_of(rows) for r in main_sweep(rows, m) if rule(r)]  # fmt: skip


def main() -> None:
    """Compare the two runs and save the report."""
    old_rows, new_rows = read_csv(OLD_CSV), read_csv(NEW_CSV)
    old, new = by_point(old_rows), by_point(new_rows)
    if old.keys() != new.keys():
        raise RuntimeError("the two runs do not have the same points")
    report(f"old: {OLD_CSV.relative_to(ROOT)}")
    report(f"new: {NEW_CSV.relative_to(ROOT)}  ({len(new)} points)")
    same = all(new[key].recall == old[key].recall for key in new)
    report(f"recall identical at every point: {same}")

    report()
    report("LSH builds (train + add), seconds")
    report(f"  {'method':14s} {'nbits':>5s} {'old':>8s} {'new':>8s}")
    for key, row in new.items():
        if row.method.startswith("lsh"):
            report(f"  {row.method:14s} {row.knob_value:5g} {old[key].build_seconds:8.3f}"
                   f" {row.build_seconds:8.3f}")  # fmt: skip

    report()
    report("Other builds (first row of each method), seconds: old -> new")
    for method in methods_of(new_rows):
        if method.startswith("lsh"):
            continue
        key = next(k for k in new if k[0] == method)
        report(f"  {method:14s} {old[key].build_seconds:8.1f} -> {new[key].build_seconds:8.1f}")

    report()
    report("QPS new / old over all rows of a method: median [min, max]")
    for method in methods_of(new_rows):
        ratios = [new[k].qps / old[k].qps for k in new if k[0] == method]
        report(f"  {method:14s} rows={len(ratios):2d}  {statistics.median(ratios):.3f}"
               f" [{min(ratios):.3f}, {max(ratios):.3f}]")  # fmt: skip

    for target in TARGETS:
        report()
        report(f"Fastest setting with recall >= {target:.2f}: QPS old -> new (new/old)")
        olds = {s.method: s for s in select_all(old_rows, target)}
        news = select_all(new_rows, target)
        for sel in news:
            before = olds[sel.method].chosen
            if sel.chosen is None or before is None:
                report(f"  {sel.method:14s} never reaches {target:.2f}")
                continue
            report(f"  {sel.method:14s} {sel.chosen.knob_name}={sel.chosen.knob_value:g}"
                   f"  {before.qps:8,.0f} -> {sel.chosen.qps:8,.0f}"
                   f"  ({sel.chosen.qps / before.qps:.3f})")  # fmt: skip
        fastest = {s.method: s.chosen for s in news if s.chosen is not None}
        flat, rerank = fastest.get("ivf_flat"), fastest.get("ivf_pq_rerank")
        if flat and rerank:
            report(f"  new IVF-Flat / IVF+PQ+rerank: {flat.qps / rerank.qps:.3f}")

    report()
    n_main = sum(len(main_sweep(new_rows, m)) for m in methods_of(new_rows))
    report(f"Hollow main-sweep points ({n_main} per run)")
    for name, rule in (("D61 (current)", is_noisy), ("D45 (old max/min)", is_noisy_old_rule)):
        for tag, rows in (("old", old_rows), ("new", new_rows)):
            points = hollow(rows, rule)
            report(f"  {name:18s} {tag}: {len(points)}  {', '.join(points)}")

    report()
    small_rows = read_csv(SMALL_CSV)
    report(f"Scale ratio QPS(1M) / QPS(100k) at 0.90, merged 100k: {SMALL_CSV.relative_to(ROOT)}")
    olds = {line.method: line for line in scale_lines(small_rows, old_rows, 0.90)}
    for line in scale_lines(small_rows, new_rows, 0.90):
        if line.ratio is None:
            continue
        report(f"  {line.method:14s} {olds[line.method].ratio:.3f} -> {line.ratio:.3f}")

    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
