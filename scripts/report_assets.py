"""Everything the LaTeX report reads from our results: numbers, table bodies and figures (P8).

Usage:
    uv run python scripts/report_assets.py     (also run by `make report`)

Reads results/ (CSVs and env.json), docs/ check outputs and uv.lock; runs no search. Writes
report/generated/: numbers.tex (one macro per number in the text), params_table.tex (the
parameter table) and the report versions of the figures, drawn at their printed size
without the run title, which the caption carries. Then it checks report/report.tex for digits
typed by hand and exits with an error if it finds any.
"""

import json
import sys
from pathlib import Path

from annbench.cli import DEFAULT_TARGET_RECALLS
from annbench.experiment_plots import draw_nlist_figure, draw_scale_figure
from annbench.experiments import full_scan_row, nlist_values, rows_at_nlist, scale_lines
from annbench.plots import draw_main_figure, draw_recall_row, save_figure
from annbench.report_numbers import (
    find_number,
    macro_name,
    numbers_tex,
    spelled,
    stray_digits,
    tex_float,
    tex_int,
)
from annbench.results import MergedRow, ResultRow, read_csv
from annbench.sizing import (
    MIN_POINTS_PER_CENTROID,
    NLIST_PER_SQRT_N,
    TRAIN_POINTS_PER_CENTROID,
)
from annbench.summary import (
    NOISY_CPU_WALL_MIN,
    NOISY_QPS_SPREAD_MAX,
    NOISY_RUN_SPREAD_MAX,
    is_noisy,
    main_sweep,
    select_all,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
OUT = ROOT / "report" / "generated"
REPORT_TEX = ROOT / "report" / "report.tex"
# Upper end of the FAISS wiki's nlist range, 4*sqrt(n) to 16*sqrt(n) ("Guidelines to choose an
# index"); the lower end is our own rule, annbench.sizing.NLIST_PER_SQRT_N.
GUIDELINE_MAX_PER_SQRT_N = 16
TARGET = DEFAULT_TARGET_RECALLS[0]  # the report's target recall; 0.95 is in the summaries

# Printed sizes in inches. An ACM sigconf page has a text width of about 7.0 in and columns of
# about 3.33 in; drawing at the printed size keeps the figure fonts at their design size.
TEXT_WIDTH_IN = 7.0
COLUMN_WIDTH_IN = 3.33
MAIN_SIZE_IN = (TEXT_WIDTH_IN, 5.0)  # below 5.0 the labels of panel (c) touch its title
# LSH code lengths in the report's build-time panel: the shortest, one middle and the longest,
# for both variants; the results/ figure keeps every length.
REPORT_LSH_BITS = (64, 512, 4096)
ROW_SIZE_IN = (TEXT_WIDTH_IN, 2.1)
NLIST_SIZE_IN = (TEXT_WIDTH_IN, 3.0)
SCALE_SIZE_IN = (COLUMN_WIDTH_IN, 2.9)

RUN_NAMES = {  # report label -> results folder; 100k runs are merged, 1M is one run
    "uniform": "uniform_n100000",
    "clustered": "clustered_n100000",
    "sift": "sift1m_n100000",
    "siftMillion": "sift1m_n1000000",
}
RUNS_MERGED = ("run1", "run2", "run3")
NLIST_CSV = RESULTS / "sift1m_n100000" / "nlist" / "sift1m_n100000_d128_k10_nlist.csv"


def run_csv(folder: str, top: Path = RESULTS) -> Path:
    """The CSV of a run folder, e.g. results/uniform_n100000/uniform_n100000_d128_k10.csv."""
    return top / folder / f"{folder}_d128_k10.csv"


def env_of(folder: str) -> dict:
    """The env.json of a single run: run1's for a merged 100k folder (all three are equal)."""
    path = RESULTS / folder / "env.json"
    if folder != RUN_NAMES["siftMillion"]:
        path = RESULTS / "runs" / RUNS_MERGED[0] / folder / "env.json"
    return json.loads(path.read_text())


class Macros:
    """The macros of numbers.tex, filled by the collect functions below."""

    def __init__(self) -> None:
        """Start empty."""
        self.values: dict[str, str] = {}

    def add(self, prefix: str, words: tuple[str, ...], value: str) -> None:
        """Define one macro; a name may be defined only once."""
        name = macro_name(prefix, *words)
        if name in self.values:
            raise ValueError(f"macro {name} defined twice")
        self.values[name] = value

    def num(self, *words: str, value: str) -> None:
        """A number macro, named num followed by the words."""
        self.add("num", words, value)

    def txt(self, *words: str, value: str) -> None:
        """A text macro, named txt followed by the words."""
        self.add("txt", words, value)


def collect_machine(m: Macros) -> None:
    """Hardware and software of the SIFT 1M run (the 100k runs used the same machine)."""
    env = env_of(RUN_NAMES["siftMillion"])
    for folder in ("uniform_n100000", "clustered_n100000", "sift1m_n100000"):
        other = env_of(folder)
        for key in ("cpu_model", "ram_bytes", "faiss_version", "numpy_version", "python", "os"):
            if other[key] != env[key]:
                raise ValueError(f"{folder}: {key} differs from the 1M run")
    m.txt("cpu", value=env["cpu_model"])
    m.num("performance", "cores", value=str(env["performance_cores"]))
    m.num("efficiency", "cores", value=str(env["efficiency_cores"]))
    m.num("ram", "gib", value=tex_int(env["ram_bytes"] // 2**30))
    m.txt("macos", value=find_number(env["os"], r"macOS-([\d.]+)", "env.json os"))
    m.txt("python", value=env["python"])
    m.txt("numpy", value=env["numpy_version"])
    m.txt("faiss", value=env["faiss_version"])
    lock = (ROOT / "uv.lock").read_text()
    m.txt("matplotlib", value=find_number(lock, r'name = "matplotlib"\nversion = "([^"]+)"',
                                          "uv.lock"))  # fmt: skip
    power = env["power"]
    if power["source"] != "AC Power" or power["low_power_mode"]:
        raise ValueError(f"1M run power state is not mains with Low Power Mode off: {power}")


def collect_protocol(m: Macros, rows: dict[str, list[ResultRow]]) -> None:
    """Threads, repetition, the noise rules, the cpu/wall check and the Python overhead."""
    env = env_of(RUN_NAMES["siftMillion"])
    m.num("search", "threads", value=str(env["search_threads"]))
    m.num("build", "threads", value=str(env["build_threads"]))
    m.num("repeats", value=str(env["repeats"]))
    m.num("window", "seconds", value=tex_float(env["min_window_seconds"], 1))
    merged = rows["sift"][0]
    if not isinstance(merged, MergedRow):
        raise ValueError("the SIFT 100k CSV is not a merged run")
    m.num("runs", "merged", value=str(merged.n_runs))
    m.txt("runs", "merged", value=spelled(merged.n_runs))
    m.txt("repeats", value=spelled(env["repeats"]))
    m.num("noisy", "cpu", "wall", value=tex_float(NOISY_CPU_WALL_MIN, 2))
    m.num("spread", "percent", value=str(round((NOISY_QPS_SPREAD_MAX - 1) * 100)))
    m.num("run", "spread", "percent", value=str(round((NOISY_RUN_SPREAD_MAX - 1) * 100)))
    # cpu/wall of every single measured row: each run of the 100k targets and the 1M run.
    singles = [run_csv(f, RESULTS / "runs" / r) for r in RUNS_MERGED
               for f in ("uniform_n100000", "clustered_n100000", "sift1m_n100000")]  # fmt: skip
    singles.append(run_csv(RUN_NAMES["siftMillion"]))
    ratios = [row.search_cpu_wall for path in singles for row in read_csv(path)]
    m.num("cpu", "wall", "min", value=tex_float(min(ratios), 2))
    m.num("cpu", "wall", "max", value=tex_float(max(ratios), 2))
    m.num("cpu", "wall", "rows", value=tex_int(len(ratios)))
    m.num("cpu", "wall", "below", value=tex_int(sum(r < NOISY_CPU_WALL_MIN for r in ratios)))
    p2 = (DOCS / "p2_measurements.txt").read_text()
    m.num("overhead", "us", value=find_number(p2, r"raw index\.search\s+([\d.]+) us",
                                              "p2_measurements.txt"))  # fmt: skip
    # How much of the fastest measured query the fixed overhead is (main sweeps, all runs).
    fastest = max((r for run in rows.values() for method in {r.method for r in run}
                   for r in main_sweep(run, method)), key=lambda r: r.qps)  # fmt: skip
    fastest_us = 1e6 / fastest.qps
    overhead_us = float(m.values["numOverheadUs"])
    m.num("fastest", "us", value=tex_float(fastest_us, 1))
    m.num("overhead", "share", "percent", value=str(round(100 * overhead_us / fastest_us)))
    shares = [overhead_us * row.qps / 1e6 for run in rows.values()
              for row in chosen_at(run, TARGET).values() if row is not None]  # fmt: skip
    m.num("overhead", "share", "target", "percent", value=str(round(100 * max(shares))))
    note = env["figure_note"]
    m.num("between", "run", "percent", value=find_number(note, r"up to ~(\d+)%", "figure_note"))


def collect_datasets(m: Macros) -> None:
    """Sizes, query counts, the clustered generator and the ground-truth check."""
    small = env_of("sift1m_n100000")["dataset_metadata"]
    large = env_of(RUN_NAMES["siftMillion"])["dataset_metadata"]
    clustered = env_of("clustered_n100000")["dataset_metadata"]
    m.num("n", value=tex_int(small["n"]))
    m.num("n", "million", value=tex_int(large["n"]))
    m.num("d", value=str(small["d"]))
    m.num("queries", value=tex_int(small["n_queries"]))
    m.num("clusters", value=str(clustered["n_clusters"]))
    m.num("intrinsic", "dim", value=str(clustered["intrinsic_dim"]))
    m.num("cluster", "noise", value=str(clustered["noise"]))
    m.num("k", value=str(read_csv(run_csv("sift1m_n100000"))[0].k))
    check = (DOCS / "p6b_gt_check.txt").read_text()
    for words, n in ((("million",), "1,000,000"), (("hundred", "k"), "100,000")):
        # (?s): the block spans lines, from "n=...:" to its "explained by ties" count.
        block = find_number(check, rf"(?s)(n={n}:.*?explained by ties: \d+)", "p6b_gt_check.txt")
        for word, pattern in (("compared", r"queries compared: (\d+)"),
                              ("differing", r"lists differing: (\d+)"),
                              ("ties", r"explained by ties: (\d+)")):  # fmt: skip
            value = int(find_number(block, pattern, f"p6b_gt_check.txt, n={n}"))
            m.num("gt", word, *words, value=tex_int(value))


def collect_build(m: Macros) -> list[str]:
    """Build parameters at 100k and 1M and the knob ranges; returns the table body rows."""
    small = env_of("sift1m_n100000")
    large = env_of(RUN_NAMES["siftMillion"])
    for folder in ("uniform_n100000", "clustered_n100000"):
        if env_of(folder)["build_config"] != small["build_config"]:
            raise ValueError(f"{folder}: build parameters differ from SIFT 100k")
    bs, bl = small["build_config"], large["build_config"]
    rows = read_csv(run_csv(RUN_NAMES["siftMillion"]))
    m.num("nlist", value=tex_int(bs["nlist"]))
    m.num("nlist", "million", value=tex_int(bl["nlist"]))
    m.num("train", value=tex_int(small["dataset_metadata"]["train_size"]))
    m.num("train", "million", value=tex_int(large["dataset_metadata"]["train_size"]))
    m.num("nlist", "per", "sqrt", value=str(NLIST_PER_SQRT_N))
    m.num("train", "per", "centroid", value=str(TRAIN_POINTS_PER_CENTROID))
    m.num("min", "per", "centroid", value=str(MIN_POINTS_PER_CENTROID))
    m.num("pq", "m", value=str(bs["pq_m"]))
    m.num("pq", "bits", value=str(bs["pq_nbits"]))
    m.num("pq", "centroids", value=tex_int(2 ** bs["pq_nbits"]))
    m.num("pq", "bytes", value=str(bs["pq_m"] * bs["pq_nbits"] // 8))
    m.num("vector", "bytes", value=str(rows[0].d * 4))  # float32 values
    m.num("pq", "sub", "dim", value=str(rows[0].d // bs["pq_m"]))
    m.num("rerank", "factor", value=str(bs["rerank_factor"]))
    m.num("rerank", "nprobe", value=tex_int(bs["rerank_nprobe"]))
    m.num("rerank", "nprobe", "million", value=tex_int(bl["rerank_nprobe"]))
    m.num("hnsw", "m", value=str(bs["hnsw_m"]))
    m.num("hnsw", "efc", value=str(bs["hnsw_ef_construction"]))
    # In-RAM size of the IVFPQ precomputed table: nlist x m x 256 floats of 4 bytes (D39).
    for words, b in ((("hundred", "k"), bs), (("million",), bl)):
        table_mb = b["nlist"] * b["pq_m"] * 2 ** b["pq_nbits"] * 4 / 1e6
        m.num("pq", "table", "mb", *words, value=tex_float(table_mb, 1))

    def knob_range(method: str, knob: str) -> tuple[int, int]:
        values = [r.knob_value for r in rows if r.method == method and r.knob_name == knob]
        return min(values), max(values)

    lsh = knob_range("lsh", "nbits")
    ef = knob_range("hnsw", "efSearch")
    factor = knob_range("ivf_pq_rerank", "rerank_factor")
    m.num("lsh", "bits", "min", value=tex_int(lsh[0]))
    m.num("lsh", "bits", "max", value=tex_int(lsh[1]))
    if (REPORT_LSH_BITS[0], REPORT_LSH_BITS[-1]) != lsh:
        raise ValueError(f"REPORT_LSH_BITS {REPORT_LSH_BITS} must start and end at {lsh}")
    m.num("lsh", "bits", "shown", value=tex_int(REPORT_LSH_BITS[1]))
    m.num("ef", "search", "min", value=tex_int(ef[0]))
    m.num("ef", "search", "max", value=tex_int(ef[1]))
    m.num("factor", "min", value=tex_int(factor[0]))
    m.num("factor", "max", value=tex_int(factor[1]))
    m.num("nprobe", "min", value=tex_int(knob_range("ivf_flat", "nprobe")[0]))
    nl = nlist_values(read_csv(NLIST_CSV))
    for word, value in zip(("small", "middle", "large"), nl, strict=True):
        m.num("nlist", "exp", word, value=tex_int(value))

    # Parameter table body: method & parameter & 100k & 1M & knob swept & reason.
    def row(*cells: str) -> str:
        return " & ".join(cells) + r" \\"

    return [
        row("Exact", "none", "", "", "none", "Baseline for recall and speed."),
        row("LSH", "centring", "on", "on", r"bits \numLshBitsMin--\numLshBitsMax{} (rebuild)",
            r"Subtract the training mean so hyperplanes split the data."),
        row("IVF-Flat", "cells nlist", r"\numNlist", r"\numNlistMillion",
            r"nprobe \numNprobeMin--nlist",
            r"About $\numNlistPerSqrt\sqrt{n}$, a power of two \cite{faisswiki}."),
        row("", "training sample", r"\numTrain", r"\numTrainMillion", "",
            r"\numTrainPerCentroid{} points per centroid \cite{faisswiki}; shared by all IVF "
            r"methods."),
        row("IVF+PQ", r"$m \times$ bits", r"$\numPqM \times \numPqBits$",
            r"$\numPqM \times \numPqBits$", "nprobe",
            r"\numPqBytes-byte codes; \numPqSubDim{} dimensions per sub-quantizer."),
        row("IVF+PQ+rerank", "rerank factor", r"\numRerankFactor", r"\numRerankFactor",
            r"nprobe; factor \numFactorMin--\numFactorMax",
            r"Default; the factor sweep shows its trade-off."),
        row("HNSW", "$M$, efConstruction", r"\numHnswM, \numHnswEfc",
            r"\numHnswM, \numHnswEfc", r"efSearch \numEfSearchMin--\numEfSearchMax",
            r"$M$ in the paper's upper range, for high $d$ and recall \cite{malkov2020hnsw}; "
            r"efConstruction chosen by a recall check."),
    ]  # fmt: skip


def collect_results(m: Macros, rows: dict[str, list[ResultRow]]) -> None:
    """Numbers the captions use now; Results and Discussion add theirs when the notes arrive."""
    m.num("target", value=tex_float(TARGET, 2))
    million = rows["siftMillion"]
    chosen = {s.method: s.chosen for s in select_all(million, TARGET)}
    flat, rerank = chosen["ivf_flat"], chosen["ivf_pq_rerank"]
    if flat is None or rerank is None:
        raise ValueError("IVF-Flat or IVF+PQ+rerank misses the target at 1M")
    m.num("million", "flat", "qps", value=tex_int(round(flat.qps)))
    m.num("million", "rerank", "qps", value=tex_int(round(rerank.qps)))
    gap = abs(flat.qps / rerank.qps - 1) * 100
    m.num("million", "tie", "percent", value=str(round(gap)))
    points = [r for method in chosen for r in main_sweep(million, method)]
    m.num("million", "hollow", value=str(sum(is_noisy(r) for r in points)))
    m.num("million", "points", value=str(len(points)))

    # Figure 2: each 100k dataset's speed-up over the exact scan at the target.
    for label in ("uniform", "clustered", "sift"):
        picked = {s.method: s.chosen for s in select_all(rows[label], TARGET)}
        exact = picked.pop("exact")
        reached = {method: row for method, row in picked.items() if row is not None}
        best = max(reached.values(), key=lambda row: row.qps)
        m.num(label, "best", "over", "exact", value=tex_float(best.qps / exact.qps, 1))
        for method, word in (("ivf_flat", "flat"), ("hnsw", "hnsw")):
            if method in reached:
                ratio = reached[method].qps / exact.qps
                m.num(label, word, "over", "exact", value=tex_float(ratio, 2))

    # Figure 3: IVF-Flat's full scan at the smallest and largest cell count.
    nlist_rows = read_csv(NLIST_CSV)
    counts = nlist_values(nlist_rows)
    for word, nlist in (("small", counts[0]), ("large", counts[-1])):
        full = full_scan_row(nlist_rows, "ivf_flat", nlist)
        if full is None:
            raise ValueError(f"nlist={nlist}: IVF-Flat has no full-scan row")
        m.num("nlist", "full", "scan", "qps", word, value=tex_int(round(full.qps)))

    # Figure 4: QPS kept at the target when n grows from 100k to 1M.
    for line in scale_lines(rows["sift"], million, TARGET):
        if line.ratio is not None:
            word = {"exact": "exact", "ivf_flat": "flat", "ivf_pq_rerank": "rerank",
                    "hnsw": "hnsw"}[line.method]  # fmt: skip
            m.num("scale", word, value=tex_float(line.ratio, 3 if word == "exact" else 2))


def chosen_at(rows: list[ResultRow], target: float) -> dict[str, ResultRow | None]:
    """Each method's fastest main-sweep row at the target recall (None if never reached)."""
    return {s.method: s.chosen for s in select_all(rows, target)}


def sig3(value: float) -> str:
    """Three significant figures, as the notes write measured times (13.5, 120)."""
    return tex_float(value, max(0, 3 - len(str(int(value)))))


def collect_notes(m: Macros, rows: dict[str, list[ResultRow]]) -> None:
    """Numbers of the Results and Discussion sections, answer by answer."""
    small, million = rows["sift"], rows["siftMillion"]
    m.txt("small", value=f"{small[0].n // 1000}k")
    m.txt("large", value=f"{million[0].n // 1_000_000}M")
    m.num("size", "factor", value=str(million[0].n // small[0].n))
    at = {label: chosen_at(run, TARGET) for label, run in rows.items()}
    high = DEFAULT_TARGET_RECALLS[1]

    # Answer 1: uniform against structured data; the distance-ratio diagnostic.
    uni = at["uniform"]
    m.num("uniform", "exact", "qps", value=tex_int(round(uni["exact"].qps)))
    m.num("uniform", "flat", "qps", value=tex_int(round(uni["ivf_flat"].qps)))
    m.num("uniform", "flat", "recall", value=tex_float(uni["ivf_flat"].recall, 2))
    m.num("uniform", "flat", "nprobe", value=tex_int(uni["ivf_flat"].knob_value))
    m.num("uniform", "hnsw", "qps", value=tex_int(round(uni["hnsw"].qps)))
    for method, word in (("ivf_flat", "flat"), ("hnsw", "hnsw")):
        ratio = at["sift"][method].qps / at["sift"]["exact"].qps
        m.num("sift", word, "times", "exact", value=tex_float(ratio, 0))
    ratios = (DOCS / "p8_distance_ratio.txt").read_text()
    for name, word in (("uniform", "uniform"), ("clustered", "clustered"), ("sift1m", "sift")):
        value = find_number(ratios, rf"{name} .*k-th neighbor ([\d.]+)", "p8_distance_ratio.txt")
        m.num("ratio", word, value=tex_float(float(value), 2))

    # Answer 2: LSH's ceiling, size and speed at the longest code.
    for label in ("uniform", "clustered", "sift", "siftMillion"):
        best = max(main_sweep(rows[label], "lsh"), key=lambda r: r.recall)
        m.num("lsh", "best", label, value=tex_float(best.recall, 2))
    for label, word in (("sift", "sift"), ("siftMillion", "million")):
        best = max(main_sweep(rows[label], "lsh_uncentred"), key=lambda r: r.recall)
        m.num("lsh", "uncentred", "best", word, value=tex_float(best.recall, 2))
    longest = max(main_sweep(million, "lsh"), key=lambda r: r.knob_value)
    m.num("lsh", "code", "bytes", value=tex_int(longest.knob_value // 8))
    m.num("million", "lsh", "qps", value=tex_int(round(longest.qps)))
    m.num("million", "exact", "qps", value=tex_int(round(at["siftMillion"]["exact"].qps)))
    p3 = (DOCS / "p3_investigation.txt").read_text()
    m.num("lsh", "angle", "ceiling", value=tex_float(float(find_number(
        p3, r"\n\s+sift1m\s+([\d.]+)\s+[\d.]+\n", "p3_investigation.txt")), 2))  # fmt: skip
    m.num("lsh", "ceiling", "n", value=find_number(
        p3, r"LSH ceiling: rank the base by cosine, n=([\d,]*\d)", "p3_investigation.txt"
    ).replace(",", "{,}"))  # fmt: skip

    # Answer 3: cell counts. Shares and fastest settings from the nlist CSV, times from P6b.
    nlist_rows = read_csv(NLIST_CSV)
    for word, nlist in zip(("small", "middle", "large"), nlist_values(nlist_rows), strict=True):
        at_nlist = rows_at_nlist(nlist_rows, nlist)
        flat = chosen_at(at_nlist, TARGET)["ivf_flat"]
        # The fastest setting at the target is also the fewest cells that reach it.
        sweep = sorted(main_sweep(at_nlist, "ivf_flat"), key=lambda r: r.knob_value)
        if next(r for r in sweep if r.recall >= TARGET) is not flat:
            raise ValueError(f"nlist={nlist}: fastest setting is not the fewest probed cells")
        m.num("nlist", "best", "nprobe", word, value=tex_int(flat.knob_value))
        m.num("nlist", "best", "qps", word, value=tex_int(round(flat.qps)))
        m.num("nlist", "full", "scan", "us", word, value=tex_int(round(1e6 / full_scan_row(
            nlist_rows, "ivf_flat", nlist).qps)))  # fmt: skip
    split = (DOCS / "p6b_nlist_split.txt").read_text()
    for word, nlist in (("small", 256), ("large", 2048)):
        line = find_number(split, rf"\n(\s+{nlist}\s+[\d.\s%]+)\n", "p6b_nlist_split.txt")
        fields = line.split()  # nlist, vectors/list, full, coarse, share, lists, per list, ns
        m.num("coarse", "us", word, value=sig3(float(fields[3])))
        m.num("vector", "ns", word, value=tex_float(float(fields[7]), 1))
        m.num("list", "length", word, value=tex_int(round(float(fields[1]))))
    m.num("sift", "exact", "us", value=tex_int(round(1e6 / at["sift"]["exact"].qps)))
    # The FAISS guideline's range of cells at n=100k, and what nprobe scans at both sizes.
    root_n = small[0].n ** 0.5
    m.num("guide", "low", value=tex_int(round(NLIST_PER_SQRT_N * root_n)))
    m.num("guide", "high", value=tex_int(round(GUIDELINE_MAX_PER_SQRT_N * root_n)))
    nlist_small, nlist_large = (env_of(f)["build_config"]["nlist"]
                                for f in ("sift1m_n100000", RUN_NAMES["siftMillion"]))  # fmt: skip
    m.num("nlist", "growth", value=str(nlist_large // nlist_small))
    probes = {at[label]["ivf_flat"].knob_value for label in ("sift", "siftMillion")}
    if len(probes) != 1:
        raise ValueError(f"IVF-Flat's chosen nprobe differs between sizes: {probes}")
    nprobe_chosen = probes.pop()
    m.num("flat", "chosen", "nprobe", value=tex_int(nprobe_chosen))
    for word, n, nlist in (("small", small[0].n, nlist_small),
                           ("large", million[0].n, nlist_large)):  # fmt: skip
        scanned = round(n / nlist * nprobe_chosen, -2)  # "about": nearest hundred
        m.num("scanned", word, value=tex_int(int(scanned)))

    # Answer 4: compression and re-ranking.
    for label, word in (("sift", "sift"), ("siftMillion", "million")):
        best = max(main_sweep(rows[label], "ivf_pq"), key=lambda r: r.recall)
        m.num(word, "pq", "best", value=tex_float(best.recall, 2))
    m.num("rerank", "candidates", value=tex_int(
        int(env_of("sift1m_n100000")["build_config"]["rerank_factor"]) * small[0].k))
    factor = [r for r in rows["clustered"] if r.method == "ivf_pq_rerank"
              and r.knob_name == "rerank_factor"]  # fmt: skip
    nprobe = int(factor[0].fixed_knobs.split("=")[1])
    flat_same = next(r for r in main_sweep(rows["clustered"], "ivf_flat") if r.knob_value == nprobe)
    m.num("clustered", "factor", "nprobe", value=tex_int(nprobe))
    m.num("clustered", "factor", "best", value=tex_float(max(r.recall for r in factor), 3))
    m.num("clustered", "flat", "same", "nprobe", "recall", value=tex_float(flat_same.recall, 3))
    for method, word in (("ivf_pq", "pq"), ("ivf_pq_rerank", "rerank"), ("ivf_flat", "flat")):
        m.num("sift", word, "mb", value=tex_float(main_sweep(small, method)[0].memory_mb, 1))
    m.num("sift", "flat", "qps", value=tex_int(round(at["sift"]["ivf_flat"].qps)))
    m.num("sift", "rerank", "qps", value=tex_int(round(at["sift"]["ivf_pq_rerank"].qps)))

    # Answer 5: HNSW's speed, memory and build against IVF-Flat's.
    bc = env_of("sift1m_n100000")["build_config"]
    m.num("hnsw", "bottom", "slots", value=str(2 * bc["hnsw_m"]))  # FAISS: 2M links on layer 0
    for label, word in (("clustered", "clustered"), ("sift", "sift"), ("siftMillion", "million")):
        m.num(word, "hnsw", "qps", value=tex_int(round(at[label]["hnsw"].qps)))
    per_vector = main_sweep(million, "hnsw")[0].memory_mb * 1e6 / million[0].n
    m.num("hnsw", "bytes", "per", "vector", value=tex_int(round(per_vector)))
    m.num("hnsw", "link", "bytes", value=tex_int(round(per_vector) - million[0].d * 4))
    p4 = (DOCS / "p4_investigation.txt").read_text()  # P4 storage check, matched in p4_measurements
    m.num("hnsw", "id", "bytes", value=find_number(
        p4, r"neighbors dtype int32 \((\d+) bytes per link\)", "p4_investigation.txt"))  # fmt: skip
    for label, word in (("sift", "sift"), ("siftMillion", "million")):
        builds = {r.method: r.build_seconds for r in rows[label]}
        m.num(word, "hnsw", "build", value=sig3(builds["hnsw"]))
        m.num(word, "flat", "build", value=tex_float(builds["ivf_flat"], 1))
    builds_small = {r.method: r.build_seconds for r in small}
    builds_large = {r.method: r.build_seconds for r in million}
    m.num("hnsw", "build", "ratio", value=tex_float(builds_large["hnsw"] / builds_small["hnsw"], 0))

    # Answer 6: scale. Percent kept at 0.90, recall at the chosen efSearch, ratios at 0.95.
    for line in scale_lines(small, million, TARGET):
        if line.ratio is not None and line.method != "exact":
            word = {"ivf_flat": "flat", "ivf_pq_rerank": "rerank", "hnsw": "hnsw"}[line.method]
            m.num("scale", word, "percent", value=str(round(100 * line.ratio)))
    for line in scale_lines(small, million, high):
        if line.ratio is not None and line.method != "exact":
            word = {"ivf_flat": "flat", "ivf_pq_rerank": "rerank", "hnsw": "hnsw"}[line.method]
            m.num("scale", word, "high", value=tex_float(line.ratio, 2))
    m.num("high", "target", value=tex_float(high, 2))
    hnsw_small, hnsw_large = at["sift"]["hnsw"], at["siftMillion"]["hnsw"]
    if hnsw_small.knob_value != hnsw_large.knob_value:
        raise ValueError("HNSW's chosen efSearch differs between 100k and 1M")
    m.num("hnsw", "chosen", "ef", value=tex_int(hnsw_small.knob_value))
    m.num("sift", "hnsw", "recall", value=tex_float(hnsw_small.recall, 3))
    m.num("million", "hnsw", "recall", value=tex_float(hnsw_large.recall, 3))


def write_figures(rows: dict[str, list[ResultRow]]) -> list[Path]:
    """Report versions of the figures, drawn from the CSVs at their printed size."""
    million = rows["siftMillion"]
    written = save_figure(draw_main_figure(million, select_all(million, TARGET), TARGET,
                                           size_in=MAIN_SIZE_IN, report=True,
                                           lsh_bits=REPORT_LSH_BITS),
                          OUT / "fig_sift_million")  # fmt: skip
    trio = [rows["uniform"], rows["clustered"], rows["sift"]]
    written += save_figure(draw_recall_row(trio, TARGET, ROW_SIZE_IN), OUT / "fig_recall_row")
    nlist_rows = read_csv(NLIST_CSV)
    written += save_figure(draw_nlist_figure(nlist_rows, TARGET, NLIST_SIZE_IN, titled=False),
                           OUT / "fig_nlist")  # fmt: skip
    written += save_figure(draw_scale_figure(rows["sift"], million, TARGET, SCALE_SIZE_IN,
                                             titled=False), OUT / "fig_scale")  # fmt: skip
    return written


def main() -> int:
    """Write numbers, table body and figures; then check report.tex for typed numbers."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {label: read_csv(run_csv(folder)) for label, folder in RUN_NAMES.items()}
    macros = Macros()
    collect_machine(macros)
    collect_protocol(macros, rows)
    collect_datasets(macros)
    table = collect_build(macros)
    collect_results(macros, rows)
    collect_notes(macros, rows)
    (OUT / "numbers.tex").write_text(numbers_tex(macros.values))
    # The whole tabular: \input inside an alignment would break the rule after it.
    tabular = [r"\begin{tabular}{llrrlp{6.2cm}}", r"\toprule",
               r"Method & Parameter & $n=\numN$ & $n=\numNMillion$ & Knob swept & Reason \\",
               r"\midrule", *table, r"\bottomrule", r"\end{tabular}"]  # fmt: skip
    (OUT / "params_table.tex").write_text("\n".join(tabular) + "\n")
    figures = write_figures(rows)
    print(f"wrote {len(macros.values)} macros, the parameter table and {len(figures)} figure "
          f"files to {OUT.relative_to(ROOT)}")  # fmt: skip
    if REPORT_TEX.exists():
        stray = stray_digits(REPORT_TEX.read_text())
        for number, line in stray:
            print(f"report.tex:{number}: digit typed by hand: {line}", file=sys.stderr)
        if stray:
            return 1
        print("report.tex: no digits typed by hand")
    return 0


if __name__ == "__main__":
    sys.exit(main())
