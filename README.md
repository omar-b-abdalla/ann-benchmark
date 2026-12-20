# annbench: benchmarking approximate nearest neighbor indexes

CS245 (Databases) course project, KAUST, Fall 2026. By Omar Abdalla.

The course's project description is in [`docs/project-handout.pdf`](docs/project-handout.pdf).

The full write-up is [`report/report.pdf`](report/report.pdf). The headline run, on all of SIFT1M (one million vectors), is in [`results/sift1m_n1000000/`](results/sift1m_n1000000/):

![Recall against speed and memory on SIFT1M](results/sift1m_n1000000/sift1m_n1000000_d128_k10_target0.95.png)

| Method | Fastest setting with recall@10 ≥ 0.95 | Recall@10 | Queries per second | Index size (MB) |
|---|---|---|---|---|
| Exact scan | no knob | 1.000 | 115 | 512 |
| LSH | never reaches 0.95 (best 0.72) | | | |
| IVF-Flat | nprobe = 64 | 0.969 | 4,334 | 522 |
| IVF+PQ | never reaches 0.95 (best 0.58) | | | |
| IVF+PQ + re-ranking | nprobe = 64 | 0.958 | 4,910 | 605 |
| HNSW | efSearch = 64 | 0.982 | 7,217 | 784 |

One thread, one query at a time, 1,000 queries; a single run (between-run variation at 100k vectors was up to about 20%).

## Overview

annbench measures six nearest neighbor search methods on the same data, the same queries
and the same ground truth: an exact scan, LSH with random hyperplanes, IVF-Flat, IVF+PQ,
IVF+PQ with exact re-ranking, and HNSW. For each method it sweeps the search knob from low
recall to near-exact and records recall@k, queries per second (QPS, one query at a time on
one thread), index size in MB and build time (training and adding, separately).

The methods are FAISS indexes, wrapped in `annbench/methods/`. Everything else is our own
code: data generation, ground truth, timing, CSV output, figures and summaries. Every
run writes a CSV, a four-panel figure and a printed summary to `results/`, together with an
`env.json` that records the dataset, n, d, k, seed, thread counts, hardware and library
versions.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and macOS or Linux. uv installs the Python version
and the exact package versions pinned in `uv.lock` into the project's own `.venv`:

```bash
make setup        # same as: uv sync
```

The report (`make report`) also needs `pdflatex` and `bibtex` with the ACM `acmart` class,
for example from TeX Live or BasicTeX.

### SIFT1M data

SIFT1M comes from the TEXMEX corpus (http://corpus-texmex.irisa.fr/): one million
128-dimensional image descriptors, 10,000 queries and the official ground truth. The
download script fetches `sift.tar.gz` (about 168 MB) over anonymous FTP and unpacks it into
`data/sift` (about 577 MB):

```bash
uv run python scripts/download_sift.py --size-only   # print the server's byte size first
uv run python scripts/download_sift.py
```

Uniform and clustered data need no download: they are generated from the `--seed` argument.

## Quick start

```bash
uv run benchmark --n 20000 --n-queries 200 --min-window-seconds 0.02   # about 30 s
uv run benchmark --dataset clustered
uv run benchmark --dataset sift1m --data-dir data/sift --n 1000000
uv run benchmark --methods exact ivf_flat hnsw --k 10 --target-recall 0.95
uv run benchmark --help        # every option: n, queries, d, k, methods, threads, index parameters
```

The default run is uniform data, n=100,000, d=128, k=10, 1,000 queries and one search
thread. The ground truth is our own exact search; it is computed once and cached in
`data/cache`. To redraw the figure and summary of an existing CSV for another target recall,
without searching again:

```bash
uv run benchmark-plot results/clustered_n100000/clustered_n100000_d128_k10.csv --target-recall 0.95
```

## Project structure

- `annbench/`: the benchmark package: data, ground truth, timing, results, figures, command line.
- `annbench/methods/`: one class per method; the only place that uses FAISS.
- `tests/`: unit and smoke tests (pytest).
- `scripts/`: experiment drivers (`exp_nlist.py`, `exp_scale.py`), the SIFT download, and
  `report_assets.py`, which turns `results/` into the report's numbers, table and figures.
- `scripts/p*_*.py`: one-off checks; each writes the `docs/` file of the same name, and
  `report_assets.py` reads specific report numbers from those files.
- `docs/`: the decision log (`DECISIONS.md`) and the outputs of the checks above.
- `report/`: the LaTeX source of the report and its bibliography.
- `data/` and `results/` are created by the runs and are not part of the repository.

## Key results at recall 0.90

Fastest setting of each method that reaches recall@10 >= 0.90, from the summary file that
each command writes (`results/<run>/<run>_d128_k10_target0.90_summary.txt`). QPS is one query
at a time on one thread, on an Apple laptop; other machines give other absolute numbers.

| Dataset | Exact scan QPS | Fastest method at 0.90 | Its QPS | Command |
|---|---|---|---|---|
| Uniform, n=100,000 | 1,267 | IVF-Flat, nprobe=512 | 1,468 | `make fig-uniform` |
| Clustered, n=100,000 | 1,237 | HNSW, efSearch=16 | 32,090 | `make fig-clustered` |
| SIFT, n=100,000 | 1,196 | HNSW, efSearch=32 | 19,963 | `make fig-sift100k` |
| SIFT, n=1,000,000 | 115 | HNSW, efSearch=32 | 12,824 | `make fig-sift1m` |

LSH and plain IVF+PQ never reach 0.90 on any dataset.

## Reproducing the report figures

One command per figure. Every experiment at n=100,000 is run three times (into
`results/runs/run1` to `run3`), and for each setting we report the middle of the three QPS
values. Each of those values is itself the median of five timed repeats. The SIFT 1M run is
done once. Times below were measured on our laptop with the ground truth already cached.

| Command | What it produces | Time |
|---|---|---|
| `make fig-uniform` | uniform data, n=100,000 | 11 min |
| `make fig-clustered` | clustered data, n=100,000 | 9 min |
| `make fig-sift100k` | SIFT, n=100,000, with uncentred LSH | 10 min |
| `make fig-sift1m` | SIFT, n=1,000,000, single run | 21 min |
| `make fig-nlist` | the IVF methods at 256, 1,024 and 2,048 cells, SIFT n=100,000 | 12 min |
| `make fig-scale` | SIFT n=100,000 against n=1,000,000, from the two CSVs above | 2 s |

Each target writes figures and summaries for target recalls 0.90 and 0.95. Any setting can be
changed for a quick check, for example:

```bash
make fig-clustered N=20000 NQ=200 W=0.02 RESULTS=results/check
```

## Report

```bash
make report
```

`make report` reads `results/` (it runs no search), writes every number, the parameter table
and the figures to `report/generated/`, checks that no number in `report/report.tex` was typed
by hand, and builds `report/report.pdf`. It needs the results of all six targets above.

## Tests and lint

```bash
make test         # same as: uv run pytest -q
make lint         # same as: uv run ruff check .
```

## Submission archive

```bash
make zip
```

builds `code.zip` from the files tracked in git (`git archive HEAD`), so data, results,
caches, the virtual environment and other untracked files can never be included.
