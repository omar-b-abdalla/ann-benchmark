.PHONY: setup test lint fig-uniform fig-clustered fig-sift100k fig-sift1m fig-nlist fig-scale report zip

# One command per report figure. Defaults are the report sizes; any variable can be set on
# the command line for a quick check, e.g. `make fig-uniform N=20000 NQ=200 W=0.02`.
# Base vectors: synthetic data, SIFT 100k and the nlist experiment; then the SIFT 1M run.
N ?= 100000
N_LARGE ?= 1000000
# Queries, minimum timing window per repeat in seconds (D56; smoke runs may use 0.02, D64),
# target recalls (each gets its own summary and figure, D69).
NQ ?= 1000
W ?= 0.2
TARGETS ?= 0.9 0.95
# Cell counts of the nlist experiment (D58).
NLISTS ?= 256 1024 2048
# Output directory; a quick check can write elsewhere, e.g. RESULTS=results/check.
RESULTS ?= results
# Identical runs merged per 100k figure (D63); each run is kept under $(RESULTS)/runs/run<r>.
RUNS ?= 1 2 3
# Keeps the Mac awake during a run; set KEEP_AWAKE= where caffeinate does not exist.
KEEP_AWAKE ?= caffeinate -i
# Uncentred LSH runs only on SIFT (D59).
SIFT_METHODS = exact lsh lsh_uncentred ivf_flat ivf_pq ivf_pq_rerank hnsw
SINGLE_RUN_NOTE = single run; between-run variation at 100k was up to ~20% (D66)

RUN = $(KEEP_AWAKE) uv run benchmark --n-queries $(NQ) --min-window-seconds $(W) \
	--target-recall $(TARGETS)
MERGE = uv run benchmark-merge
# Last on each merge line: --target-recall takes several values, so CSV paths after it would
# be read as recalls.
MERGE_TARGETS = --target-recall $(TARGETS)
# $(call csv,<run dir name>,<results dir>): e.g. results/clustered_n100000/..._d128_k10.csv.
csv = $(2)/$(1)/$(1)_d128_k10.csv
# $(call run_csvs,<run dir name>): the CSV of every run under $(RESULTS)/runs.
run_csvs = $(foreach r,$(RUNS),$(call csv,$(1),$(RESULTS)/runs/run$(r)))

setup:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check .

fig-uniform:
	for r in $(RUNS); do $(RUN) --results-dir $(RESULTS)/runs/run$$r \
		--dataset uniform --n $(N) || exit 1; done
	$(MERGE) $(call run_csvs,uniform_n$(N)) --out $(call csv,uniform_n$(N),$(RESULTS)) $(MERGE_TARGETS)

fig-clustered:
	for r in $(RUNS); do $(RUN) --results-dir $(RESULTS)/runs/run$$r \
		--dataset clustered --n $(N) || exit 1; done
	$(MERGE) $(call run_csvs,clustered_n$(N)) --out $(call csv,clustered_n$(N),$(RESULTS)) $(MERGE_TARGETS)

fig-sift100k:
	for r in $(RUNS); do $(RUN) --results-dir $(RESULTS)/runs/run$$r \
		--dataset sift1m --n $(N) --methods $(SIFT_METHODS) || exit 1; done
	$(MERGE) $(call run_csvs,sift1m_n$(N)) --out $(call csv,sift1m_n$(N),$(RESULTS)) $(MERGE_TARGETS)

# One run, one build thread like every other run (D23); the figure says it is a single run.
fig-sift1m:
	$(RUN) --results-dir $(RESULTS) --dataset sift1m --n $(N_LARGE) \
		--methods $(SIFT_METHODS) --figure-note "$(SINGLE_RUN_NOTE)"

NLIST_CSV = sift1m_n$(N)/nlist/sift1m_n$(N)_d128_k10_nlist.csv
fig-nlist:
	for r in $(RUNS); do $(KEEP_AWAKE) uv run python scripts/exp_nlist.py \
		--results-dir $(RESULTS)/runs/run$$r --dataset sift1m --n $(N) --n-queries $(NQ) \
		--min-window-seconds $(W) --target-recall $(TARGETS) --nlists $(NLISTS) || exit 1; done
	$(MERGE) --no-figures $(foreach r,$(RUNS),$(RESULTS)/runs/run$(r)/$(NLIST_CSV)) \
		--out $(RESULTS)/$(NLIST_CSV) $(MERGE_TARGETS)
	uv run python scripts/exp_nlist.py --replot $(RESULTS)/$(NLIST_CSV) --target-recall $(TARGETS)

# Reads the merged SIFT 100k CSV and the single SIFT 1M CSV; runs no search.
fig-scale:
	uv run python scripts/exp_scale.py $(call csv,sift1m_n$(N),$(RESULTS)) \
		$(call csv,sift1m_n$(N_LARGE),$(RESULTS)) --target-recall $(TARGETS) \
		--out-dir $(RESULTS)/scale

# The report: numbers, table body and figures from results/ (no search), then LaTeX.
# Needs every fig-* target's results. pdflatex runs three times so that citations and
# references settle; the last line prints the page count from the LaTeX log.
PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX ?= bibtex
report:
	uv run python scripts/report_assets.py
	cd report && $(PDFLATEX) report.tex > /dev/null || (tail -40 report.log; exit 1)
	cd report && $(BIBTEX) report > /dev/null || (cat report.blg; exit 1)
	cd report && $(PDFLATEX) report.tex > /dev/null && $(PDFLATEX) report.tex > /dev/null
	@grep -o "Output written on report.pdf ([0-9]* pages" report/report.log | sed 's/.*(/report\/report.pdf: /'

# The submission archive: only files tracked in git at HEAD, so data/, results/, caches,
# .venv and untracked local files can never get in. Commit first; uncommitted edits are left out.
zip:
	git archive --format=zip --prefix=cs245-ann-benchmark/ -o code.zip HEAD
	@unzip -l code.zip | tail -1
