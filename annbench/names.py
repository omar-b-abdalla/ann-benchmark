"""Names the command line accepts. No imports, so the CLI can load before numpy and faiss."""

DATASET_NAMES: tuple[str, ...] = ("uniform", "clustered", "sift1m")

METHOD_NAMES: tuple[str, ...] = (
    "exact",
    "lsh",
    "lsh_uncentred",
    "ivf_flat",
    "ivf_pq",
    "ivf_pq_rerank",
    "hnsw",
)

# Methods run when --methods is not given. Uncentred LSH is an extra curve for SIFT only
# (D59), so it runs only when named.
DEFAULT_METHODS: tuple[str, ...] = tuple(name for name in METHOD_NAMES if name != "lsh_uncentred")

# The knob of each method's main sweep: the first entry of its class's knob_names, or "none"
# for a method without a knob (D26). Written here, without importing the method classes, so
# the plotting and summary code never loads faiss; tests/test_style.py checks it against the
# registry.
MAIN_KNOB: dict[str, str] = {
    "exact": "none",
    "lsh": "nbits",
    "lsh_uncentred": "nbits",
    "ivf_flat": "nprobe",
    "ivf_pq": "nprobe",
    "ivf_pq_rerank": "nprobe",
    "hnsw": "efSearch",
}
