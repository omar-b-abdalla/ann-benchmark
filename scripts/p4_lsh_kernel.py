"""P4 part 0: is the LSH slowdown at 1024 bits a cache effect or a change of Hamming kernel?

Output saved to docs/p4_lsh_kernel.txt.

Usage:
    uv run python scripts/p4_lsh_kernel.py

At n=5,000 every code array is small (5,000 x 256 bytes = 1.25 MB at 2048 bits), so it stays
in on-chip cache for every code length. If time per stored code still jumps between 512 and
1024 bits here, the jump is not caused by the cache. The timing protocol is the benchmark's:
one query per call, one untimed warm-up pass, 5 timed passes, median.
"""

import sys
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
from annbench.datasets import DatasetSpec, load_dataset  # noqa: E402
from annbench.methods.lsh import Lsh, LshParams  # noqa: E402
from annbench.methods.registry import method_seeds  # noqa: E402
from annbench.timing import measure_qps  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p4_lsh_kernel.txt"
NBITS = (256, 384, 512, 576, 768, 1024, 2048)  # 48, 72, 96 bytes use the generic kernel
SIZES = (5_000, 100_000)
N_QUERIES = 1_000
K = 10
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def main() -> None:
    """Time LSH search per stored code at each code length, at a small and a large n."""
    lsh_seed = method_seeds(0).lsh
    report("LSH search time per query per stored code, uniform data, 1 thread, single query")
    report("     n  nbits  code bytes  codes MB  us/query  ns/code  ns/code vs 512 bits")
    for n in SIZES:
        spec = DatasetSpec("uniform", n, N_QUERIES, 128, 0, min(n, 65_536))
        data = load_dataset(spec)
        per_code: dict[int, float] = {}
        for nbits in NBITS:
            method = Lsh(128, LshParams(nbits=nbits, seed=lsh_seed))
            method.train(data.train)
            method.add(data.base)
            result = measure_qps(method.search, data.queries, K, repeats=5)
            us_per_query = 1e6 / result.qps_median
            per_code[nbits] = 1e3 * us_per_query / n
            report(f"{n:>7,d}  {nbits:5d}  {nbits // 8:10d}  {n * nbits / 8 / 2**20:8.2f}"
                   f"  {us_per_query:8.1f}  {per_code[nbits]:7.2f}"
                   f"  {per_code[nbits] / per_code.get(512, per_code[nbits]):8.2f}")  # fmt: skip
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
