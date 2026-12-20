"""Why the 4096-bit LSH build at SIFT 1M took 131 s (P6b), and the 2.9 s uncentred 64-bit build.

Output saved to docs/p6b_lsh_memory.txt.

Usage:
    uv run python scripts/p6b_lsh_memory.py

FAISS v1.16 encodes all n vectors in one call (IndexFlatCodes::add -> IndexLSH::sa_encode),
and the random projection allocates one float buffer of n x nbits for it (VectorTransform::
apply). At n = 1,000,000 and 4096 bits that is 16.4 GB. A second process samples swap use,
swapouts and this process's resident memory every 0.5 s during each build: a Python thread
would not run while FAISS holds the interpreter lock.

Builds, all with the benchmark's SIFT 1M data, training sample and seeds:
  1. uncentred 64 bits, then centred 64 bits, in a fresh process (nothing large before);
  2. centred 2048 and 4096 bits, one-shot add as in the benchmark;
  3. uncentred 64 bits again, right after the 4096-bit build;
  4. centred 4096 bits added in chunks of 100,000 vectors; codes compared with step 2.
"""

import os
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.app import build_config_from_args, resolve_nlist, spec_from_args  # noqa: E402
from annbench.cli import build_parser  # noqa: E402
from annbench.datasets import load_dataset  # noqa: E402
from annbench.methods.base import AnnMethod  # noqa: E402
from annbench.methods.registry import MethodEntry, method_entries  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p6b_lsh_memory.txt"
CHUNK_ROWS = 100_000
BYTES_PER_GB = 1e9
LINES: list[str] = []

# Runs in its own process: prints elapsed s, swap used MB, swapouts, our RSS MB, every 0.5 s.
SAMPLER = r"""
import re, subprocess, sys, time
pid, start = sys.argv[1], time.perf_counter()
def swapouts():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Swapouts:\s+(\d+)", out).group(1))
while True:
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    rss = subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True).stdout
    print(f"{time.perf_counter() - start:.1f} {used:.0f} {swapouts()} {int(rss or 0) / 1024:.0f}",
          flush=True)
    time.sleep(0.5)
"""


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def timed_build(entry: MethodEntry, nbits: int, xt: np.ndarray, xb: np.ndarray,
                chunk_rows: int | None = None) -> tuple[AnnMethod, float, float, dict[str, float]]:
    """Build one LSH index while the sampler watches memory.

    Args:
        entry: The registry entry (lsh or lsh_uncentred).
        nbits: Code length.
        xt: Training sample.
        xb: Base vectors.
        chunk_rows: None adds all rows in one call (the benchmark before D68); else rows
            per add call.

    Returns:
        The method, train seconds, add seconds, and the memory figures seen during the build.
    """
    sampler = subprocess.Popen([sys.executable, "-c", SAMPLER, str(os.getpid())],
                               stdout=subprocess.PIPE, text=True)  # fmt: skip
    time.sleep(1.0)  # the sampler's first lines describe the state before the build
    method = entry.cls(xb.shape[1], replace(entry.params, nbits=nbits))
    t0 = time.perf_counter()
    method.train(xt)
    t1 = time.perf_counter()
    # Lsh.add chunks by default since D68; one chunk of all rows is the old one-shot add.
    method.add(xb, chunk_rows=xb.shape[0] if chunk_rows is None else chunk_rows)
    t2 = time.perf_counter()
    time.sleep(1.0)
    sampler.terminate()
    samples = [tuple(map(float, line.split())) for line in sampler.communicate()[0].splitlines()]
    swap = [s[1] for s in samples]
    memory = {
        "swap_before_mb": swap[0],
        "swap_peak_mb": max(swap),
        "swapouts": samples[-1][2] - samples[0][2],
        "rss_peak_mb": max(s[3] for s in samples),
    }
    return method, t1 - t0, t2 - t1, memory


def describe(label: str, train_s: float, add_s: float, memory: dict[str, float]) -> None:
    """One report line per build."""
    report(f"   {label:34s} train {train_s:7.3f} s  add {add_s:8.3f} s  "
           f"RSS peak {memory['rss_peak_mb']:7,.0f} MB  swap {memory['swap_before_mb']:6,.0f}"
           f" -> peak {memory['swap_peak_mb']:6,.0f} MB  swapouts {memory['swapouts']:9,.0f}")


def codes_of(method: AnnMethod) -> np.ndarray:
    """The stored codes of an LSH method (behind the centring transform if any)."""
    index = method.faiss_index()
    lsh = faiss.downcast_index(index.index) if isinstance(index, faiss.IndexPreTransform) \
        else index  # fmt: skip
    return faiss.vector_to_array(lsh.codes)


def main() -> None:
    """Run the builds and save the report."""
    args = build_parser().parse_args(["--dataset", "sift1m", "--n", "1000000",
                                      "--n-queries", "1000"])  # fmt: skip
    spec = spec_from_args(args)
    data = load_dataset(spec, args.data_dir)
    entries = method_entries(build_config_from_args(args, resolve_nlist(args)))
    lsh, uncentred = entries["lsh"], entries["lsh_uncentred"]
    xb, xt = data.base, data.train
    n = xb.shape[0]
    ram_gb = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                text=True).stdout) / 2**30  # fmt: skip
    report(f"SIFT n={n:,}, d={xb.shape[1]}, train sample {xt.shape[0]:,}, faiss "
           f"{faiss.__version__}, 1 thread; Mac RAM {ram_gb:.0f} GiB")
    for nbits in (2048, 4096):
        report(f"   one-shot projection buffer at {nbits} bits: n x nbits x 4 bytes = "
               f"{n * nbits * 4 / BYTES_PER_GB:.1f} GB")
    report("columns: train and add wall seconds; this process's peak resident memory; system "
           "swap used before the build -> its peak; pages swapped out during the build "
           "(vm_stat Swapouts)")
    report()

    report("1. fresh process, 64 bits (nothing large built before)")
    describe("uncentred 64 bits", *timed_build(uncentred, 64, xt, xb)[1:])
    describe("centred 64 bits", *timed_build(lsh, 64, xt, xb)[1:])
    report()
    report("2. one-shot add, as in the benchmark")
    describe("centred 2048 bits", *timed_build(lsh, 2048, xt, xb)[1:])
    one_shot, *rest = timed_build(lsh, 4096, xt, xb)
    describe("centred 4096 bits", *rest)
    one_shot_codes = codes_of(one_shot)
    del one_shot
    report()
    report("3. right after the 4096-bit build")
    describe("uncentred 64 bits", *timed_build(uncentred, 64, xt, xb)[1:])
    report()
    report(f"4. add in chunks of {CHUNK_ROWS:,} rows "
           f"(buffer {CHUNK_ROWS * 4096 * 4 / BYTES_PER_GB:.2f} GB)")
    chunked, *rest = timed_build(lsh, 4096, xt, xb, chunk_rows=CHUNK_ROWS)
    describe("centred 4096 bits, chunked", *rest)
    same = np.array_equal(codes_of(chunked), one_shot_codes)
    report(f"   codes identical to the one-shot add: {same} ({one_shot_codes.size:,} bytes)")
    report()
    # ru_maxrss is in bytes on macOS (kilobytes on Linux).
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / BYTES_PER_GB
    report(f"peak resident memory of this process over all builds: {peak_rss_gb:.1f} GB")
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
