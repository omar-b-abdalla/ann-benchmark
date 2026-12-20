"""Thread control at start-up: OpenMP and Accelerate read their thread counts once, at load.

Accelerate (numpy's and FAISS's BLAS on macOS) reads VECLIB_MAXIMUM_THREADS when it is first
loaded, i.e. at the first `import numpy` or `import faiss`; the count cannot change afterwards.
FAISS's OpenMP count can change at run time (annbench/methods/faiss_runtime.py), which is how
build and search get different thread counts.
"""

import os
import sys

THREAD_ENV_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
LIBRARIES_THAT_READ_THEM: tuple[str, ...] = ("numpy", "faiss")


def set_startup_threads(n_threads: int) -> None:
    """Set the thread environment variables, before numpy or faiss is imported (D27).

    Args:
        n_threads: The search thread count (--threads).

    Raises:
        RuntimeError: If numpy or faiss is already imported, because the variables would then
            be silently ignored.
    """
    if n_threads < 1:
        raise ValueError(f"n_threads must be at least 1, got {n_threads}")
    loaded = [name for name in LIBRARIES_THAT_READ_THEM if name in sys.modules]
    if loaded:
        raise RuntimeError(
            f"{loaded} already imported, so thread settings would be ignored; "
            "call set_startup_threads() before importing them"
        )
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(n_threads)


def startup_thread_env() -> dict[str, str | None]:
    """Return the current values of the thread environment variables, for env.json."""
    return {var: os.environ.get(var) for var in THREAD_ENV_VARS}
