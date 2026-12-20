"""FAISS run-time settings and facts. Lives in methods/ because only this package imports FAISS."""

import faiss


def set_omp_threads(n_threads: int) -> None:
    """Set FAISS's OpenMP thread count; takes effect at the next FAISS call.

    Args:
        n_threads: Number of OpenMP threads.
    """
    faiss.omp_set_num_threads(n_threads)


def omp_max_threads() -> int:
    """Return FAISS's current OpenMP thread count."""
    return int(faiss.omp_get_max_threads())


def runtime_info() -> dict[str, object]:
    """Facts about the FAISS build and run time, for env.json.

    get_num_gpus() is recorded as evidence about the GPU: this wheel is built with Metal
    support and reports one GPU, but no index is ever moved to it.

    Returns:
        Version, compile options, visible GPUs, the BLAS threshold and the OpenMP count.
    """
    return {
        "faiss_version": faiss.__version__,
        "faiss_compile_options": faiss.get_compile_options().strip(),
        "faiss_num_gpus": int(faiss.get_num_gpus()),
        "faiss_blas_threshold": int(faiss.cvar.distance_compute_blas_threshold),
        "faiss_omp_max_threads": omp_max_threads(),
    }
