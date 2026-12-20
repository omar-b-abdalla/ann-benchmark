"""The registry and names.py list the same methods; lookup by name (D41)."""

from annbench.methods.ivf_pq import IvfPq
from annbench.methods.registry import BuildConfig, method_entries, method_seeds
from annbench.names import METHOD_NAMES


def test_registry_and_names_list_the_same_methods() -> None:
    assert set(method_entries(BuildConfig(nlist=64, seed=0))) == set(METHOD_NAMES)


def test_lookup_by_name_carries_the_build_config() -> None:
    entry = method_entries(BuildConfig(nlist=64, seed=0, pq_m=8))["ivf_pq"]
    assert entry.cls is IvfPq
    assert (entry.params.nlist, entry.params.m) == (64, 8)


def test_pq_methods_share_seeds_with_ivf_flat() -> None:
    entries = method_entries(BuildConfig(nlist=64, seed=3))
    seeds = method_seeds(3)
    assert entries["ivf_flat"].params.seed == seeds.kmeans
    assert entries["ivf_pq"].params.seed == seeds.kmeans
    assert entries["ivf_pq_rerank"].params.pq_seed == entries["ivf_pq"].params.pq_seed
    assert len({seeds.lsh, seeds.kmeans, seeds.pq, seeds.hnsw}) == 4
