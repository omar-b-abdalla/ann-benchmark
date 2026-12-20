"""The style table and MAIN_KNOB cover exactly the registered methods."""

from annbench.methods.registry import BuildConfig, method_entries
from annbench.names import MAIN_KNOB, METHOD_NAMES
from annbench.results import NO_KNOB_NAME
from annbench.style import (
    EDGE_PT,
    HOLLOW_EDGE_PT,
    METHOD_ORDER,
    METHOD_STYLES,
    hollow_edge_pt,
)


def test_style_table_covers_exactly_the_registry() -> None:
    registered = set(method_entries(BuildConfig(nlist=64, seed=0)))
    assert set(METHOD_ORDER) == registered
    assert len(METHOD_ORDER) == len(registered)  # no name listed twice
    assert set(METHOD_STYLES) == registered
    assert set(MAIN_KNOB) == registered == set(METHOD_NAMES)


def test_colour_and_line_style_pairs_and_markers_are_distinct() -> None:
    # Uncentred LSH shares LSH's colour on purpose (D59); its dashed line and marker differ.
    styles = METHOD_STYLES.values()
    assert len({(s.colour, s.linestyle) for s in styles}) == len(METHOD_STYLES)
    assert len({s.marker for s in styles}) == len(METHOD_STYLES)
    shared = [name for name, s in METHOD_STYLES.items() if s.colour == METHOD_STYLES["lsh"].colour]
    assert shared == ["lsh", "lsh_uncentred"]


def test_main_knob_is_the_first_registered_knob() -> None:
    # The drift test of decision 1: names.py repeats a fact that lives in the classes.
    for name, entry in method_entries(BuildConfig(nlist=64, seed=0)).items():
        expected = entry.cls.knob_names[0] if entry.cls.knob_names else NO_KNOB_NAME
        assert MAIN_KNOB[name] == expected, name


def test_only_the_light_ivf_pq_gets_the_thick_hollow_edge() -> None:
    # D52: a thick edge fills the thin plus of IVF+PQ+rerank, so it keeps the normal edge.
    assert hollow_edge_pt("ivf_pq") == HOLLOW_EDGE_PT
    assert hollow_edge_pt("ivf_pq_rerank") == EDGE_PT
    others = [m for m in METHOD_ORDER if m != "ivf_pq"]
    assert all(hollow_edge_pt(m) == EDGE_PT for m in others)
