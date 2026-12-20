"""How each method looks in every figure and in which order methods are listed.

One table, read by every plot, so a method has the same colour and marker everywhere.
Colours are Paul Tol's "muted" scheme (colour-blind safe), and every method also has its own
marker shape, so colour is never the only cue.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodStyle:
    """Look of one method.

    Attributes:
        label: Name shown in legends, bars and the summary.
        colour: Hex colour of its line, markers and bars.
        marker: matplotlib marker code.
        linestyle: matplotlib line style of its curve; dashed only for uncentred LSH, which
            shares LSH's colour (D59).
    """

    label: str
    colour: str
    marker: str
    linestyle: str = "-"


# Order of methods in legends, bars and the summary: simplest idea first.
METHOD_ORDER: tuple[str, ...] = (
    "exact",
    "lsh",
    "lsh_uncentred",
    "ivf_flat",
    "ivf_pq",
    "ivf_pq_rerank",
    "hnsw",
)

METHOD_STYLES: dict[str, MethodStyle] = {
    "exact": MethodStyle("Exact", "#4D4D4D", "*"),
    "lsh": MethodStyle("LSH", "#999933", "^"),
    "lsh_uncentred": MethodStyle("LSH uncentred", "#999933", "v", "--"),
    "ivf_flat": MethodStyle("IVF-Flat", "#44AA99", "s"),
    "ivf_pq": MethodStyle("IVF+PQ", "#88CCEE", "D"),
    "ivf_pq_rerank": MethodStyle("IVF+PQ+rerank", "#332288", "P"),
    "hnsw": MethodStyle("HNSW", "#CC6677", "o"),
}

# Font sizes in points. The main figure is printed at its own size (7 in wide, the text width
# of an ACM sigconf page), so these are the sizes on paper; nothing goes below 7 pt.
FONT_SMALL_PT = 7.0
FONT_NORMAL_PT = 7.5
FONT_TITLE_PT = 8.0

MARKER_SIZE_PT = 5.0  # marker diameter, points
STAR_SIZE_PT = 8.0  # the star looks small at the same nominal size
LINE_WIDTH_PT = 1.0
EDGE_PT = 0.9  # marker edge, filled markers
HOLLOW_EDGE_PT = 1.35  # 1.5 x thicker, so the hollow light IVF+PQ diamond stays visible
# Only the light colour needs the thick edge. On the thin dark plus of IVF+PQ+rerank it fills
# the white centre, and a hollow marker then looks filled (D52).
THICK_HOLLOW_EDGE_METHODS: frozenset[str] = frozenset({"ivf_pq"})


def hollow_edge_pt(method: str) -> float:
    """Return the marker edge width, in points, of a hollow (noisy) marker of this method.

    Args:
        method: Registry name of the method.

    Returns:
        HOLLOW_EDGE_PT for the light-coloured methods, EDGE_PT for the others.
    """
    return HOLLOW_EDGE_PT if method in THICK_HOLLOW_EDGE_METHODS else EDGE_PT
GRID_COLOUR = "#DDDDDD"
TARGET_LINE_COLOUR = "#555555"
