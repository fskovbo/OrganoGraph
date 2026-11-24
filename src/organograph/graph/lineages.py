"""Ordered, mutually exclusive lineage calls shared by the two marker panels.

Use the graph's processed binary markers by default. Harmonize proliferation,
drop panel-specific markers, then suppress keys in insertion order using the
CURRENT marker state. The order is part of the versioned biological definition.
"""
import numpy as np

from organograph.io_utils.cells_table import harmonize_markers, enforce_marker_exclusivity

SCHEMA = "crypt_lineages_v1"
EXCLUSIVITY_RULES = {
    "LGR5": ["Chroma", "AldoB", "Agr2", "Serotonin", "Lysozyme"],
    "Chroma": ["Serotonin", "Lysozyme"],
    "AldoB": ["Chroma", "Agr2", "Serotonin", "Lysozyme"],
    "Agr2": ["Chroma", "Serotonin", "Lysozyme"],
    "Serotonin": [],
    "Lysozyme": ["Chroma", "Serotonin"],
    "KI67": ["LGR5", "Chroma", "AldoB", "Agr2", "Serotonin", "Lysozyme"],
}
MARKERS = tuple(EXCLUSIVITY_RULES)
LINEAGES = MARKERS + ("unassigned",)


def assign_lineages(markers_bin, marker_names):
    """Return integer category IDs and exclusive flags; never infer missing calls.

    All seven harmonized markers must be measured. Cells with no positive marker
    receive the final, unassigned category. Vectorizing across cells preserves
    exactly the same result as walking down the dictionary for each cell.
    """
    values = np.asarray(markers_bin)
    names = list(marker_names)
    if values.ndim != 2 or values.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Expected unique marker names and a matching cell-by-marker matrix")
    if not np.isin(values, [0, 1]).all():
        raise ValueError("Binary marker calls must be observed zeros or ones")
    values, names = harmonize_markers(values, names,
        marker_rules={"KI67": ["Cyclin A", "Cyclin D", "KI67"]}, keep_unmapped=True)
    missing = set(MARKERS) - set(names)
    if missing:
        raise ValueError(f"Missing shared markers: {sorted(missing)}")
    # Panel-specific markers are removed BEFORE any lineage exclusivity rule.
    values = values[:, [names.index(name) for name in MARKERS]]
    exclusive = enforce_marker_exclusivity(values, MARKERS,
        exclusivity_rules=EXCLUSIVITY_RULES, ignore_missing=False).astype(bool)
    if (exclusive.sum(axis=1) > 1).any():
        raise ValueError("Ordered lineage rules left multiple assignments")
    labels = np.where(exclusive.any(axis=1), exclusive.argmax(axis=1), len(MARKERS))
    return labels, exclusive


def lineage_composition(labels):
    """Cell counts and fractions, including unassigned; empty crypts have NaNs."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, np.arange(len(LINEAGES))).all():
        raise ValueError("Invalid lineage IDs")
    counts = np.bincount(labels.astype(int), minlength=len(LINEAGES))
    fractions = counts / len(labels) if len(labels) else np.full(len(LINEAGES), np.nan)
    return dict(n_cells=len(labels),
        **{f"count_{name}": int(n) for name, n in zip(LINEAGES, counts)},
        **{f"fraction_{name}": float(x) for name, x in zip(LINEAGES, fractions)})
