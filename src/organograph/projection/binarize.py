"""Local, area-weighted contrast and binary masks for scalar mesh fields."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from organograph.mesh.curvature_mean import vertex_areas_barycentric


def local_surface_statistics(
    mesh, values, *, radius_um=8., percentiles=(10., 90.),
    min_valid_area_fraction=.5, min_valid_vertices=10, batch_vertices=64,
):
    """Area-weighted percentiles in mesh-edge shortest-path neighborhoods.

    Distances sum physical edge lengths, approximating intrinsic distance on
    the surface; spatially close but topologically separate folds do not mix.
    Each neighborhood includes its center and all vertices at distance <= radius.
    Barycentric vertex areas prevent dense tessellation from dominating the
    percentile estimates. Quantiles interpolate at cumulative weight midpoints.

    NaN values are excluded, never replaced with zero. Statistics are computed
    only at observed vertices, and require both sufficient observed area (as a
    fraction of the full neighborhood area) and enough observed neighbors.
    Original values and geometry are never changed. Neighborhoods can include
    observed data on either side of missing samples; missing centers stay NaN.
    The batch bound limits the dense shortest-path temporary to batch_vertices
    times the number of mesh vertices, rather than a full all-pairs matrix.
    """
    v, f, values = np.asarray(mesh.v, dtype=float), np.asarray(mesh.f), np.asarray(values, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("mesh.v must contain finite XYZ vertices")
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or not np.issubdtype(f.dtype, np.integer)
            or np.any(f < 0) or np.any(f >= len(v))):
        raise ValueError("mesh.f must contain valid triangle indices")
    if values.shape != (len(v),) or np.isinf(values).any() or np.any(values < 0):
        raise ValueError("values must contain one nonnegative intensity or NaN per vertex")
    q = np.asarray(percentiles, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all() or not 0 <= q[0] < 50 < q[1] <= 100:
        raise ValueError("percentiles must satisfy 0 <= low < 50 < high <= 100")
    if not np.isfinite(radius_um) or radius_um <= 0:
        raise ValueError("radius_um must be positive and finite")
    if not np.isfinite(min_valid_area_fraction) or not 0 < min_valid_area_fraction <= 1:
        raise ValueError("min_valid_area_fraction must be in (0, 1]")
    for name, value in (("min_valid_vertices", min_valid_vertices), ("batch_vertices", batch_vertices)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    triangles = v[f]
    if np.any(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                     triangles[:, 2] - triangles[:, 0]), axis=1) <= 0):
        raise ValueError("mesh has a degenerate triangle")
    area = vertex_areas_barycentric(mesh)
    if np.any(area <= 0):
        raise ValueError("mesh has isolated or zero-area vertices")
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    graph = coo_matrix((np.r_[lengths, lengths],
                        (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(len(v), len(v))).tocsr()
    observed = np.isfinite(values)
    low, median, high = (np.full(len(v), np.nan) for _ in range(3))
    fractions = np.full(len(v), np.nan)
    counts = np.zeros(len(v), dtype=np.int32)
    centers = np.flatnonzero(observed)
    for start in range(0, len(centers), batch_vertices):
        ids = centers[start:start + batch_vertices]
        distances = dijkstra(graph, directed=True, indices=ids, limit=float(radius_um))
        for i, distance in zip(ids, distances):
            neighborhood = np.flatnonzero(np.isfinite(distance))
            valid = neighborhood[observed[neighborhood]]
            counts[i] = len(valid)
            fractions[i] = area[valid].sum() / area[neighborhood].sum()
            if len(valid) < min_valid_vertices or fractions[i] < min_valid_area_fraction:
                continue
            order = np.argsort(values[valid], kind="stable")
            samples, weights = values[valid][order], area[valid][order]
            cumulative = (np.cumsum(weights) - .5 * weights) / weights.sum()
            low[i], median[i], high[i] = np.interp([q[0] / 100, .5, q[1] / 100], cumulative, samples)
    return dict(local_low=low, local_median=median, local_high=high,
                observed_area_fraction=fractions, observed_neighbor_count=counts,
                vertex_area_um2=area, radius_um=float(radius_um), percentiles=q,
                min_valid_area_fraction=float(min_valid_area_fraction),
                min_valid_vertices=int(min_valid_vertices))


def binarize_local_contrast(values, statistics, *, threshold_fraction=.5, min_relative_contrast=.1):
    """Binary local contrast: I > low + fraction * (high - low).

    `fraction` ranges from 0 to 1; larger values retain only brighter ridges.
    Require (high-low) / local_median >= min_relative_contrast, in addition to
    nonzero local spread. This suppresses nearly uniform regions without
    forcing a fixed fraction of every neighborhood to foreground. Uniform
    regions become 0, even when the contrast floor is zero. Missing/insufficient
    support remains NaN. Ties at the threshold become 0.

    Returns binary (float32: 0/1/NaN), threshold, normalized local contrast
    (I-low)/(high-low), relative_contrast and low_contrast diagnostics. This is
    membrane-candidate evidence, not completed cell boundaries or cell labels.
    """
    values = np.asarray(values, dtype=float)
    low, median, high = (np.asarray(statistics[key], dtype=float)
                         for key in ("local_low", "local_median", "local_high"))
    if (values.ndim != 1 or any(x.shape != values.shape for x in (low, median, high))
            or np.isinf(values).any() or np.any(values < 0)):
        raise ValueError("values and statistics must have matching per-vertex shapes; intensities are nonnegative or NaN")
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction <= 1:
        raise ValueError("threshold_fraction must be in [0, 1]")
    if not np.isfinite(min_relative_contrast) or min_relative_contrast < 0:
        raise ValueError("min_relative_contrast must be nonnegative and finite")
    supported = np.isfinite(values) & np.isfinite(low) & np.isfinite(median) & np.isfinite(high)
    span = high - low
    if np.any(supported & ((low > median) | (median > high) | (low < 0))):
        raise ValueError("local percentiles must be nonnegative and ordered")
    threshold = low + threshold_fraction * span
    relative = np.divide(span, np.maximum(median, np.finfo(float).tiny),
                         out=np.full(values.shape, np.nan), where=supported)
    nonflat = supported & (span > 32 * np.finfo(float).eps * np.maximum(np.abs(low), np.abs(high)))
    contrast = np.divide(values - low, span, out=np.full(values.shape, np.nan), where=nonflat)
    enough_contrast = nonflat & (relative >= min_relative_contrast)
    binary = np.full(values.shape, np.nan, dtype=np.float32)
    binary[supported] = ((values > threshold) & enough_contrast)[supported]
    return dict(binary=binary, threshold=threshold, normalized_contrast=contrast,
                relative_contrast=relative, low_contrast=supported & ~enough_contrast,
                threshold_fraction=float(threshold_fraction), min_relative_contrast=float(min_relative_contrast))
