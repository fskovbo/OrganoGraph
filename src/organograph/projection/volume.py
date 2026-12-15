"""Sample a 3D fluorescence image along inward surface normals in physical units."""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from organograph.mesh.curvature_mean import vertex_normals


def _outward_mesh(mesh):
    """Validate one closed, coherently wound surface and orient a local copy."""
    v = np.asarray(mesh.v, dtype=float)
    f = np.asarray(mesh.f)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all():
        raise ValueError("mesh.v must be finite XYZ coordinates, shape (N, 3)")
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer):
        raise ValueError("mesh.f must be integer triangle indices, shape (M, 3)")
    if not len(f) or np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("mesh.f contains no faces or out-of-bounds indices")
    f = f.astype(np.int64, copy=False)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    orientation = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    if np.any(counts != 2) or np.any(np.bincount(inverse, weights=orientation) != 0):
        raise ValueError("projection requires a closed, consistently wound manifold mesh")
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                           shape=(len(v), len(v))).tocsr()
    if connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError("projection requires one connected mesh, with no isolated vertices")
    tri = v[f] - v.mean(axis=0)
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    if not np.isfinite(volume) or abs(volume) < 1e-12:
        raise ValueError("mesh has zero or invalid enclosed volume")
    if volume < 0:
        f = f[:, ::-1].copy()
    oriented = SimpleNamespace(v=v, f=f)
    normals = vertex_normals(oriented, outward=False)
    if not np.allclose(np.linalg.norm(normals, axis=1), 1):
        raise ValueError("mesh has undefined vertex normals")
    return oriented, normals


def reduce_surface_profiles(profiles, offsets_um, *, min_depth_um, max_depth_um):
    """Reduce cached normal profiles over the band [minimum, maximum] in µm.

    Endpoints between cached offsets are linearly interpolated only when both
    neighboring samples are observed. Missing intervals are never bridged, and
    no sampling restarts when a band begins beyond the first tissue exit.
    Coverage is observed length / BAND WIDTH, not distance from the surface.
    The returned scalar fields have one entry per surface vertex.
    """
    profiles = np.asarray(profiles)
    offsets = np.asarray(offsets_um, dtype=float)
    if (offsets.ndim != 1 or len(offsets) < 2 or not np.isfinite(offsets).all()
            or np.any(np.diff(offsets) <= 0)):
        raise ValueError("offsets_um must be finite and strictly increasing")
    if profiles.ndim != 2 or profiles.shape[1] != len(offsets):
        raise ValueError("profiles must have shape (vertices, offsets)")
    if np.isinf(profiles).any():
        raise ValueError("profiles may contain NaN for missing data, but not infinity")
    a, b = float(min_depth_um), float(max_depth_um)
    if not np.isfinite([a, b]).all() or not offsets[0] <= a < b <= offsets[-1]:
        raise ValueError("require first offset <= minimum < maximum <= last offset")

    def endpoint(depth):
        right = np.searchsorted(offsets, depth)
        if right < len(offsets) and offsets[right] == depth:
            return profiles[:, right]
        left = right - 1
        fraction = (depth - offsets[left]) / (offsets[right] - offsets[left])
        # A NaN neighbor propagates; do not extend an observed interval into a gap.
        return (1 - fraction) * profiles[:, left] + fraction * profiles[:, right]

    interior = (offsets > a) & (offsets < b)
    t = np.r_[a, offsets[interior], b]
    values = np.column_stack([endpoint(a), profiles[:, interior], endpoint(b)])
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    observed = count > 0
    result = {key: np.full(len(profiles), np.nan) for key in
              ("max", "mean", "first_depth_um", "last_depth_um", "peak_depth_um")}
    maxima = np.where(valid, values, -np.inf)
    peak = maxima.argmax(axis=1)
    result["max"][observed] = maxima.max(axis=1)[observed]
    result["peak_depth_um"][observed] = t[peak[observed]]
    result["first_depth_um"][observed] = t[valid.argmax(axis=1)[observed]]
    last = len(t) - 1 - valid[:, ::-1].argmax(axis=1)
    result["last_depth_um"][observed] = t[last[observed]]
    weights = (valid[:, :-1] & valid[:, 1:]) * np.diff(t)
    length = weights.sum(axis=1)
    safe = np.where(valid, values, 0.).astype(float)
    integral = (weights * (safe[:, :-1] + safe[:, 1:]) / 2).sum(axis=1)
    mean = np.divide(integral, length, out=np.full(len(length), np.nan), where=length > 0)
    mean[count == 1] = safe[count == 1].sum(axis=1)
    result.update(mean=mean, coverage=length / (b - a), valid_length_um=length,
                  sample_count=count.astype(np.int32), min_depth_um=a, max_depth_um=b)
    return result


def project_volume_to_surface(
    mesh, volume_zyx, *, spacing_zyx, depths_um=(5., 10., 20.),
    origin_xyz=(0., 0., 0.), step_um=0.25, labels_zyx=None, label_id=None,
    batch_vertices=2048, return_profiles=False, direction="inward",
):
    """Project normal-line samples onto the corresponding surface vertex.

    Coordinates: mesh and origin are XYZ in µm; image arrays and spacing are
    ZYX. Voxel index (0,0,0) has physical center ``origin_xyz``. Sampling points
    are ``v - t * outward_normal`` by default. For an enclosed lumen choose
    direction="outward" to sample into tissue and stop on lumen reentry.
    Returned normals always point out of the enclosed volume.

    Intensities use trilinear interpolation, including fractional results from
    integer images. Samples outside the image or on the wrong side of
    the surface are missing. Each line stops permanently on crossing back. If labels are supplied,
    only the requested organoid is retained (nearest-neighbor label sampling):
    skip a possible initial gap between mesh and label, then stop at the first
    missing/mismatched sample after entry. Thus rays do not resume beyond a
    lumen, mask gap, or separate tissue component. The label is not modified.

    Returns arrays shaped (number of requested depths, number of vertices):
    ``max``, ``mean``, ``coverage``, ``valid_length_um``, ``sample_count``,
    ``first_depth_um``, ``last_depth_um``, and ``peak_depth_um``. Mean is a
    trapezoidal line integral divided by the observed line length. A single
    observed sample has that sample's mean and zero measured length. Completely
    unobserved values stay NaN, with zero coverage/count. Coverage is observed
    contiguous length / requested depth, not a biological confidence score.

    This is a normal-line projection, not a volume-weighted closest-surface
    integral. Normals can converge in narrow/curved regions; thick layers may
    contain several membranes. Distances are only as accurate as calibration.
    """
    import igl

    if direction not in ("inward", "outward"):
        raise ValueError("direction must be inward or outward")
    sign = 1 if direction == "outward" else -1
    if volume_zyx.ndim != 3 or min(volume_zyx.shape) < 2:
        raise ValueError("volume_zyx must be a nonempty 3D image (each dimension >= 2)")
    spacing = np.asarray(spacing_zyx, dtype=float)
    origin = np.asarray(origin_xyz, dtype=float)
    depths = np.asarray(depths_um, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite spacings")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_xyz must contain three finite coordinates")
    if depths.ndim != 1 or not len(depths) or not np.isfinite(depths).all() or np.any(depths <= 0):
        raise ValueError("depths_um must contain positive finite depths")
    if not np.isfinite(step_um) or step_um <= 0:
        raise ValueError("step_um must be positive and finite")
    if not isinstance(batch_vertices, (int, np.integer)) or batch_vertices < 1:
        raise ValueError("batch_vertices must be a positive integer")
    if labels_zyx is not None:
        if labels_zyx.shape != volume_zyx.shape:
            raise ValueError("labels_zyx must have the same shape as the intensity image")
        if label_id is None or label_id <= 0:
            raise ValueError("a positive label_id is required when labels_zyx is supplied")
    surface, normals = _outward_mesh(mesh)
    # Include every requested endpoint even when depths do not divide step_um.
    offsets = np.unique(np.r_[np.arange(0., depths.max(), step_um), depths])
    profiles = np.full((len(surface.v), len(offsets)), np.nan, dtype=np.float32)
    for start in range(0, len(surface.v), batch_vertices):
        stop = min(start + batch_vertices, len(surface.v))
        points = surface.v[start:stop, None, :] + sign * offsets[None, :, None] * normals[start:stop, None, :]
        coordinates = ((points - origin) / spacing[::-1])[..., ::-1]
        image_shape = np.asarray(volume_zyx.shape)
        in_bounds = ((coordinates >= 0) & (coordinates <= image_shape - 1)).all(axis=-1)
        signed, _, _, _ = igl.signed_distance(
            points.reshape(-1, 3), surface.v, surface.f,
            igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
        )
        on_side = sign * signed.reshape(points.shape[:2]) >= -1e-7
        on_side = np.logical_and.accumulate(on_side, axis=1)
        coords = coordinates.reshape(-1, 3).T
        intensity = map_coordinates(volume_zyx, coords, order=1, mode="constant",
                                     cval=np.nan, prefilter=False, output=np.float32).reshape(points.shape[:2])
        valid = in_bounds & on_side & np.isfinite(intensity)
        if labels_zyx is not None:
            sampled_labels = map_coordinates(labels_zyx, coords, order=0, mode="constant",
                                              cval=0, prefilter=False).reshape(points.shape[:2])
            valid &= sampled_labels == label_id
        entered = np.logical_or.accumulate(valid, axis=1)
        exited = np.logical_or.accumulate(entered & ~valid, axis=1)
        profiles[start:stop] = np.where(valid & ~exited, intensity, np.nan)

    bands = [reduce_surface_profiles(profiles, offsets, min_depth_um=0., max_depth_um=d)
             for d in depths]
    result = {key: np.stack([band[key] for band in bands]) for key in bands[0]
              if key not in ("min_depth_um", "max_depth_um")}
    result.update(depths_um=depths, offsets_um=offsets, normals_xyz=normals)
    if return_profiles:
        result["profiles"] = profiles
    return result
