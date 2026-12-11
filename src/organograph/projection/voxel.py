"""Scatter raw voxel intensities to their nearest surface vertex."""

import numpy as np
from scipy.spatial import cKDTree

from .volume import _outward_mesh


def project_voxels_to_vertices(
    mesh, volume_zyx, *, spacing_zyx, min_depth_um=3., max_depth_um=5.,
    origin_xyz=(0., 0., 0.), labels_zyx=None, label_id=None, batch_voxels=200_000,
):
    """Assign each eligible voxel center to exactly one closest mesh vertex.

    The band uses Euclidean distance to that vertex, in physical µm. Voxel
    centers must also be INSIDE the closed mesh and, optionally, the requested
    label. Inside/outside uses the mesh winding number, not a tracing direction.
    No vertex normal directs the assignment, and no image interpolation,
    spatial smoothing, hole filling, or resampling of voxel centers is applied.

    Maximum is the largest assigned raw voxel intensity. Mean is the arithmetic
    mean of assigned voxels (all voxels have equal physical volume). These are
    different estimators from the maximum/line mean of a normal profile.
    Empty vertices have NaN intensities and zero count. The returned mean vertex
    and triangle-surface distances expose the discretization in the band rule.

    The TIFF may remain memory-mapped. Only one cropped XY plane and bounded
    batches of voxel coordinates are processed at a time. Input arrays are
    never modified. ZYX voxel index zero has physical XYZ center origin_xyz.
    """
    import igl

    spacing = np.asarray(spacing_zyx, dtype=float)
    origin = np.asarray(origin_xyz, dtype=float)
    if volume_zyx.ndim != 3 or min(volume_zyx.shape) < 1:
        raise ValueError("volume_zyx must be a nonempty 3D image")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite spacings")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_xyz must contain three finite coordinates")
    if not np.isfinite([min_depth_um, max_depth_um]).all() or not 0 <= min_depth_um < max_depth_um:
        raise ValueError("require 0 <= min_depth_um < max_depth_um")
    if not isinstance(batch_voxels, (int, np.integer)) or batch_voxels < 1:
        raise ValueError("batch_voxels must be a positive integer")
    if labels_zyx is not None:
        if labels_zyx.shape != volume_zyx.shape:
            raise ValueError("labels_zyx must have the same shape as the intensity image")
        if label_id is None or label_id <= 0:
            raise ValueError("a positive label_id is required when labels_zyx is supplied")
    surface, _ = _outward_mesh(mesh)
    tree = cKDTree(surface.v)
    n = len(surface.v)
    count = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n)
    maxima = np.full(n, -np.inf)
    vertex_distance_sum, surface_distance_sum = np.zeros(n), np.zeros(n)
    pending, pending_size, candidates = [], 0, 0

    def accumulate():
        nonlocal pending_size
        points, values, owners, distances = (np.concatenate(parts) for parts in zip(*pending))
        signed, _, closest, _ = igl.signed_distance(
            points, surface.v, surface.f, igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
        )
        inside = signed <= 0
        # Fast winding supplies the sign, but its approximate winding factor
        # can perturb the returned magnitude. Measure distance to the returned
        # closest triangle point directly for the geometric diagnostic.
        surface_distance = np.linalg.norm(points - closest, axis=1)
        owners, values, distances = owners[inside], values[inside], distances[inside]
        count[:] += np.bincount(owners, minlength=n)
        sums[:] += np.bincount(owners, weights=values, minlength=n)
        vertex_distance_sum[:] += np.bincount(owners, weights=distances, minlength=n)
        surface_distance_sum[:] += np.bincount(owners, weights=surface_distance[inside], minlength=n)
        np.maximum.at(maxima, owners, values)
        pending.clear()
        pending_size = 0

    # No interior voxel center lies outside the mesh bounding box.
    lower = np.maximum(0, np.ceil((surface.v.min(axis=0) - origin) / spacing[::-1]).astype(int))[::-1]
    upper = np.minimum(np.asarray(volume_zyx.shape)[::-1] - 1,
                       np.floor((surface.v.max(axis=0) - origin) / spacing[::-1]).astype(int))[::-1]
    z_indices = range(lower[0], upper[0] + 1) if np.all(lower <= upper) else ()
    for z in z_indices:
        plane = volume_zyx[z, lower[1]:upper[1] + 1, lower[2]:upper[2] + 1]
        eligible = np.isfinite(plane)
        if labels_zyx is not None:
            eligible &= labels_zyx[z, lower[1]:upper[1] + 1, lower[2]:upper[2] + 1] == label_id
        yy, xx = np.nonzero(eligible)
        candidates += len(xx)
        for start in range(0, len(xx), batch_voxels):
            y, x = yy[start:start + batch_voxels], xx[start:start + batch_voxels]
            points = np.column_stack([x + lower[2], y + lower[1], np.full(len(x), z)])
            points = origin + points * spacing[::-1]
            distances, owners = tree.query(points, distance_upper_bound=np.nextafter(max_depth_um, np.inf))
            selected = (distances >= min_depth_um) & (distances <= max_depth_um)
            if selected.any():
                pending.append((points[selected], np.asarray(plane[y[selected], x[selected]], dtype=float),
                                owners[selected], distances[selected]))
                pending_size += int(selected.sum())
                if pending_size >= batch_voxels:
                    accumulate()
    if pending:
        accumulate()
    maxima[count == 0] = np.nan

    def average(total):
        return np.divide(total, count, out=np.full(n, np.nan), where=count > 0)

    return dict(max=maxima, mean=average(sums), voxel_count=count,
                mean_vertex_distance_um=average(vertex_distance_sum),
                mean_surface_distance_um=average(surface_distance_sum),
                assigned_volume_um3=count * np.prod(spacing),
                voxel_volume_um3=float(np.prod(spacing)), candidate_voxels=candidates,
                assigned_voxels=int(count.sum()), min_depth_um=float(min_depth_um),
                max_depth_um=float(max_depth_um))


def estimate_slice_background(volume_zyx, labels_zyx, *, spacing_zyx,
                              sigma_multiplier=3., sample_stride=3,
                              clearance_um=2., minimum_samples=100):
    """Estimate a configurable signal threshold from label-zero voxels per Z.

    Threshold = background median + sigma_multiplier * 1.4826 * MAD.
    Sample a strided XY grid and exclude points close to any nonzero label.
    Under-supported slices interpolate estimates from supported Z slices;
    at least one supported slice is required. This is a background heuristic,
    not an experimentally calibrated detector of biological membrane signal.
    """
    from scipy.ndimage import distance_transform_edt

    spacing = np.asarray(spacing_zyx, dtype=float)
    if volume_zyx.ndim != 3 or volume_zyx.shape != labels_zyx.shape:
        raise ValueError("intensity and label arrays must have matching ZYX shapes")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite spacings")
    if not isinstance(sample_stride, (int, np.integer)) or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer")
    if (not np.isfinite([sigma_multiplier, clearance_um]).all()
            or min(sigma_multiplier, clearance_um) < 0 or minimum_samples < 1):
        raise ValueError("invalid background estimation settings")
    nz = volume_zyx.shape[0]
    median, mad = np.full(nz, np.nan), np.full(nz, np.nan)
    counts = np.zeros(nz, dtype=np.int64)
    for z in range(nz):
        values = volume_zyx[z, ::sample_stride, ::sample_stride]
        background = labels_zyx[z, ::sample_stride, ::sample_stride] == 0
        if clearance_um:
            distance = distance_transform_edt(background, sampling=spacing[1:] * sample_stride)
            background &= distance >= clearance_um
        sample = np.asarray(values[background & np.isfinite(values)], dtype=float)
        counts[z] = len(sample)
        if len(sample) >= minimum_samples:
            median[z] = np.median(sample)
            mad[z] = np.median(np.abs(sample - median[z]))
    supported = np.isfinite(median)
    if not supported.any():
        raise ValueError("No slice has enough background samples; provide a manual signal threshold")
    z = np.arange(nz)
    median = np.interp(z, z[supported], median[supported])
    mad = np.interp(z, z[supported], mad[supported])
    return dict(threshold=median + sigma_multiplier * 1.4826 * mad,
                background_median=median, background_mad=mad,
                background_count=counts, interpolated=~supported)


def project_signal_started_voxel_mean(
    mesh, volume_zyx, *, spacing_zyx, signal_threshold,
    start_depth_um=0., max_start_depth_um=20., inward_extent_um=2.,
    bin_width_um=.5, min_signal_voxels=2, origin_xyz=(0., 0., 0.),
    labels_zyx=None, label_id=None, batch_voxels=200_000, return_profiles=False,
):
    """Mean of raw voxels over a band that follows the first detected signal.

    Assign eligible voxel centers to their nearest vertex, inside the mesh and
    requested label. Look for signal between start_depth_um and
    max_start_depth_um. For each vertex, the first distance bin with at least
    min_signal_voxels above threshold establishes signal onset: its shallowest
    above-threshold voxel distance. The default two-voxel support reduces
    triggering by an isolated bright voxel; set it to 1 for the first crossing.

    Actual start = onset; end = onset + inward_extent_um. Both bounds move
    inward together. No signal in the allowed start range gives NaN mean,
    zero count, and infinite start/end. No artificial start is placed at the
    search cap. All finite raw voxel intensities in [onset, end]
    contribute to the mean, INCLUDING below-threshold ones after onset.
    Thus thresholding only finds the start; it does not threshold or subtract
    background from the projected field. Voxels are collected through
    max_start_depth_um + inward_extent_um, so a late start still gets its full
    requested averaging interval (subject to image/mesh/label support).

    signal_threshold can be scalar or one value per Z slice. Distances are
    Euclidean distances to the nearest mesh vertex, as in the fixed-band voxel
    projection. There are no normal rays, smoothing, or missing-value filling.
    """
    import igl

    spacing = np.asarray(spacing_zyx, dtype=float)
    origin = np.asarray(origin_xyz, dtype=float)
    threshold = np.asarray(signal_threshold, dtype=float)
    if volume_zyx.ndim != 3 or min(volume_zyx.shape) < 1:
        raise ValueError("volume_zyx must be a nonempty 3D image")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite spacings")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_xyz must contain three finite coordinates")
    if threshold.ndim == 0:
        threshold = np.full(volume_zyx.shape[0], float(threshold))
    if threshold.shape != (volume_zyx.shape[0],) or not np.isfinite(threshold).all():
        raise ValueError("signal_threshold must be finite and scalar or one value per Z slice")
    if (not np.isfinite([start_depth_um, max_start_depth_um, inward_extent_um, bin_width_um]).all()
            or not 0 <= start_depth_um <= max_start_depth_um or inward_extent_um <= 0 or bin_width_um <= 0):
        raise ValueError("require 0 <= start_depth_um <= max_start_depth_um and positive extent/bin width")
    if not isinstance(min_signal_voxels, (int, np.integer)) or min_signal_voxels < 1:
        raise ValueError("min_signal_voxels must be a positive integer")
    if not isinstance(batch_voxels, (int, np.integer)) or batch_voxels < 1:
        raise ValueError("batch_voxels must be a positive integer")
    if labels_zyx is not None:
        if labels_zyx.shape != volume_zyx.shape:
            raise ValueError("labels_zyx must have the same shape as the intensity image")
        if label_id is None or label_id <= 0:
            raise ValueError("a positive label_id is required when labels_zyx is supplied")
    surface, _ = _outward_mesh(mesh)
    tree = cKDTree(surface.v)
    n = len(surface.v)
    collection_depth = max_start_depth_um + inward_extent_um
    edges = np.r_[np.arange(start_depth_um, collection_depth, bin_width_um), collection_depth]
    nbins = len(edges) - 1
    count = np.zeros(n * nbins, dtype=np.int64)
    sums = np.zeros(n * nbins)
    signal_count = np.zeros(n * nbins, dtype=np.int64)
    signal_min = np.full(n * nbins, np.inf)
    pending, pending_size, candidates = [], 0, 0
    assigned_samples = []

    def accumulate():
        nonlocal pending_size
        points, values, owners, distances, limits = (np.concatenate(parts) for parts in zip(*pending))
        signed, _, _, _ = igl.signed_distance(
            points, surface.v, surface.f, igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
        )
        inside = signed <= 0
        owners, values = owners[inside], values[inside]
        distances, limits = distances[inside], limits[inside]
        bins = np.minimum(np.searchsorted(edges, distances, side="right") - 1, nbins - 1)
        indices = owners * nbins + bins
        count[:] += np.bincount(indices, minlength=n * nbins)
        sums[:] += np.bincount(indices, weights=values, minlength=n * nbins)
        above = (values > limits) & (distances <= max_start_depth_um)
        signal_count[:] += np.bincount(indices[above], minlength=n * nbins)
        np.minimum.at(signal_min, indices[above], distances[above])
        # Keep compact raw assignments to reduce exactly at the detected bounds
        # after all slices have been visited; do not round the onset to bin edges.
        assigned_samples.append((owners.astype(np.int32), values.astype(volume_zyx.dtype), distances))
        pending.clear()
        pending_size = 0

    lower = np.maximum(0, np.ceil((surface.v.min(axis=0) - origin) / spacing[::-1]).astype(int))[::-1]
    upper = np.minimum(np.asarray(volume_zyx.shape)[::-1] - 1,
                       np.floor((surface.v.max(axis=0) - origin) / spacing[::-1]).astype(int))[::-1]
    z_indices = range(lower[0], upper[0] + 1) if np.all(lower <= upper) else ()
    for z in z_indices:
        plane = volume_zyx[z, lower[1]:upper[1] + 1, lower[2]:upper[2] + 1]
        eligible = np.isfinite(plane)
        if labels_zyx is not None:
            eligible &= labels_zyx[z, lower[1]:upper[1] + 1, lower[2]:upper[2] + 1] == label_id
        yy, xx = np.nonzero(eligible)
        candidates += len(xx)
        for start in range(0, len(xx), batch_voxels):
            y, x = yy[start:start + batch_voxels], xx[start:start + batch_voxels]
            points = np.column_stack([x + lower[2], y + lower[1], np.full(len(x), z)])
            points = origin + points * spacing[::-1]
            distances, owners = tree.query(points, distance_upper_bound=np.nextafter(collection_depth, np.inf))
            selected = (distances >= start_depth_um) & (distances <= collection_depth)
            if selected.any():
                size = int(selected.sum())
                pending.append((points[selected], np.asarray(plane[y[selected], x[selected]], dtype=float),
                                owners[selected], distances[selected], np.full(size, threshold[z])))
                pending_size += size
                if pending_size >= batch_voxels:
                    accumulate()
    if pending:
        accumulate()

    count, sums = count.reshape(n, nbins), sums.reshape(n, nbins)
    signal_count, signal_min = signal_count.reshape(n, nbins), signal_min.reshape(n, nbins)
    supported = signal_count >= min_signal_voxels
    found = supported.any(axis=1)
    first_bin = supported.argmax(axis=1)
    onset = np.where(found, signal_min[np.arange(n), first_bin], np.inf)
    end_depth = onset + inward_extent_um
    selected_count, selected_sum = np.zeros(n, dtype=np.int64), np.zeros(n)
    for owners, values, distances in assigned_samples:
        keep = (distances >= onset[owners]) & (distances <= end_depth[owners])
        selected_count += np.bincount(owners[keep], minlength=n)
        selected_sum += np.bincount(owners[keep], weights=values[keep], minlength=n)
    mean = np.divide(selected_sum, selected_count, out=np.full(n, np.nan), where=selected_count > 0)
    # 0: projected, 1: no supported signal within the allowed start range.
    status = np.where(found, 0, 1).astype(np.uint8)
    result = dict(mean=mean, voxel_count=selected_count, signal_depth_um=onset,
                  start_depth_um=onset, end_depth_um=end_depth, status_code=status, signal_found=found,
                  assigned_volume_um3=selected_count * np.prod(spacing),
                  collected_voxel_count=count.sum(axis=1), assigned_voxels=int(selected_count.sum()),
                  candidate_voxels=candidates, signal_threshold=threshold,
                  requested_start_depth_um=float(start_depth_um), max_start_depth_um=float(max_start_depth_um),
                  inward_extent_um=float(inward_extent_um), min_signal_voxels=int(min_signal_voxels))
    if return_profiles:
        profile_mean = np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)
        result.update(depth_bin_edges_um=edges, depth_bin_mean=profile_mean,
                      depth_bin_count=count, depth_bin_signal_count=signal_count)
    return result
