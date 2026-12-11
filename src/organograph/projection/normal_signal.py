"""Normal-line mean projection with a minimum skip and bounded signal search."""

import numpy as np

from .volume import project_volume_to_surface, reduce_surface_profiles


def reduce_signal_started_profiles(
    profiles, offsets_um, *, signal_threshold, min_start_depth_um=3.,
    max_start_depth_um=10., integration_depth_um=2., no_signal_policy="missing",
):
    """Find the first usable sample AFTER the minimum skip and integrate there.

    Search only min_start <= t <= max_start for a finite value > threshold.
    Actual start is that sample's depth, with NO additional skip. Requested end
    is start + integration_depth, even when it exceeds max_start. The offset
    grid must contain both search boundaries and reach max_start + integration.

    Threshold can be scalar or broadcastable to the profile array. It locates
    the start only: dim samples after the start still contribute. Mean is a
    trapezoidal line integral over the available path divided by its length.
    Off-grid ends are linearly interpolated only between observed neighbors.
    The first missing sample after the start terminates integration permanently;
    gaps are not bridged. Zero observed length gives a NaN mean.

    With no_signal_policy='missing', failure to detect signal gives NaN.
    With 'minimum_band', retain the measured mean in [min_start, min_start +
    integration_depth] when detection fails. This keeps weak measurements
    distinct from absent measurements, without seeking deeper tissue. Such
    vertices have fallback_used=True and signal_found=False; start/end refer
    to the selected fallback band. No data are filled or fabricated.
    """
    values = np.asarray(profiles)
    t = np.asarray(offsets_um, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or values.ndim != 2 or values.shape[1] != len(t) or np.isinf(values).any()):
        raise ValueError("profiles must be a finite/NaN (vertices, offsets) array with increasing offsets")
    a, b, depth = float(min_start_depth_um), float(max_start_depth_um), float(integration_depth_um)
    if not np.isfinite([a, b, depth]).all() or not 0 <= a <= b or depth <= 0:
        raise ValueError("require 0 <= min_start_depth_um <= max_start_depth_um and positive integration depth")
    if t[-1] < b + depth or not np.any(t == a) or not np.any(t == b):
        raise ValueError("offset grid must include both search boundaries and reach max_start + integration_depth")
    if no_signal_policy not in ("missing", "minimum_band"):
        raise ValueError("no_signal_policy must be 'missing' or 'minimum_band'")
    try:
        threshold = np.broadcast_to(np.asarray(signal_threshold, dtype=float), values.shape)
    except ValueError as exc:
        raise ValueError("signal_threshold must broadcast to profiles") from exc
    if not np.isfinite(threshold[np.isfinite(values)]).all():
        raise ValueError("threshold must be finite at observed samples")
    search = (t >= a) & (t <= b)
    detected = np.isfinite(values) & (values > threshold) & search[None, :]
    found = detected.any(axis=1)
    first = detected.argmax(axis=1)
    starts = np.where(found, t[first], np.inf)
    ends = starts + depth
    n = len(values)
    means, lengths, counts = np.full(n, np.nan), np.zeros(n), np.zeros(n, dtype=np.int32)
    rows = np.flatnonzero(found)
    for batch_start in range(0, len(rows), 4096):
        ids = rows[batch_start:batch_start + 4096]
        y = values[ids].astype(float)
        valid = np.isfinite(y)
        start, end = starts[ids, None], ends[ids, None]
        after_start = t[None, :] >= start
        stopped = np.logical_or.accumulate(after_start & ~valid, axis=1)
        retained = valid & after_start & (t[None, :] <= end) & ~stopped
        counts[ids] = retained.sum(axis=1)
        supported = valid[:, :-1] & valid[:, 1:] & ~stopped[:, 1:]
        left = np.maximum(t[None, :-1], start)
        right = np.minimum(t[None, 1:], end)
        width = np.maximum(0., right - left) * supported
        safe = np.where(valid, y, 0.)
        slope = np.diff(safe, axis=1) / np.diff(t)
        midpoint_value = safe[:, :-1] + slope * ((left + right) / 2 - t[None, :-1])
        integral = (width * midpoint_value).sum(axis=1)
        length = width.sum(axis=1)
        lengths[ids] = length
        means[ids] = np.divide(integral, length, out=np.full(len(ids), np.nan), where=length > 0)
    fallback_used = np.zeros(n, dtype=bool)
    if no_signal_policy == "minimum_band" and (~found).any():
        ids = np.flatnonzero(~found)
        present = np.isfinite(values[ids])
        entered = np.logical_or.accumulate(present & (t[None, :] >= a), axis=1)
        exited = np.logical_or.accumulate(entered & ~present, axis=1)
        fallback_profiles = np.where(exited, np.nan, values[ids])
        shallow = reduce_surface_profiles(fallback_profiles, t, min_depth_um=a, max_depth_um=a + depth)
        # A leading mask gap is allowed, but at least one measured interval is
        # required. The source sampler already prevents reentry after tissue exit.
        supported = shallow["valid_length_um"] > 0
        kept = ids[supported]
        fallback_used[kept] = True
        means[kept] = shallow["mean"][supported]
        lengths[kept] = shallow["valid_length_um"][supported]
        counts[kept] = shallow["sample_count"][supported]
        starts[kept], ends[kept] = a, a + depth
    status = np.where(~found, 1, np.where(lengths > 0, 0, 2)).astype(np.uint8)
    status[fallback_used] = 3  # Measured shallow-band mean, no detected onset.
    return dict(mean=means, start_depth_um=starts, end_depth_um=ends,
                signal_found=found, sample_count=counts, valid_length_um=lengths,
                coverage=lengths / depth, fallback_used=fallback_used,
                status_code=status, no_signal_policy=no_signal_policy,
                min_start_depth_um=a, max_start_depth_um=b, integration_depth_um=depth)


def project_signal_started_normal_mean(
    mesh, volume_zyx, *, spacing_zyx, signal_threshold,
    min_start_depth_um=3., max_start_depth_um=10., integration_depth_um=2.,
    origin_xyz=(0., 0., 0.), step_um=.25, labels_zyx=None, label_id=None,
    batch_vertices=2048, return_profiles=False, no_signal_policy="missing",
):
    """Skip at least min_start, search for signal by max_start, then average.

    Samples follow v - t * outward_normal. Raw intensities are trilinearly
    interpolated; labels use nearest-neighbor sampling. A scalar threshold is
    constant; a threshold per image Z slice is interpolated at each sample's
    physical Z coordinate. Search is inclusive at both depth boundaries.

    Geometry/mask handling follows project_volume_to_surface: allow a leading
    mesh-to-label gap, then terminate at the first tissue/image/mesh exit.
    Weak/zero intensity is still valid data and does NOT terminate a ray.
    After detection it also contributes to the mean. Integration may be shorter
    than requested if anatomical/image support ends; coverage reports this.
    no_signal_policy='minimum_band' preserves observed shallow intensities when
    onset detection fails, with an explicit fallback flag; 'missing' retains
    the previous strict detection-only behavior.
    """
    a, b, depth = float(min_start_depth_um), float(max_start_depth_um), float(integration_depth_um)
    if not np.isfinite([a, b, depth]).all() or not 0 <= a <= b or depth <= 0:
        raise ValueError("require 0 <= min_start_depth_um <= max_start_depth_um and positive integration depth")
    if no_signal_policy not in ("missing", "minimum_band"):
        raise ValueError("no_signal_policy must be 'missing' or 'minimum_band'")
    threshold = np.asarray(signal_threshold, dtype=float)
    if not np.isfinite(threshold).all() or threshold.shape not in ((), (volume_zyx.shape[0],)):
        raise ValueError("signal_threshold must be finite and scalar or one value per Z slice")
    # Include exact search endpoints even if they do not divide the sample step.
    endpoints = np.unique([d for d in (a, b, b + depth) if d > 0])
    sampled = project_volume_to_surface(
        mesh, volume_zyx, spacing_zyx=spacing_zyx, origin_xyz=origin_xyz,
        depths_um=endpoints, step_um=step_um, labels_zyx=labels_zyx, label_id=label_id,
        batch_vertices=batch_vertices, return_profiles=True,
    )
    offsets, normals = sampled["offsets_um"], sampled["normals_xyz"]
    if threshold.ndim:
        z_indices = ((np.asarray(mesh.v)[:, 2, None] - normals[:, 2, None] * offsets[None, :]
                      - origin_xyz[2]) / spacing_zyx[0])
        profile_threshold = np.interp(z_indices, np.arange(len(threshold)), threshold,
                                      left=np.nan, right=np.nan)
    else:
        profile_threshold = threshold
    result = reduce_signal_started_profiles(
        sampled["profiles"], offsets, signal_threshold=profile_threshold,
        min_start_depth_um=a, max_start_depth_um=b, integration_depth_um=depth,
        no_signal_policy=no_signal_policy,
    )
    result.update(step_um=float(step_um), signal_threshold=threshold,
                  evaluated_sample_points=int(sampled["profiles"].size))
    if return_profiles:
        result.update(profiles=sampled["profiles"], offsets_um=offsets, normals_xyz=normals)
    return result
