"""Source-mesh loading and reusable fidelity metrics for radial representations."""
import json
import numpy as np
from .datatypes import SurfacePatch
from .patches import triangle_areas
from .mesh_quality import mesh_quality_metrics
from .radial_representation import reconstruct_radial, predict_at_source_points


def load_export_patch(path):
    with np.load(path, allow_pickle=False) as z:
        patch = SurfacePatch(z['source_vertices'].copy(), z['source_faces'].copy(),
            z['source_vertex_ids'].copy(), z['source_face_ids'].copy(), z['boundary'].copy(), np.empty(0, int))
        distance = z['signed_distance_to_baseline_boundary'].copy()
        metadata = json.loads(str(z['metadata_json'].item()))
    return patch, distance, metadata


def _weighted_percentile(values, weights, percentile):
    order = np.argsort(values)
    return float(np.interp(percentile/100, np.cumsum(weights[order])/weights.sum(), values[order]))


def _curve_samples(vertices, n=512):
    following = np.roll(vertices, -1, axis=0)
    lengths = np.linalg.norm(following-vertices, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    values = (np.arange(n)+.5)/n*cumulative[-1]
    index = np.searchsorted(cumulative, values, side='right')-1
    t = (values-cumulative[index])/lengths[index]
    return vertices[index]+t[:, None]*(following[index]-vertices[index])


def _curve_distance(points, vertices):
    a, b = vertices, np.roll(vertices, -1, axis=0)
    edge = b-a
    squared = np.sum(edge*edge, axis=1)
    result = []
    for start in range(0, len(points), 64):
        p = points[start:start+64, None]-a[None]
        t = np.clip(np.einsum('pvd,vd->pv', p, edge)/np.maximum(squared, 1e-30), 0, 1)
        result.extend(np.sqrt(np.min(np.sum((p-t[:, :, None]*edge)**2, axis=2), axis=1)))
    return np.asarray(result)


def reconstruction_metrics(rep, patch, *, n_rings=32, n_sectors=128, check_geometry=True):
    import igl
    v, f = reconstruct_radial(rep, n_rings=n_rings, n_sectors=n_sectors)
    area = triangle_areas(patch.vertices, patch.faces)
    weights = area/area.sum()
    targets = patch.vertices[patch.faces].mean(axis=1)  # not the fitting quadrature
    predicted, inside = predict_at_source_points(rep, targets)
    point_error = np.linalg.norm(predicted-targets, axis=1)/rep.frame.scale
    # Source and decoded triangle interiors supply independent area-weighted samples.
    source_distance = np.sqrt(np.maximum(igl.point_mesh_squared_distance(targets, v, f)[0], 0))/rep.frame.scale
    decoded_targets = v[f].mean(axis=1)
    decoded_weights = triangle_areas(v, f)
    decoded_weights /= decoded_weights.sum()
    decoded_distance = np.sqrt(np.maximum(igl.point_mesh_squared_distance(decoded_targets, patch.vertices, patch.faces)[0], 0))/rep.frame.scale
    phi = np.arange(1024)*2*np.pi/1024
    rim = reconstruct_radial(rep, np.column_stack([np.full(len(phi), np.pi/2), phi]))
    original_rim = patch.vertices[patch.boundary]
    rim_a = _curve_distance(_curve_samples(original_rim), rim)/rep.frame.scale
    rim_b = _curve_distance(_curve_samples(rim), original_rim)/rep.frame.scale
    quality = mesh_quality_metrics(v, f, radius=rep.frame.scale, check_intersections=check_geometry)
    return dict(radial_validation_rms_relative=float(np.sqrt(weights @ point_error**2)),
        source_to_decoded_rms_relative=float(np.sqrt(weights @ source_distance**2)),
        decoded_to_source_rms_relative=float(np.sqrt(decoded_weights @ decoded_distance**2)),
        symmetric_surface_rms_relative=float(np.sqrt((weights @ source_distance**2+decoded_weights @ decoded_distance**2)/2)),
        source_to_decoded_p95_relative=_weighted_percentile(source_distance, weights, 95),
        rim_rms_relative=float(np.sqrt((np.mean(rim_a**2)+np.mean(rim_b**2))/2)),
        rim_max_relative=float(max(rim_a.max(), rim_b.max())),
        source_centroid_area_outside_opening=float(weights @ ~inside),
        decoded_area_ratio=float(triangle_areas(v, f).sum()/area.sum()),
        intersection_pairs=quality['intersection_pairs'], collapsed_faces=quality['collapsed_faces'],
        geometry_warning=quality['geometry_warning'], n_rings=n_rings, n_sectors=n_sectors)


def core_stability_metrics(base, variant, points, weights, variant_patch):
    import igl
    a, inside_a = predict_at_source_points(base, points)
    b, inside_b = predict_at_source_points(variant, points)
    weight = weights/weights.sum()
    delta = np.linalg.norm(a-b, axis=1)/base.frame.scale
    error = np.linalg.norm(b-points, axis=1)/base.frame.scale
    shared_error = np.sqrt(np.maximum(igl.point_mesh_squared_distance(points, variant_patch.vertices, variant_patch.faces)[0], 0))/base.frame.scale
    if shared_error.max() > 1e-6:
        raise ValueError('Chosen core is not unchanged source geometry in this variant')
    return dict(core_decoded_drift_rms_relative=float(np.sqrt(weight @ delta**2)),
        core_decoded_drift_p95_relative=_weighted_percentile(delta, weight, 95),
        core_reconstruction_rms_relative=float(np.sqrt(weight @ error**2)),
        core_outside_either_angular_domain=float(weight @ ~(inside_a & inside_b)),
        source_core_max_mismatch_relative=float(shared_error.max()), n_core_points=len(points))


