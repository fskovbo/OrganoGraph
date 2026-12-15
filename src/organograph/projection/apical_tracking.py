"""Apply the basal trajectory and ridge search with depth measured from the lumen."""
from types import SimpleNamespace
import numpy as np

from . import boundary_quality as quality, tracked_bands as bands
from .contrast import equalize_surface_contrast
from .layer_flow import pair_flow
from ..segmentation.bcat import SurfaceGraph


def track_apical(record, image, labels, label_id, params, *, starts=np.arange(.5, 4.01, .5)):
    """Sample outward into tissue. The trajectory is anchored at the first slab."""
    mesh = SimpleNamespace(v=record['sample_xyz'], f=record['sample_faces'])
    surface = SurfaceGraph(mesh)
    # The basal tracker always evaluates x - depth*n. Reverse only its
    # input normal, preserving mesh winding, point order and the actual normals.
    data = dict(mesh=mesh, image=image, labels=labels, label_id=label_id,
                spacing_zyx=record['spacing_zyx'], origin_xyz=record['origin_xyz'],
                profiles=record['profiles'], offsets=record['offsets_um'], normals=-record['normals_xyz'])
    if tuple(record['band_um']) != (1., 3.):
        raise ValueError('The straight apical fallback must be the 1–3 µm band')
    flow = pair_flow(**data, layer_um=params.layer_um, patch_um=params.patch_um,
                     depth_range_um=(starts[0], starts[-1]+4.))
    bank = bands.build_tracks(surface, data, flow, params.coherence, starts=starts)
    candidates = {w: bands.candidate_scores(surface, data['normals'], bank, params, w)
                  for w in bands.widths(params)}
    result = bands.select_bands(surface, candidates, record['mean'], params,
                                starts=starts, fallback_start=1.)
    # Compare against a straight ray with identical start and observed length.
    idx = np.arange(len(surface.v))
    col = np.searchsorted(starts, result['start'])
    raw = bank['raw'][idx, col]
    count = np.rint(result['used_um']/params.layer_um).astype(int)
    use = np.arange(raw.shape[1])[None, :] < count[:, None]
    straight = np.where(result['tracked'], np.where(use, raw, 0.).sum(axis=1)/count, result['mean'])
    shift = bank['displacement'][idx, col].copy()
    shift[~(result['tracked'][:, None] & use)] = np.nan
    center_depth = result['start'][:, None] + params.layer_um*(np.arange(raw.shape[1])+.5)
    result['trajectory_xyz'] = (surface.v[:, None]+center_depth[:, :, None]*record['normals_xyz'][:, None]
                                + shift).astype(np.float32)
    result['straight'] = straight
    return result


def compare_fields(record, result, target_contrast):
    """Same local contrast correction and common-area metrics as Bcat notebook 11."""
    mesh = SimpleNamespace(v=record['sample_xyz'], f=record['sample_faces'])
    surface = SurfaceGraph(mesh)
    names = ('fixed', 'same_depth', 'tracked')
    raw = np.column_stack((record['mean'], result['straight'], result['mean']))
    common = np.isfinite(raw).all(axis=1)
    raw[~common] = np.nan
    low, high = quality.local_limits(surface, raw)
    probes = quality.angular_probes(surface, record['normals_xyz'])
    metrics = {}
    for i, method in enumerate(names):
        metrics[method], _ = quality.measure(surface, probes, raw[:, i], low[:, i], high[:, i],
                                             .25*target_contrast)
        if method != 'fixed':
            values = result['mean' if method == 'tracked' else 'straight']
            processed = equalize_surface_contrast(values, dict(local_low=low[:, i], local_high=high[:, i]),
                                                    target_contrast=target_contrast)
            result[method+'_equalized'] = processed['equalized']
    def avg(field):
        return float(np.average(result[field][common], weights=surface.area[common]))
    summary = dict(tracked_pct=100*avg('tracked'), partial_pct=100*avg('partial'),
                   fallback_pct=100*avg('fallback'), mean_start_um=avg('start'), mean_used_um=avg('used_um'))
    return metrics, summary
