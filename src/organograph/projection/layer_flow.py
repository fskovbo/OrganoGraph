"""Dense adjacent-layer registration on the original Bcat volume."""
import numpy as np

from .adaptive import _safe_until
from .membrane_tracking import TrackingParameters, _basis, _slabs, _translation


def pair_flow(mesh, normals, profiles, offsets, image, labels, label_id, spacing_zyx,
              origin_xyz, *, layer_um=.5, patch_um=3.2, batch_size=2048,
              depth_range_um=(1., 10.)):
    """Estimate a reusable velocity at each vertex and layer, before any gating.

    The default range spans 1–10 µm. A 1 µm slab has two staggered
    sequences so all experiments can score starts every 0.5 µm. Retain the
    correlation before and after registration and a separate reverse fit.
    """
    if layer_um not in (.25, .5, 1.) or patch_um <= 0:
        raise ValueError('Expected 0.25, 0.5 or 1 µm layers and a positive patch width')
    p = TrackingParameters(grid_um=patch_um/8, layer_um=layer_um)
    v = np.asarray(mesh.v, float)
    n = np.asarray(normals, float)
    offsets = np.asarray(offsets, float)
    lo, hi = depth_range_um
    if not (0 <= lo < hi <= offsets[-1] and hi-lo >= 2*layer_um and
            np.allclose([lo*4,hi*4],np.rint([lo*4,hi*4]))):
        raise ValueError('Expected a depth range containing two layers on the profile grid')
    if (offsets[0] != 0 or not np.allclose(np.diff(offsets), .25)
            or profiles.shape != (len(v), len(offsets)) or labels.shape != image.shape
            or not np.allclose(np.linalg.norm(n, axis=1), 1.)):
        raise ValueError('Expected matching label, volume, profiles at 0.25 µm and unit normals')
    spacing, origin = np.asarray(spacing_zyx), np.asarray(origin_xyz)
    stride = min(.5, layer_um)
    depths = np.arange(lo, hi-2*layer_um+.01, stride) + layer_um/2
    dz = np.linspace(-layer_um/2, layer_um/2, round(layer_um/.25)+1)
    safe = _safe_until(mesh, n, offsets[offsets <= hi])
    shape = (len(depths), len(v))
    velocity = np.full((*shape, 3), np.nan, np.float32)
    across = np.full_like(velocity, np.nan)
    before, after, texture, error, rank = np.full((5, *shape), np.nan, np.float32)
    for k, depth in enumerate(depths):
        start = round((depth-layer_um/2)/.25)
        end = start+round(2*layer_um/.25)
        ids = np.flatnonzero((safe > offsets[end]) & np.isfinite(profiles[:, start:end+1]).all(axis=1))
        for lo in range(0, len(ids), batch_size):
            i = ids[lo:lo+batch_size]
            basis = _basis(n[i])
            x = v[i] - depth*n[i]
            step = layer_um*n[i]

            def sample(center):
                return _slabs(image, labels, label_id, spacing, origin, center, basis, n[i], dz, p)

            def xyz(move):
                return np.einsum('bi,bij->bj', move, basis)

            a, b = sample(x), sample(x-step)
            move, _, before[k, i], _, _ = _translation(a, b, p)
            size = np.linalg.norm(move, axis=1)
            bounded = move / np.maximum(1., size/layer_um/p.max_slope)[:, None]
            trial = sample(x-step+xyz(bounded))
            move = bounded + .85*_translation(a, trial, p)[0]
            y = x-step + xyz(move)
            target = sample(y)
            reverse = _translation(target, sample(y+step), p)[0]
            reverse += .85*_translation(target, sample(y+step+xyz(reverse)), p)[0]
            error[k, i] = np.linalg.norm(move+reverse, axis=1)
            _, texture[k, i], after[k, i], rank[k, i], angle = _translation(a, target, p)
            velocity[k, i] = xyz(move)/layer_um
            across[k, i] = xyz(np.column_stack((np.cos(angle), np.sin(angle))))
    return dict(velocity=velocity, across=across, before=before, after=after, texture=texture,
                error=error, rank=rank, centers=depths, safe=safe, layer_um=layer_um, patch_um=patch_um)
