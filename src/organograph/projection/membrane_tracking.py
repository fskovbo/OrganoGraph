"""Align thin Bcat layers to shallow membrane positions in physical XYZ."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .adaptive import _safe_until
from .volume import reduce_surface_profiles


@dataclass(frozen=True)
class TrackingParameters:
    start_um: float = 3.
    layer_um: float = .5
    layers: int = 4
    grid_um: float = .4
    min_texture: float = .06
    min_correlation: float = .75
    max_slope: float = 1.5
    max_reverse_error_um: float = .25
    regularization: float = .06

    def __post_init__(self):
        if not isinstance(self.layers, int) or self.layers < 2:
            raise ValueError("Use at least two layers")
        scales = [self.layer_um, self.grid_um, self.max_slope,
                  self.max_reverse_error_um, self.regularization]
        if not np.all(np.isfinite(scales)) or min(scales) <= 0:
            raise ValueError("Tracking scales must be finite and positive")
        if not (0 <= self.start_um < np.inf and 0 < self.min_texture < np.inf
                and 0 < self.min_correlation <= 1):
            raise ValueError("Invalid depth, texture or correlation threshold")

    @property
    def edges_um(self):
        return self.start_um + np.arange(self.layers + 1) * self.layer_um


def _basis(n):
    axis = np.eye(3)[np.argmin(abs(n), axis=1)]
    u = np.cross(n, axis)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return np.stack((u, np.cross(n, u)), axis=1)


def _translation(a, b, p):
    """Symmetric Lucas–Kanade step on small tangent patches, in µm.

    Remove offset and scale before matching. The ridge penalty damps motion
    along a featureless line, where only cross-line motion is observable.
    """
    axes = (1, 2)
    def normalize(x):
        mean = x.mean(axis=axes, keepdims=True)
        centered = x - mean
        sd = np.sqrt((centered**2).mean(axis=axes, keepdims=True))
        return centered / np.maximum(sd, 1.e-6), (sd / np.maximum(mean, 1.)).ravel()

    x, tx = normalize(a)
    y, ty = normalize(b)
    mid = .5 * (x + y)
    gx = (mid[:, 1:-1, 2:] - mid[:, 1:-1, :-2]) / (2 * p.grid_um)
    gy = (mid[:, 2:, 1:-1] - mid[:, :-2, 1:-1]) / (2 * p.grid_um)
    diff = (x - y)[:, 1:-1, 1:-1]

    def dot(u, v):
        return np.sum(u * v, axis=axes)
    xx, xy, yy = dot(gx, gx), dot(gx, gy), dot(gy, gy)
    bx, by = dot(gx, diff), dot(gy, diff)
    trace = xx + yy
    minor = .5 * (trace - np.hypot(xx - yy, 2*xy))
    # 0 = effectively a single line, 1 = equally constrained on both axes.
    constraint = np.clip(2 * minor / np.maximum(trace, 1.e-8), 0., 1.)
    penalty = p.regularization * trace + 1.e-5
    xx += penalty
    yy += penalty
    det = xx * yy - xy**2
    delta = np.column_stack((yy*bx - xy*by, xx*by - xy*bx)) / det[:, None]
    angle = .5 * np.arctan2(2*xy, xx-yy)
    return delta, np.minimum(tx, ty), np.clip((x*y).mean(axis=axes), -1., 1.), constraint, angle


def _ridge_axis(a, b, angle, constraint, basis, p):
    """Dominant gradient axis only at bright, locally line-like features.

    Compare a central strip to two parallel strips ~1.2 µm away. The axis
    has arbitrary sign. Isotropic patches do not define a membrane plane.
    """
    axis = np.column_stack((np.cos(angle), np.sin(angle)))
    grid = np.arange(-4, 5) * p.grid_um
    x, y = np.meshgrid(grid, grid)
    d = x * axis[:, 0, None, None] + y * axis[:, 1, None, None]
    def strip(t):
        return np.mean(.5 * (a + b), axis=(1, 2), where=abs(d-t*p.grid_um) < .8*p.grid_um)
    mid = strip(0)
    prominence = (mid - np.maximum(strip(-3), strip(3))) / np.maximum(mid, 1.)
    ridge = (constraint < .6) & (prominence >= .1)
    gradient = np.einsum('bi,bij->bj', axis, basis)
    return np.where(ridge[:, None], gradient, np.nan)


def _folded_tracks(mesh, positions, *, check_anchor=False):
    """Reject mutually observed trajectories that invert or collapse a triangle."""
    def cross(x):
        a, b, c = x[mesh.f].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    base = cross(mesh.v)
    area = np.sum(base**2, axis=1)
    failed = np.zeros(positions.shape[:2], dtype=bool)
    for j in range(0 if check_anchor else 1, positions.shape[1]):
        folded = np.sum(base*cross(positions[:, j]), axis=1) < .05*area
        failed[mesh.f[folded].ravel(), j] = True
    return np.logical_or.accumulate(failed, axis=1)


def _ridge_layers(profiles, offsets, ridge, p):
    """Split the continuous ridge band with the same quadrature as notebook 09.

    For each cached segment intersecting a slab, integrate its two linear basis
    functions over the overlap. Slabs are an integer number of grid steps wide,
    so each vertex can reuse its quadrature after every lateral translation.
    """
    start = np.asarray(ridge['start'], float)
    if start.shape != (len(profiles),) or not np.isfinite(start).all():
        raise ValueError('Expected one finite ridge start per mesh vertex')
    if not np.isclose(p.layers * p.layer_um, 2.) or start.min() < offsets[0] or start.max()+2. > offsets[-1]:
        raise ValueError('Ridge tracking requires a 2 µm band within the cached depths')
    edges = start[:, None] + np.arange(p.layers+1)*p.layer_um
    step = offsets[1]-offsets[0]
    count = round(p.layer_um/step)
    first = np.searchsorted(offsets, start, side='right')-1
    frac = (start-offsets[first])/step
    grid = np.arange(count+2)[None, :] - frac[:, None]
    # Local coordinates in [0, 1] along each cached sample interval.
    lo = np.clip(-grid[:, :-1], 0., 1.)
    hi = np.clip(count-grid[:, :-1], 0., 1.)
    mass = (hi-lo)/count
    weights = np.zeros_like(grid)
    weights[:, :-1] += mass*(1.-.5*(lo+hi))
    weights[:, 1:] += mass*.5*(lo+hi)
    dz = grid*step - p.layer_um/2
    layers = []
    for j in range(p.layers):
        indices = first[:, None] + j*count + np.arange(count+2)
        # A zero-weight extra endpoint is possible at the final cached depth.
        vals = np.take_along_axis(profiles, np.minimum(indices, len(offsets)-1), axis=1)
        layers.append((weights*np.where(weights > 0, vals, 0.)).sum(axis=1))
    layers = np.column_stack(layers)
    fallback = np.asarray(ridge['fallback'], bool)
    mean = np.asarray(ridge['mean'], float)
    if mean.shape != start.shape or fallback.shape != start.shape or not np.all(start[fallback] == 3.):
        raise ValueError('Inconsistent ridge reference or fixed-band fallback')
    if not np.allclose(layers[~fallback].mean(axis=1), mean[~fallback], atol=1e-6, rtol=1e-8):
        raise ValueError('Ridge means disagree with the profiles at the supplied depths')
    return edges, layers, dz, weights


def _slabs(image, labels, label_id, spacing, origin, center, basis, normal, dz, p, weights=None):
    """Average a 9×9 tangent patch across a thin slab with trapezoidal weights."""
    grid = np.arange(-4, 5) * p.grid_um
    xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    points = center[:, None, :] + xy @ basis
    mean = np.zeros(points.shape[:2], dtype=np.float32)
    for k, depth in enumerate(dz.T):
        if weights is not None:
            depth = depth[:, None, None]
        coords = ((points - normal[:, None, :] * depth - origin) / spacing[::-1])[..., ::-1]
        coords = coords.transpose(2, 0, 1)
        vals = map_coordinates(image, coords, order=1, output=np.float32, cval=np.nan, prefilter=False)
        if labels is not None:
            inside = map_coordinates(labels, coords, order=0, cval=0, prefilter=False) == label_id
            vals[~inside] = np.nan
        if weights is None:
            mean += (.5 if k == 0 or k == len(dz)-1 else 1.) * vals
        else:
            w = weights[:, k, None]
            mean += np.where(w > 0, vals*w, 0.)
    if weights is None:
        mean /= len(dz)-1
    return mean.reshape(-1, 9, 9)


def track_membrane_layers(mesh, profiles, offsets_um, normals, image, *, spacing_zyx,
                          origin_xyz=(0., 0., 0.), labels=None, label_id=None,
                          parameters=None, batch_size=2048, ridge=None):
    """Follow local texture from the first slab inward in a fixed tangent frame.

    Arrays are in mesh vertex order. Positions refer to layer centers, indexed
    shallow to deep. Unsupported steps and all subsequent positions stay NaN.
    Only complete tracks contribute to the aligned mean. The other vertices
    retain the normal mean for the identical depth range. Pass the 'ridge'
    field from adaptive_projections to use its continuous starts in place of
    start_um. Ridge fallback vertices retain their fixed mean without tracking.
    """
    p = parameters or TrackingParameters()
    n = np.asarray(normals, float)
    v = np.asarray(mesh.v, float)
    offsets = np.asarray(offsets_um, float)
    spacing, origin = np.asarray(spacing_zyx, float), np.asarray(origin_xyz, float)
    if n.shape != v.shape or not np.allclose(np.linalg.norm(n, axis=1), 1., atol=1e-5):
        raise ValueError("Expected one unit outward normal per vertex")
    if image.ndim != 3 or spacing.shape != (3,) or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Expected a ZYX image and positive ZYX spacing")
    if labels is not None and (labels.shape != image.shape or label_id is None or label_id <= 0):
        raise ValueError("Expected matching labels and a positive organoid label")
    if origin.shape != (3,) or not np.isfinite(origin).all() or len(profiles) != len(v) or batch_size < 1:
        raise ValueError("Invalid origin, profile count or batch size")
    if (offsets.ndim != 1 or len(offsets)<2 or np.shape(profiles) != (len(v), len(offsets))
            or offsets[1] <= offsets[0] or not np.allclose(np.diff(offsets), offsets[1]-offsets[0])):
        raise ValueError("Expected profiles sampled on a uniform increasing depth grid")
    count = p.layer_um/(offsets[1]-offsets[0])
    if not np.isclose(count, round(count)) or round(count) < 1:
        raise ValueError("Layer width must be a multiple of the cached depth step")
    weights = None
    if ridge is None:
        edges = p.edges_um
        if not np.all(np.isin(edges, offsets)):
            raise ValueError("Use fixed layer boundaries on the uniform cached depth grid")
        dz = np.linspace(-p.layer_um/2, p.layer_um/2, round(count)+1)
        def band(lo, hi):
            return reduce_surface_profiles(profiles, offsets, min_depth_um=lo, max_depth_um=hi)
        reference = band(edges[0], edges[-1])
        baseline = reference['mean']
        layers = np.column_stack([band(a, b)['mean'] for a, b in zip(edges, edges[1:])])
        eligible = reference['coverage'] >= 1.-1.e-8
    else:
        edges, layers, dz, weights = _ridge_layers(profiles, offsets, ridge, p)
        baseline = np.asarray(ridge['mean'])
        eligible = ~np.asarray(ridge['fallback'], bool) & np.isfinite(layers).all(axis=1)
    centers = .5 * (edges[..., :-1] + edges[..., 1:])
    depths = np.broadcast_to(centers, (len(v), p.layers))
    safe_until = _safe_until(mesh, n, offsets[offsets <= edges.max()])
    eligible &= safe_until > edges[..., -1]
    shape = (len(v), p.layers)
    positions = np.full((*shape, 3), np.nan)
    aligned = np.full(shape, np.nan)
    corr, unshifted, closure, constraint, texture = np.full((5, len(v), p.layers-1), np.nan)
    accepted = np.zeros((len(v), p.layers-1), bool)
    ids = np.flatnonzero(eligible)

    across = np.full((len(v), p.layers-1, 3), np.nan)
    def sample(i, x, basis):
        return _slabs(image, labels, label_id, spacing, origin, x, basis, n[i],
                      dz if weights is None else dz[i], p, None if weights is None else weights[i])

    for lo in range(0, len(ids), batch_size):
        i = ids[lo:lo+batch_size]
        basis = _basis(n[i])
        x = v[i] - depths[i, 0, None]*n[i]
        a = sample(i, x, basis)
        positions[i, 0] = x
        aligned[i, 0] = layers[i, 0]
        for j in range(p.layers-1):
            if not len(i):
                break
            step = p.layer_um*n[i]
            b = sample(i, x-step, basis)
            move, _, before, _, _ = _translation(a, b, p)
            # Recenter, then solve once more for residual alignment. A single
            # finite-difference step overshoots a narrow translating ridge.
            size = np.linalg.norm(move, axis=1)
            bounded = move / np.maximum(1., size/p.layer_um/p.max_slope)[:, None]
            trial = x-step + np.einsum('bi,bij->bj', bounded, basis)
            move = bounded + .85*_translation(a, sample(i, trial, basis), p)[0]
            size = np.linalg.norm(move, axis=1)
            y = x-step + np.einsum('bi,bij->bj', move, basis)
            target = sample(i, y, basis)
            reverse = _translation(target, sample(i, y+step, basis), p)[0]
            back = y+step + np.einsum('bi,bij->bj', reverse, basis)
            reverse += .85*_translation(target, sample(i, back, basis), p)[0]
            error = np.linalg.norm(move + reverse, axis=1)
            _, strength, after, rank, angle = _translation(a, target, p)
            good = ((size <= p.max_slope*p.layer_um) & (strength >= p.min_texture)
                    & (after >= p.min_correlation) & (after >= before-.01)
                    & (error <= p.max_reverse_error_um))
            corr[i, j], unshifted[i, j], closure[i, j] = after, before, error
            constraint[i, j], texture[i, j] = rank, strength
            accepted[i, j] = good
            across[i[good], j] = _ridge_axis(a[good], target[good], angle[good], rank[good], basis[good], p)
            i, x, a, basis = i[good], y[good], target[good], basis[good]
            positions[i, j+1] = x
            aligned[i, j+1] = a[:, 4, 4]

    folded = _folded_tracks(mesh, positions, check_anchor=ridge is not None)
    positions[folded] = np.nan
    aligned[folded] = np.nan
    accepted &= ~folded[:, 1:]
    across[~accepted] = np.nan
    valid = accepted.all(axis=1)
    mean = np.where(valid, aligned.mean(axis=1), baseline)
    steps = np.diff(positions, axis=1)
    directions = steps / np.linalg.norm(steps, axis=2, keepdims=True)
    # A local wall contains both the transported direction and the line
    # perpendicular to the gradient in the tangent patch.
    wall = across + n[:, None, :]*(across*steps).sum(axis=2, keepdims=True)/p.layer_um
    wall /= np.linalg.norm(wall, axis=2, keepdims=True)
    offsets_xyz = positions - (v[:, None, :] - depths[:, :, None]*n[:, None, :])
    tilt = np.degrees(np.arctan2(np.linalg.norm(np.diff(offsets_xyz, axis=1), axis=2), p.layer_um))
    result = dict(edges_um=edges, centers_um=centers, normal_layers=layers, tracked_layers=aligned,
                normal_mean=baseline, tracked_mean=mean, eligible=eligible, tracked=valid,
                positions_xyz_um=positions, tangent_offset_xyz_um=offsets_xyz,
                direction_inward_xyz=directions, membrane_normal_xyz=wall, tilt_deg=tilt, step_valid=accepted,
                correlation=corr, correlation_before=unshifted, reverse_error_um=closure,
                two_axis_support=constraint, relative_texture=texture)
    if ridge is not None:
        result.update(ridge_start=edges[:, 0], ridge_fallback=np.asarray(ridge['fallback'], bool))
        if 'confidence' in ridge:
            result['ridge_confidence'] = np.asarray(ridge['confidence'])
    return result
