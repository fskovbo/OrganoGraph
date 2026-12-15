"""Trace from measured nuclei toward the lumen without a predetermined surface foot."""
from dataclasses import dataclass

import igl
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .membrane_tracking import TrackingParameters, _basis, _translation
from .nucleus_paths import RAYS


@dataclass(frozen=True)
class Parameters:
    step_um: float = .65
    grid_um: float = 1.
    smooth_um: float = 2.5
    max_length_um: float = 40.
    patch_um: float = 9.
    center_weight: float = .15
    flow_weight: float = .35
    surface_weight: float = .09
    search_um: float = 2.8
    separation_weight: float = .09

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or min(vars(self).values()) < 0:
            raise ValueError('Parameters must be finite and nonnegative')
        if not (0 < self.step_um <= 1. and self.max_length_um >= self.step_um
                and self.grid_um > 0 and self.patch_um >= 9.):
            raise ValueError('Check integration step, path length, guide grid and patch size')


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1.e-10)


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def tissue_direction(labels, label_id, spacing_zyx, p):
    """Smoothed gradient of a relaxed depth field, 0 outside and 1 in the lumen."""
    ratio = p.grid_um / np.asarray(spacing_zyx)
    shape = np.floor((np.array(labels.shape)-1)/ratio).astype(int)+1
    tissue = ndi.affine_transform(labels, np.diag(ratio), output_shape=shape, order=0) == label_id
    tissue = np.pad(tissue, 1)
    body = ndi.binary_fill_holes(tissue)
    lumen = body & ~tissue
    if not lumen.any():
        raise ValueError('Missing closed lumen in the tissue grid')
    outer = ndi.distance_transform_edt(body).astype(np.float32)
    inner = ndi.distance_transform_edt(~lumen).astype(np.float32)
    depth = outer / (outer + inner)
    # Approximate harmonic extension with fixed boundary values. A smooth
    # orientation prior can still be evaluated when lateral Bcat fades.
    stencil = ndi.generate_binary_structure(3, 1).astype(np.float32)
    stencil[1, 1, 1] = 0.
    for _ in range(60):
        depth = ndi.convolve(depth, stencil/6., mode='constant')
        depth[~tissue] = 0.
        depth[lumen] = 1.
    depth = ndi.gaussian_filter(depth, p.smooth_um/p.grid_um, mode='constant')
    return np.stack(np.gradient(depth)[::-1])


def _quantiles(raw, mask, fractions):
    ranked = np.sort(np.where(mask, raw, np.inf), axis=1)
    count = mask.sum(axis=1)
    ranked[count == 0, 0] = 0.
    index = (np.maximum(count-1, 0)[:, None]*fractions).round().astype(int)
    return np.take_along_axis(ranked, index, axis=1).T


def _planes(volume, centers, uv, basis):
    xyz = centers[:, None] + uv @ basis
    grid = (xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1]
    coords = grid[..., ::-1].transpose(2, 0, 1)
    ok = ndi.map_coordinates(volume['labels'], coords, order=0, cval=0) == volume['label_id']
    raw = ndi.map_coordinates(volume['image'], coords, order=1, output=np.float32)
    return raw, ok


def _center(field, pixel):
    """Robust shift to the middle of pairs of opposing lateral ridges."""
    samples = np.arange(0., 4.51, .25)
    xy = RAYS[:, None]*samples[:, None]/pixel + (field.shape[1]-1)/2.
    xy = np.clip(xy, 0, field.shape[1]-1)
    row = xy[..., 1] + np.arange(len(field))[:, None, None]*field.shape[1]
    value = ndi.map_coordinates(field.reshape(-1, field.shape[2]),
                                [row, np.broadcast_to(xy[..., 0], row.shape)], order=1)
    peak = value[:, :, 3:-3]
    prom = peak-np.maximum(value[:, :, :-6], value[:, :, 6:])
    candidates = ((prom > .16) & (peak >= .48) & (peak >= value[:,:,2:-4]) & (peak > value[:,:,4:-2]))
    i = candidates.argmax(axis=2)
    height = np.take_along_axis(prom, i[..., None], axis=2)[..., 0]
    weight = np.where(candidates.any(axis=2), np.clip(height, 0., 1.), 0.)
    r = samples[i+3]
    axis = RAYS[:12]
    offset = .5*(r[:, :12]-r[:, 12:])
    votes = np.sqrt(weight[:, :12]*weight[:, 12:])
    gram = np.einsum('bi,ij,ik->bjk', votes, axis, axis)
    support = np.clip(np.linalg.eigvalsh(gram)[:, 0]/.6, 0., 1.)
    rhs = (votes*offset) @ axis
    delta = np.linalg.solve(gram+.12*np.eye(2), rhs[..., None])[..., 0]
    return delta/np.linalg.norm(delta, axis=1, keepdims=True).clip(1.), support


def _motion(volume, xyz, heading, uv, p, registration):
    """Register two moving transverse Bcat windows, then check in reverse."""
    basis = _basis(heading)
    width = round(np.sqrt(len(uv)))
    def plane(pt):
        raw, mask = _planes(volume, pt, uv, basis)
        # Exclude salient luminal debris and exterior signal from registration.
        valid = mask.mean(axis=1)
        low, med, high = _quantiles(raw, mask, [.1, .5, .9])
        span = np.maximum(450., high-low)
        img = np.where(mask, raw, med[:, None])
        img = np.minimum(img, (low+1.6*span)[:, None])
        return np.nan_to_num(img).reshape(-1, width, width), valid, low, span, mask
    def lift(delta):
        return np.einsum('bi,bij->bj', delta, basis)

    a, valid, low, span, mask = plane(xyz)
    ahead = xyz + p.step_um*heading
    b, next_valid, *_ = plane(ahead)
    move = _translation(a, b, registration)[0]
    trial = plane(ahead+lift(move))[0]
    move += .8*_translation(a, trial, registration)[0]
    target, final_valid, *_ = plane(ahead+lift(move))
    reverse = _translation(target, plane(xyz+lift(move))[0], registration)[0]
    _, texture, corr, _, _ = _translation(a, target, registration)
    error = np.linalg.norm(move+reverse, axis=1)
    coverage = np.minimum(np.minimum(valid, next_valid), final_valid)
    quality = np.clip((corr-.55)/.3, 0., 1.)*np.clip((texture-.04)/.12, 0., 1.)
    quality *= np.exp(-(error/.36)**2)*np.clip((coverage-.55)/.35, 0., 1.)
    quality *= np.clip((1.1-np.linalg.norm(move, axis=1))/.4, 0., 1.)
    normalized = (a-low[:, None, None])/span[:, None, None]
    normalized[~mask.reshape(a.shape)] = np.nan
    center, support = _center(normalized, registration.grid_um)
    return lift(move), np.nan_to_num(quality), lift(center), support


def _advance(record, volume, tree, xyz, heading, step):
    v, f = record['vertices'], record['faces']
    tri, dist, uv = tree.intersect_ray_first(v, f, xyz, heading)
    hit = (tri >= 0) & (dist <= step+1.e-6)
    nxt = xyz + step*heading
    if hit.any():
        u, w = uv[hit].T
        bary = np.column_stack((1.-u-w, u, w))
        nxt[hit] = np.einsum('ij,ijk->ik', bary, v[f[tri[hit]]])
    coords = ((nxt-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[:, ::-1].T
    bad = (ndi.map_coordinates(volume['labels'], coords, order=0) != volume['label_id']) & ~hit
    # The voxel mask and the smoothed contour differ in a thin rim.
    if bad.any():
        bad[bad] = tree.squared_distance(v, f, nxt[bad])[0] > 1.25**2
    return nxt, np.where(hit, tri, -1), bad


def trace(record, volume, direction, p, *, membranes=True, center=True):
    """Advance through the volume and stop at the first apical triangle hit."""
    v, f = record['vertices'], record['faces']
    tree = igl.AABB()
    tree.init(v, f)
    n = len(record['nuclei_xyz'])
    step = p.step_um
    max_steps = int(np.floor(p.max_length_um/step))
    path = np.full((n, max_steps+1, 3), np.nan)
    path[:, 0] = record['nuclei_xyz']
    quality, support = np.zeros((2, n, max_steps), np.float32)
    count = np.zeros(n, dtype=int)
    heading = np.zeros((n, 3))
    face = record['face'].copy()
    endpoint = record['projected_xyz'].copy()
    reason = np.full(n, 'length limit', dtype='U24')
    active = ~record['inside_lumen'] & (record['distance_um'] > .5)
    reason[~active] = 'near or inside lumen'
    axis = np.linspace(-p.patch_um/2, p.patch_um/2, 19)
    uv = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    registration = TrackingParameters(grid_um=axis[1]-axis[0])

    for k in range(max_steps):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        xyz = path[ids, k]
        coords = ((xyz-volume['origin_xyz'])[:, ::-1]/p.grid_um+1).T
        guide = _unit(np.stack([ndi.map_coordinates(g, coords, order=1) for g in direction], axis=1))
        valid = np.linalg.norm(guide, axis=1) > .5
        reason[ids[~valid]] = 'no depth gradient'
        active[ids[~valid]] = False
        if not valid.any():
            break
        ids, guide, xyz = ids[valid], guide[valid], xyz[valid]
        base = _unit(.72*guide+.28*heading[ids])
        advance = base.copy()
        if membranes:
            move, q, delta, s = _motion(volume, xyz, base, uv, p, registration)
            remaining = np.sqrt(tree.squared_distance(v, f, xyz)[0])
            taper = np.clip((remaining-1.)/2., 0., 1.)
            q *= taper
            s *= taper
            quality[ids, k], support[ids, k] = q, s
            advance += p.flow_weight*q[:, None]*move/step
            if center:
                advance += p.center_weight*s[:, None]*delta/step
        advance = _unit(advance)
        # Prevent stalled or reversing steps at an ambiguous wall.
        progress = _dot(advance, guide)
        advance += np.maximum(0., .3-progress)[:, None]*guide
        heading[ids] = _unit(advance)
        nxt, tri, failed = _advance(record, volume, tree, xyz, heading[ids], step)
        hit = tri >= 0
        if hit.any():
            endpoint[ids[hit]] = nxt[hit]
            face[ids[hit]] = tri[hit]
            reason[ids[hit]] = 'hit'
            active[ids[hit]] = False
        path[ids, k+1] = nxt
        count[ids] += 1
        reason[ids[failed]] = 'left tissue'
        active[ids[failed]] = False
    # Keep an explicit straight comparison for failures, never the truncated path.
    failed = reason != 'hit'
    path[failed, 1:] = np.nan
    path[failed, 1] = endpoint[failed]
    quality[failed] = support[failed] = 0.
    count[failed] = 1
    return dict(xyz=endpoint, face=face, path=path, steps=count, reason=reason,
                flow_support=quality.sum(axis=1)/count, ridge_support=support.sum(axis=1)/count)


def wall_exposure(volume, path):
    """Sample raw Bcat along paths against local transverse tissue intensities."""
    seg = np.diff(path, axis=1)
    lengths = np.nan_to_num(np.linalg.norm(seg, axis=2))
    cum = lengths.cumsum(axis=1)
    total = cum[:, -1]
    rows, j = np.where(.5 + .4*np.arange(int(total.max()/.4)+1) < total[:, None]-1.5)
    dist = .5 + .4*j
    k = (cum[rows] < dist[:, None]).sum(axis=1)
    vec = _unit(seg[rows, k])
    pts = path[rows, k+1] + vec*(dist-cum[rows, k])[:, None]
    disk = np.vstack(([0., 0.], *(r*RAYS[::2] for r in (2., 4., 6.))))
    raw, mask = _planes(volume, pts, disk, _basis(vec))
    low, high = _quantiles(raw, mask, [.1, .9])
    norm = np.clip((raw[:, 0]-low)/np.maximum(high-low, 450.), 0., 2.)
    n = len(path)
    count = np.bincount(rows, minlength=n).astype(float)
    count[count == 0] = np.nan
    burden = np.bincount(rows, weights=np.maximum(norm-.5, 0), minlength=n)
    peak = np.zeros(n)
    np.maximum.at(peak, rows, norm)
    peak[np.isnan(count)] = np.nan
    return np.column_stack((burden/count, peak, burden*.4))



def surface_value(record, xyz, relative):
    """Interpolate on the same triangles that display the shallow tracked field."""
    v, f = record['sample_xyz'], record['sample_faces']
    _, face, point = igl.point_mesh_squared_distance(xyz, v, f)
    weights = igl.barycentric_coordinates(point, *(v[i] for i in f[face].T))
    return _dot(weights, relative[f[face]])


def _proposals(record, volume, traced, p):
    """Shoot nearby trajectories with a small, slowly accumulated lateral tilt."""
    v, f = record['vertices'], record['faces']
    tree = igl.AABB()
    tree.init(v, f)
    offsets = p.search_um*np.vstack((.35*RAYS[::3], .68*RAYS[::2], RAYS[::2]))
    n, size, _ = traced['path'].shape
    steps = traced['steps']
    delta = _unit(np.diff(traced['path'], axis=1))
    depth = np.linalg.norm(traced['xyz']-record['nuclei_xyz'], axis=1)
    ids = np.flatnonzero((traced['reason']=='hit') & (depth > 2.))
    basis = _basis(_unit(traced['xyz'][ids]-record['nuclei_xyz'][ids]))
    slopes = (offsets @ basis)/np.maximum(depth[ids, None, None], 8.)
    owner = np.repeat(ids, len(offsets))
    slope = slopes.reshape(-1, 3)
    path = np.full((len(owner), size, 3), np.nan)
    path[:, 0] = record['nuclei_xyz'][owner]
    face = np.full(len(owner), -1, int)
    count = np.zeros(len(owner), int)
    active = np.ones(len(owner), bool)
    for k in range(size-1):
        js = np.flatnonzero(active & (k < steps[owner]+5))
        if not len(js):
            break
        rows = owner[js]
        xyz = path[js, k]
        heading = _unit(delta[rows, np.minimum(k, steps[rows]-1)] + slope[js])
        nxt, tri, failed = _advance(record, volume, tree, xyz, heading, p.step_um)
        hit = tri >= 0
        face[js[hit]] = tri[hit]
        count[js[hit]] = k+1
        active[js[hit | failed]] = False
        path[js, k+1] = nxt
    endpoint = path[np.arange(len(owner)), count]
    good = (face >= 0) & (np.linalg.norm(endpoint-traced['xyz'][owner], axis=1) <= 1.25*p.search_um)
    return dict(path=path[good], face=face[good], steps=count[good], xyz=endpoint[good]), owner[good]


def _separate(xyz, rows, cost, end, choice, weight):
    """Break near ties. Keep the independent route if evidence is weak or unique."""
    selected = choice.copy()
    if weight == 0.:
        return selected
    n = len(choice)
    # Each alternative must improve on the original flow path, stay within
    # a small cost margin and land on observed, non-bright tissue.
    eligible = ((cost < cost[rows]) & (cost <= cost[choice[rows]]+.05) & (end < .55))
    options = [[] for _ in range(n)]
    for j in np.flatnonzero(eligible):
        options[rows[j]].append(j)
    for _ in range(3):
        points = xyz[selected]
        close = cKDTree(points).query(points, k=2)[0][:, 1] < 1.8
        changed = False
        for i in np.flatnonzero(close | (choice != selected)):
            if not options[i]:
                continue
            idx = np.array([choice[i], *options[i]])
            d = np.linalg.norm(points-points[i], axis=1)
            neighbors = (d < 1.8+np.linalg.norm(xyz[idx]-points[i], axis=1).max())
            neighbors[i] = False
            if not neighbors.any():
                continue
            diff = xyz[idx, None]-points[neighbors]
            penalty = np.maximum(1.-(diff**2).sum(axis=2)/1.8**2, 0.)**2
            j = idx[np.argmin(cost[idx]+weight*penalty.sum(axis=1))]
            if j != selected[i]:
                selected[i] = j
                points[i] = xyz[j]
                changed = True
        if not changed:
            break
    return selected


def refine(record, volume, traced, relative, p):
    """Compare paths through raw Bcat, then optionally resolve near ties."""
    proposals, owner = _proposals(record, volume, traced, p)
    n = len(traced['xyz'])
    rows = np.r_[np.arange(n), owner]
    candidates = {key: np.concatenate((traced[key], val)) for key, val in proposals.items()}
    distance = np.linalg.norm(candidates['xyz']-traced['xyz'][rows], axis=1)
    wall = np.vstack([wall_exposure(volume, a) for a in np.array_split(candidates['path'], len(rows)//1200+1)])
    end = surface_value(record, candidates['xyz'], relative)
    cost = .6*wall[:, 0] + .09*wall[:, 1] + .03*wall[:, 2]
    # Missing measurements cannot improve a proposal's endpoint score.
    base = np.nan_to_num(np.clip(end[rows], 0., 1.), nan=.5)
    cost += p.surface_weight*np.where(np.isfinite(end) & np.isfinite(end[rows]),
                                     np.clip(end, 0., 1.), base)
    cost += .009*distance**2
    cost = np.nan_to_num(cost, nan=1.e6)
    best = np.full(n, np.inf)
    np.minimum.at(best, rows, cost)
    choice = np.full(n, len(rows), int)
    ok = cost <= best[rows]
    np.minimum.at(choice, rows[ok], np.flatnonzero(ok))
    selected = _separate(candidates['xyz'], rows, cost, end, choice, p.separation_weight)
    gap = np.linalg.norm(candidates['xyz']-candidates['xyz'][choice[rows]], axis=1)
    ambiguous = np.zeros(n, bool)
    np.logical_or.at(ambiguous, rows, (cost <= best[rows]+.035) & (gap > 2.))

    def result(idx):
        return dict(traced, **{k: data[idx] for k, data in candidates.items()},
                    ambiguous=ambiguous, tie_changed=idx != choice, cost=cost[idx])
    return result(choice), result(selected)

