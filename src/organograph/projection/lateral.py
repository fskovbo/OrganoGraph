"""Estimate a basal-to-lumen direction field from tissue and measured Bcat.

All vectors and coordinates are physical XYZ. Grid arrays are channel-first
ZYX, with a one-voxel border matching apical_nuclei.tissue_direction.
"""
from dataclasses import dataclass

import igl
import numpy as np
from scipy import ndimage as ndi

from . import apical_nuclei as paths


@dataclass(frozen=True)
class Parameters:
    grid_um: float = 1.
    tensor_um: float = 1.15
    tensor_weight: float = 5.
    transport_um: float = 30.
    carry: float = .90
    spread_um: float = 1.45
    cycle_um: float = 10.
    cycle_tolerance_um: float = 2.5
    basal_weight: float = .8
    apical_weight: float = .48

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or min(vars(self).values()) < 0:
            raise ValueError('Field parameters must be finite and nonnegative')
        if not (0 < self.grid_um <= 1.5 and 0 < self.tensor_um and 0 < self.spread_um
                and 0 < self.cycle_tolerance_um and 0 < self.cycle_um <= self.transport_um
                and self.carry <= 1. and max(self.basal_weight, self.apical_weight) <= 1.):
            raise ValueError('Check spatial scales and direction weights')


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True).clip(1.e-9)


def dot(x, y):
    return np.einsum('...i,...i->...', x, y)


def sample(field, xyz, volume, p):
    coords = ((xyz-volume['origin_xyz'])[:, ::-1]/p.grid_um+1).T
    return np.stack([ndi.map_coordinates(g, coords, order=1) for g in field], axis=1)


def tissue(volume, xyz):
    coords = ((xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[:, ::-1].T
    return ndi.map_coordinates(volume['labels'], coords, order=0, cval=0) == volume['label_id']


def _tensor(volume, shape, p):
    """Masked structure tensor in log intensity on an isotropic intermediate grid."""
    spacing = np.asarray(volume['spacing_zyx'])
    step = min(.6, p.grid_um)
    ratio = step/spacing
    size = ((np.asarray(volume['image'].shape)-1)/ratio).astype(int)+1
    mask = ndi.affine_transform(volume['labels'], np.diag(ratio), output_shape=size,
                                order=0) == volume['label_id']
    inside = volume['labels'] == volume['label_id']
    raw = ndi.affine_transform(np.where(inside, volume['image'], 0), np.diag(ratio),
                               output_shape=size, order=1, output=np.float32)
    raw /= ndi.affine_transform(inside, np.diag(ratio), output_shape=size,
                                order=1, output=np.float32).clip(.01)
    del inside
    # Normalize inside the mask so luminal debris and the mask edge do not
    # contribute a spurious gradient. Ignore gradients right at either wall.
    raw = ndi.gaussian_filter(np.log1p(raw)*mask, .46/step)
    raw /= ndi.gaussian_filter(mask.astype(np.float32), .46/step).clip(.01)
    valid = ndi.binary_erosion(mask)
    gradients = np.gradient(raw, step)[::-1]
    del raw, mask
    # Cap the influence of a very bright isolated structure.
    scale = valid/np.maximum(1., np.sqrt(sum(g*g for g in gradients))/.65)
    for g in gradients:
        g *= scale
    transform = np.eye(3)*(p.grid_um/step)
    for i, j in zip(*np.triu_indices(3)):
        smoothed = ndi.gaussian_filter(gradients[i]*gradients[j], p.tensor_um/step)
        yield ndi.affine_transform(smoothed, transform, offset=-p.grid_um/step,
                                    output_shape=shape, order=1)


def steer(guide, tensor, weight):
    """Minimize |v-guide|² + weight vᵀJv with a contrast floor on normalized J.

    One observed wall constrains only the velocity across that wall. At
    intersecting walls both observed transverse directions constrain motion.
    """
    strength = np.trace(tensor, axis1=-2, axis2=-1)
    matrix = tensor*(weight/(strength+.012))[:, None, None]
    strength = strength/(strength+.012)
    matrix[:, np.arange(3), np.arange(3)] += 1.
    result = np.linalg.solve(matrix, guide[..., None])[..., 0]
    return unit(result), strength


def local_field(volume, p):
    guide = paths.tissue_direction(volume['labels'], volume['label_id'],
                                   volume['spacing_zyx'], p=paths.Parameters(grid_um=p.grid_um))
    shape = guide.shape[1:]
    components = np.asarray(list(_tensor(volume, shape, p))).reshape(6, -1)
    g = guide.reshape(3, -1).T
    local = np.zeros_like(g)
    strength = np.zeros(len(g), np.float32)
    ids = np.flatnonzero(np.linalg.norm(g, axis=1) > 1.e-6)
    for start in range(0, len(ids), 100000):
        idx = ids[start:start+100000]
        tensor = components[:, idx][[0,1,2,1,3,4,2,4,5]].T.reshape(-1, 3, 3)
        local[idx], strength[idx] = steer(g[idx], tensor, p.tensor_weight)
    return local.T.reshape(guide.shape), strength.reshape(shape), guide


def seeds(tracks, weights, sign):
    """Launch from the deepest measured position with a quality-weighted heading."""
    count = np.isfinite(tracks[..., 0]).sum(axis=1)
    use = (count >= 2) & (weights > 0) & np.isfinite(weights)
    x = tracks[use]
    end = x[np.arange(len(x)), count[use]-1]
    direction = sign*unit(end-x[:, 0])
    return end.astype(float), direction, weights[use]


def _vote_grid(shape, flat, direction, weight, sigma):
    """Smoothed vector consensus and mass. Opposing directions cancel."""
    def smooth(w):
        a = np.bincount(flat, weights=w, minlength=int(np.prod(shape))).reshape(shape)
        return ndi.gaussian_filter(a.astype(np.float32), sigma)
    mass = smooth(weight)
    votes = np.stack([smooth(weight*x) for x in direction.T])
    norm = np.linalg.norm(votes, axis=0)
    return votes/norm.clip(1.e-8), norm/(mass+.05)


def transport(seed, local, volume, p, sign):
    """Propagate observations through tissue, bending towards the local tensor field.

    All returned vectors point toward the lumen, even for apical seeds
    propagated in reverse. No fluorescence is passed between surfaces.
    """
    x, previous, w = seed
    shape = local.shape[1:]
    step = .65
    packets = []
    for k in range(int(p.transport_um/step)+1):
        if not len(x):
            break
        guide = sample(local, x, volume, p)
        agree = dot(previous, guide)
        valid = tissue(volume, x) & (agree > .15)
        # Discard tracks leaving the wall. Lower confidence for a sharp turn.
        w = (w*np.clip((agree+.1)/.6, 0., 1.))[valid]
        x = x[valid]
        d = unit(p.carry*previous[valid]+(1.-p.carry)*guide[valid])
        cell = np.rint((x-volume['origin_xyz'])[:, ::-1]/p.grid_um+1).astype(int)
        idx = np.ravel_multi_index(cell.T, shape)
        packets.append((idx, d, w*np.exp(-k*step/20.)))
        x = x+sign*step*d
        previous = d
    if not packets:
        return np.zeros_like(local), np.zeros(shape, np.float32)
    flat, vectors, weights = (np.concatenate(a) for a in zip(*packets))
    return _vote_grid(shape, flat, vectors, weights, p.spread_um/p.grid_um)


def blend(base, vote, fraction):
    """Only combine directions that face the same way."""
    agree = np.einsum('i...,i...->...', base, vote)
    weight = fraction*np.clip((agree-.2)/.45, 0., 1.)
    result = base + weight*(vote-base)
    return result/np.linalg.norm(result, axis=0).clip(1.e-8)


def round_trip(xyz, outward, inward, supported, volume, p):
    """Trace out with the apical estimate and back with the basal estimate.

    No retracing of the same velocity field. Unsupported journeys are missing.
    """
    steps = int(np.ceil(p.cycle_um/.6))
    x = xyz.copy()
    ok = tissue(volume, x)
    mass = np.zeros(len(x))
    for sign, field in ((-1, outward), (1, inward)):
        for _ in range(steps):
            d = sample(field, x, volume, p)
            ok &= (np.linalg.norm(d, axis=1) > .5)
            if sign == 1:
                mass += sample(supported[None], x, volume, p)[:, 0]/steps
            x += sign*(p.cycle_um/steps)*unit(d)
            ok &= tissue(volume, x)
    return np.where(ok & (mass > .1), np.linalg.norm(x-xyz, axis=1), np.nan)


def wall_cycles(record, volume, basal, inward, outward, p):
    """From basal ridges to within 1.5 µm of the apical triangles, then back.

    The return leg uses the independently transported apical field for the
    same arc length. Only completed routes through tissue have a return error.
    """
    v, f = record['vertices'], record['faces']
    tree = igl.AABB()
    tree.init(v, f)
    x = basal[0].copy()
    count = np.zeros(len(x), int)
    step = .6
    path = np.full((len(x), int(p.transport_um/step)+1, 3), np.nan, np.float32)
    path[:, 0] = x
    active = tissue(volume, x)
    for k in range(1, path.shape[1]):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        d = sample(inward, x[ids], volume, p)
        x[ids] += step*unit(d)
        good = (np.linalg.norm(d, axis=1) > .5) & tissue(volume, x[ids])
        hit = (tree.squared_distance(v, f, x[ids])[0] <= 1.5**2) & good
        count[ids[hit]] = k
        active[ids] = good & ~hit
        path[ids[good], k] = x[ids[good]]
    ok = count > 0
    returning = np.full_like(path, np.nan)
    returning[ok, 0] = x[ok]
    for k in range(1, path.shape[1]):
        ids = np.flatnonzero(ok & (count >= k))
        if not len(ids):
            break
        d = sample(outward, x[ids], volume, p)
        x[ids] -= step*unit(d)
        ok[ids] &= (np.linalg.norm(d, axis=1) > .5) & tissue(volume, x[ids])
        returning[ids, k] = x[ids]
    error = np.where(ok, np.linalg.norm(x-basal[0], axis=1), np.nan)
    return dict(forward=path, backward=returning, steps=count, error_um=error)


def combine(volume, local, basal, apical, anchors, p, *, record):
    b, sb = transport(basal, local, volume, p, 1)
    a, sa = transport(apical, local, volume, p, -1)
    inward = blend(local, b, p.basal_weight*sb)
    outward = blend(local, a, p.apical_weight*sa)
    error = round_trip(anchors, outward, inward, sb, volume, p)
    cycles = wall_cycles(record, volume, basal, inward, outward, p)
    # Gate basal influence near the lumen by independently predicted return
    # error. A missing check allows only a conservative contribution there.
    valid = np.isfinite(error)
    trust = np.where(valid, np.exp(-(error/p.cycle_tolerance_um)**2), .25)
    shape = sb.shape
    cell = np.rint((anchors-volume['origin_xyz'])[:, ::-1]/p.grid_um+1).astype(int)
    flat = np.ravel_multi_index(cell.T, shape, mode='clip')
    def smooth(weights):
        a = np.bincount(flat, weights=weights, minlength=sb.size).reshape(shape)
        return ndi.gaussian_filter(a.astype(np.float32), 2./p.grid_um)
    gate = (smooth(trust)+.01)/(smooth(None)+.01)
    reached = cycles['steps'] > 0
    if reached.any():
        x = cycles['backward'][reached, 0]
        cell = np.rint((x-volume['origin_xyz'])[:, ::-1]/p.grid_um+1).astype(int)
        flat = np.ravel_multi_index(cell.T, shape, mode='clip')
        score = np.exp(-(cycles['error_um'][reached]/p.cycle_tolerance_um)**2)
        gate *= (smooth(np.nan_to_num(score))+.06)/(smooth(None)+.06)
    agreement = np.clip(np.sum(inward*outward, axis=0), 0., 1.)
    fraction = p.basal_weight*sb*gate*agreement**4
    combined = blend(outward, b, fraction)
    return dict(direction=combined, basal_support=sb, apical_support=sa, basal_fraction=fraction,
                roundtrip_um=error, apical_only=outward,
                **{'cycle_'+k: v for k,v in cycles.items()})

