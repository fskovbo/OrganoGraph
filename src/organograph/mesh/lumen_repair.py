"""Recover apical cavities along detected basal crypts and join separated lumens."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def crypt_axes(vertices, d_crypts):
    """Section centroids from the project's HKS tip-to-neck geodesic coordinate."""
    distance = np.asarray(d_crypts)
    if distance.ndim != 2 or distance.shape[1] != len(vertices):
        raise ValueError("Crypt coordinates must use the original basal vertex order")
    levels = np.arange(.15, 1.51, .075)
    axes = []
    for t in distance:
        sections = [vertices[abs(t-level) < .08] for level in levels]
        if any(len(part) == 0 for part in sections[:10]):
            raise ValueError("The crypt coordinate does not span tip to neck")
        axes.append(np.array([part.mean(axis=0) for part in sections if len(part)]))
    return axes


def _box(points, shape, pad):
    return tuple(slice(max(0, int(np.floor(a-pad))), min(n, int(np.ceil(b+pad))+1))
                 for a, b, n in zip(points.min(0), points.max(0), shape))


def _start(box):
    return np.array([s.start for s in box])


def _ball(radius):
    r = int(np.ceil(radius))
    return sum(x*x for x in np.ogrid[-r:r+1, -r:r+1, -r:r+1]) <= radius**2


def _components(mask, min_voxels):
    cc, _ = ndi.label(mask)
    sizes = np.bincount(cc.ravel())
    ids = np.argsort(-sizes[1:]) + 1
    return cc, ids[sizes[ids] >= min_voxels]


def _channels(images, box, ratio, step):
    shape = tuple(s.stop-s.start for s in box)
    for image in images:
        crop = ndi.affine_transform(image, np.diag(ratio), offset=_start(box)*ratio,
                                    output_shape=shape, output=np.float32, order=1)
        yield ndi.gaussian_filter(crop, .55/step)


def _dark_interior(axis, envelope, observed, images, ratio, step):
    """Find a dark bulb near the predicted axis using adjacent tissue as reference."""
    box = _box(axis, envelope.shape, 16./step)
    axis = axis - _start(box)
    # Use a densely sampled guide to avoid scallops between section centers.
    distance = np.r_[0., np.linalg.norm(np.diff(axis, axis=0), axis=1).cumsum()]
    q = np.arange(0., distance[-1], 1.)
    curve = np.column_stack([np.interp(q, distance, a) for a in axis.T])
    outer = envelope[box]
    eligible = (ndi.distance_transform_edt(outer)*step > 4.) & ~observed[box]
    ijk = np.argwhere(eligible)
    radius, index = cKDTree(curve).query(ijk, distance_upper_bound=14./step)
    valid = np.isfinite(radius)
    radius, index, ijk = radius[valid]*step, index[valid], ijk[valid]
    if not len(ijk):
        return box, np.zeros_like(outer)
    station = np.searchsorted((distance[1:]+distance[:-1])/2, index)
    normalized = []
    for field in _channels(images, box, ratio, step):
        values = field[tuple(ijk.T)]
        ring = radius > 8.
        if not ring.any():
            return box, np.zeros_like(outer)
        med = np.median(values[ring])
        reference = np.full(len(axis), max(med, 1.), dtype=float)
        for k in range(len(axis)):
            local = values[ring & (station == k)]
            if len(local) > 60:
                reference[k] = max(1., np.median(local))
        reference = ndi.gaussian_filter1d(reference, 1.)
        normalized.append(values / reference[station])
    bcat, dapi = normalized
    # Nuclear staining is low throughout the lumen. Bright Bcat ridges
    # limit growth into weakly stained tissue, especially in the neck.
    dark = ((dapi < .60) & (bcat < 1.18) & (radius < 11.5)
            & (.78*dapi + .22*bcat < .65))
    mask = np.zeros_like(outer)
    mask[tuple(ijk[dark].T)] = True
    mask = ndi.binary_opening(mask, _ball(1.4/step))
    mask = ndi.binary_closing(mask, _ball(1.3/step))
    # Remove small side protrusions relative to the local caliber. Rebuild
    # from inscribed balls, retaining thin shafts far from a wider bulb.
    mask = ndi.binary_fill_holes(mask)
    if not mask.any():
        return box, mask
    region = _box(np.argwhere(mask), mask.shape, 2)
    width = ndi.distance_transform_edt(mask[region])*step
    local = ndi.maximum_filter(width, size=2*round(7./step)+1)
    centers = width >= np.minimum(3., .72*local)
    clean = np.zeros_like(width, bool)
    for r in np.arange(1., 3.01, .5):
        seeds = centers & (width >= r)
        if seeds.any():
            clean |= ndi.distance_transform_edt(~seeds)*step <= r
    mask[region] &= ndi.binary_dilation(clean, _ball(1./step))
    cc, ids = _components(mask, 20./step**3)
    # Require a substantial, centrally located distal seed. A dim spot
    # elsewhere in the villus must not create a new lumen.
    seed = (radius <= 5.) & (station >= 2) & (station <= 8)
    hits = np.bincount(cc[tuple(ijk[seed].T)], minlength=cc.max()+1)
    if not len(ids) or hits[ids].max()*step**3 < 75.:
        return box, np.zeros_like(mask)
    central = np.bincount(cc[tuple(ijk[radius < 4.5].T)], minlength=cc.max()+1)
    return box, ndi.binary_fill_holes(np.isin(cc, ids[central[ids]*step**3 >= 50.])) & eligible


def _path(cost, start, end):
    """Minimum integrated voxel cost over all boundary pairs, with 26-connectivity."""
    allowed = np.isfinite(cost)
    ids = np.full(cost.shape, -1, np.int32)
    ids[allowed] = np.arange(allowed.sum())
    rows, cols, weights = [], [], []
    for delta in product((-1, 0, 1), repeat=3):
        if delta <= (0, 0, 0):
            continue
        a = tuple(slice(max(0, -s), n-max(0, s)) for n, s in zip(cost.shape, delta))
        b = tuple(slice(max(0, s), n-max(0, -s)) for n, s in zip(cost.shape, delta))
        valid = allowed[a] & allowed[b]
        rows.append(ids[a][valid])
        cols.append(ids[b][valid])
        weights.append(.5*np.linalg.norm(delta)*(cost[a][valid]+cost[b][valid]))
    count = int(allowed.sum())
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(count, count)).tocsr()
    sources = ids[start & allowed]
    targets = ids[end & allowed]
    if not len(sources) or not len(targets):
        raise ValueError("Insufficient clearance to place an internal lumen tube")
    dist, pred, _ = dijkstra(graph, directed=False, indices=sources, min_only=True, return_predecessors=True)
    tip = targets[dist[targets].argmin()]
    if not np.isfinite(dist[tip]):
        raise ValueError("No internal path between lumen components")
    path = [tip]
    while pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    return np.argwhere(allowed)[path]


def _bridge(cc, first, second, ends, envelope, images, ratio, step, radius):
    """Search an interior corridor, favoring low fluorescence and basal clearance."""
    box = _box(ends, cc.shape, 13./step)
    left, right = cc[box] == first, cc[box] == second
    outer = envelope[box]
    clear = ndi.distance_transform_edt(outer)*step
    tissue = (cc[box] == 0) & (clear > 3.)
    cost = 1. + 2.*np.maximum(0., 1.-clear/10.)**2
    for field, weight in zip(_channels(images, box, ratio, step), (1., 3.)):
        ref = max(1., np.median(field[tissue])) if tissue.any() else 1.
        cost += weight*np.clip(field/ref, 0., 2.)**2
    cost[clear < radius + 1.] = np.inf
    # Bound the search to a prolate region around the shortest geometric gap.
    span = np.linalg.norm(ends[1]-ends[0])*step
    detour = (ndi.distance_transform_edt(~left)+ndi.distance_transform_edt(~right))*step
    cost[detour > span+10.] = np.inf
    path = _path(cost, left, right)
    smooth = ndi.gaussian_filter1d(path.astype(float), 1./step, axis=0, mode='nearest')
    smooth[[0,-1]] = path[[0,-1]]
    center = np.zeros_like(outer)
    center[tuple(np.rint(smooth).astype(int).T)] = True
    tube = ndi.binary_dilation(center, _ball(radius/step))
    if not outer[tube].all():
        raise ValueError("Lumen tube would cross the basal wall")
    return box, tube, (smooth+_start(box))*step


def _join(mask, envelope, images, ratio, step, radius, minimum):
    """Join the nearest separated components, recomputing after each repair."""
    bridges = np.zeros_like(mask)
    paths = []
    while True:
        cc, ids = _components(mask, minimum/step**3)
        if not len(ids):
            raise ValueError("No substantial enclosed lumen")
        if len(ids) == 1:
            return cc == ids[0], bridges, paths
        edge = mask & ~ndi.binary_erosion(mask)
        main = np.argwhere(edge & (cc == ids[0]))
        other = np.argwhere(edge & np.isin(cc, ids[1:]))
        dist, index = cKDTree(main).query(other)
        i = dist.argmin()
        endpoints = np.array([main[index[i]], other[i]])
        box, tube, path = _bridge(cc, ids[0], cc[tuple(other[i])], endpoints, envelope,
                                  images, ratio, step, radius)
        bridges[box] |= tube & ~mask[box]
        mask[box] |= tube
        paths.append(path[:, ::-1])
        if len(_components(mask, minimum/step**3)[1]) >= len(ids):
            raise ValueError("Tube failed to connect the two cavities")


def restore_lumen(labels, label_id, bcat, dapi, axes_xyz, *, spacing_zyx, origin_xyz=(0., 0., 0.),
                  step=.5, tube_radius=1.8, min_volume=20.):
    """Return a physical-grid lumen, provenance, tube centerlines and per-crypt checks.

    Provenance 1 is supplied, 2 image-derived, 3 a connecting tube. No input
    is changed. All axes use physical XYZ. Grid arrays are ZYX.
    """
    if (bcat.shape != labels.shape or dapi.shape != labels.shape or labels.ndim != 3
            or label_id <= 0 or min(step, tube_radius, min_volume) <= 0):
        raise ValueError("Expected registered volumes, a positive label and positive dimensions")
    spacing = np.asarray(spacing_zyx, float)
    origin = np.asarray(origin_xyz, float)
    if (spacing.shape != (3,) or origin.shape != (3,) or np.any(spacing <= 0)
            or not np.isfinite([*spacing, *origin, step, tube_radius, min_volume]).all()):
        raise ValueError("Invalid spatial calibration")
    ratio = step / spacing
    shape = np.floor((np.array(labels.shape)-1)/ratio).astype(int)+1
    tissue = ndi.affine_transform(labels, np.diag(ratio), output_shape=shape, order=0) == label_id
    envelope = ndi.binary_fill_holes(tissue)
    raw = envelope & ~tissue
    components, keep = _components(raw, min_volume/step**3)
    if not len(keep):
        raise ValueError("No substantial enclosed lumen. Check the original mask.")
    raw = np.isin(components, keep)
    del components
    source = raw.astype(np.uint8)
    tree = cKDTree(np.argwhere(raw & ~ndi.binary_erosion(raw)))
    log = []
    images = (bcat, dapi)
    for i, xyz in enumerate(axes_xyz):
        xyz = np.asarray(xyz, float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 9 or not np.isfinite(xyz).all():
            raise ValueError("Provide a sampled HKS crypt axis in physical XYZ")
        axis = ((xyz-origin)/step)[:, ::-1]
        if ((axis[3:9] < 0) | (axis[3:9] > shape-1)).any():
            raise ValueError("Check registration of crypt axes to the fluorescence crop")
        gap = tree.query(axis[3:9])[0].min()*step
        entry = dict(crypt=i, gap_um=gap, added_um3=0., status='Supplied')
        log.append(entry)
        if gap <= 8. or raw[tuple(np.rint(axis[3:9]).astype(int).T)].any():
            continue
        box, dark = _dark_interior(axis, envelope, raw, images, ratio, step)
        add = dark & (source[box] == 0)
        source[box][add] = 2
        entry.update(status='Recovered' if add.any() else 'No dark bulb', added_um3=add.sum()*step**3)
    mask, tube, paths = _join(source > 0, envelope, images, ratio, step, tube_radius, min_volume)
    # A thin connection in the input can break during opening or contour
    # smoothing. Join separated cores as well as fully disjoint cavities.
    cores = ndi.binary_erosion(mask, _ball(1./step))
    if len(_components(cores, min_volume/step**3)[1]) > 1:
        _, reinforcement, extra = _join(cores, envelope, images, ratio, step, tube_radius, min_volume)
        tube |= reinforcement & ~mask
        mask |= reinforcement
        paths.extend(extra)
    source[tube] = 3
    source[~mask] = 0
    return source, [p+origin for p in paths], log

def corrected_tissue(labels, label_id, source, spacing_zyx, *, step=.5):
    """Carve only new cavity voxels from the target tissue, on its original grid."""
    result = np.array(labels, copy=True)
    if np.any(source >= 2):
        ratio = np.asarray(spacing_zyx)/step
        # Include the observed overlap near repair seams, avoiding a thin
        # residual membrane between the two resampled components.
        mask = (source > 0) & ndi.binary_dilation(source >= 2, iterations=2)
        carved = ndi.affine_transform(mask, np.diag(ratio), output_shape=labels.shape, order=0)
        result[carved & (labels == label_id)] = 0
    return result
