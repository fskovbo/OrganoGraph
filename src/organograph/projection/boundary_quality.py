"""Surface image quality proxies. No fitted polygons, nuclei or training labels."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .membrane_tracking import _basis


def local_limits(surface, values, radius_um=8., batch=64):
    """Notebook 04's area-weighted P10/P90 for a matrix of matched raw maps.

    Share each shortest-path search across the methods. Require a common
    measurement mask to prevent changes in support driving the comparison.
    """
    valid = np.isfinite(values)
    if not (valid == valid[:, :1]).all():
        raise ValueError('Compare projections on the same measurement mask')
    out = np.full((2,*values.shape), np.nan)
    rows = np.flatnonzero(valid[:,0])
    cols = np.arange(values.shape[1])
    for lo in range(0, len(rows), batch):
        ids = rows[lo:lo+batch]
        dist = dijkstra(surface.graph, indices=ids, limit=radius_um)
        for i, d in zip(ids, dist):
            ball = np.flatnonzero(np.isfinite(d))
            js = ball[valid[ball,0]]
            area = surface.area[js]
            if len(js) < 10 or area.sum() < .5*surface.area[ball].sum():
                continue
            x = values[js]
            order = np.argsort(x, axis=0, kind='stable')
            samples = np.take_along_axis(x, order, axis=0)
            weights = area[order]
            cdf = (weights.cumsum(axis=0)-.5*weights)/weights.sum(axis=0)
            for k, q in enumerate((.1, .9)):
                right = np.minimum((cdf < q).sum(axis=0), len(js)-1)
                left = np.maximum(0, right-1)
                a, b = cdf[left,cols], cdf[right,cols]
                t = np.clip((q-a)/np.maximum(b-a, 1.e-12), 0., 1.)
                out[k,i] = (1-t)*samples[left,cols]+t*samples[right,cols]
    return out


def angular_probes(surface, normals):
    """Sample three rings of 12 points, using only the local connected sheet."""
    tree = cKDTree(surface.v)
    basis = _basis(normals)
    adjacency = surface.graph.astype(bool)
    adjacency.setdiag(True)
    reach = adjacency @ adjacency
    reach = reach @ reach @ adjacency
    probes = []
    for radius in (.75, 1.5, 2.25):
        for theta in np.arange(12)*np.pi/6:
            query = surface.v + radius*(basis[:,0]*np.cos(theta)+basis[:,1]*np.sin(theta))
            d, idx = tree.query(query, k=3)
            rows = np.repeat(np.arange(len(query)), 3)
            js = idx.ravel()
            local = np.asarray(reach[rows,js]).ravel()
            w = local * np.maximum(1.-(d.ravel()/1.35)**2, 0.)**2/(d.ravel()**2+.01)
            operator = csr_matrix((w.astype(np.float32), (rows, js)), shape=surface.graph.shape)
            operator.eliminate_zeros()
            probes.append(operator)
    return probes


def sample_rings(probes, values):
    valid = np.isfinite(values)
    mask = valid.astype(np.float32)
    signal = np.where(valid, values, 0.).astype(np.float32)
    samples = []
    for operator in probes:
        mass = operator @ mask
        samples.append(np.divide(operator @ signal, mass, out=np.full_like(signal,np.nan), where=mass>1.e-6))
    return np.asarray(samples).reshape(3,12,-1)


def _half_width(center, transverse):
    """Interpolated first half-height crossing relative to the 2.25 µm flank."""
    half = .5*(center+transverse[-1])
    above = center
    width = np.full_like(center, np.nan)
    for k, below in enumerate(transverse):
        crossed = (above >= half) & (below <= half) & np.isnan(width)
        fraction = (above-half)/np.maximum(above-below, 1.e-8)
        width[crossed] = .75*(k+fraction[crossed])
        above = below
    return width


def structures(center, rings):
    """Local cross-sections, flanked gaps and 3-arm evidence in normalized units."""
    far = rings[2]
    near = rings[1]
    measured = np.isfinite(center) & np.isfinite(rings).all(axis=(0,1))
    # Two opposed bright arms with darker flanks predict a bridge at the center.
    arms = np.minimum.reduce([near[:6], near[6:], far[:6], far[6:]])
    flanks = np.roll(np.maximum(near[:6], near[6:]), 3, axis=0)
    line = np.where(arms >= .45, arms-flanks, -np.inf)
    angle = np.argmax(line, axis=0)
    index = np.arange(len(center))
    bridge = measured & (line[angle,index] >= .20)
    gap = bridge & (center < .45)
    left = rings[:,(angle+3)%12,index]
    right = rings[:,(angle+9)%12,index]
    peak = bridge & (center >= .55) & (center >= np.maximum(left[0],right[0]))
    peak &= center-np.maximum(left[-1],right[-1]) >= .2
    width = _half_width(center,left) + _half_width(center,right)
    width[~peak] = np.nan
    # Four rotations of a Y. Take the weakest arm versus the brightest valley.
    tips = np.minimum(near, far).reshape(3,4,-1).min(axis=0)
    valleys = np.roll(far, 2, axis=0).reshape(3,4,-1).max(axis=0)
    y = np.clip(np.minimum(center, tips)-valleys, 0., 1.).max(axis=0)
    return dict(width=width, bridge=bridge, gap=gap, junction=np.where(measured, y, np.nan))


def isolated(surface, bright, max_area=4.):
    """Flag small disconnected bright components by their barycentric area."""
    ids = np.flatnonzero(bright)
    result = np.zeros(len(bright), bool)
    if ids.size:
        _, components = connected_components(surface.graph[ids][:,ids], directed=False)
        area = np.bincount(components, weights=surface.area[ids])
        result[ids] = area[components] <= max_area
    return result


def measure(surface, probes, values, low, high, floor):
    """Measure raw maps on a common scale with limited gain in dim regions."""
    z = (values-low)/np.maximum(high-low, floor)
    local = structures(z, sample_rings(probes, z))
    bright = z >= .55
    small = isolated(surface, bright)
    local['isolated'] = small
    a = surface.area
    def average(x, ids):
        return np.average(x[ids], weights=a[ids]) if ids.any() else np.nan
    valid = np.isfinite(values) & np.isfinite(low+high) & (high>0)
    measured = np.isfinite(local['junction'])
    # Fraction of area supporting above-threshold three-arm features, plus
    # the continuous evidence over the full common evaluation surface.
    metrics = dict(contrast_pct=100*average((high-low)/np.maximum(high, 1.e-8), valid),
                   width_um=average(local['width'], np.isfinite(local['width'])),
                   continuity_pct=100*(1.-average(local['gap'],local['bridge'])),
                   junction_pct=100*average(local['junction'],measured),
                   y_area_pct=100*average(local['junction'] >= .2, measured),
                   isolated_pct=100*average(small, bright),
                   bridge_area_pct=100*average(local['bridge'], measured),
                   bright_area_pct=100*average(bright, valid),
                   peak_area_pct=100*average(np.isfinite(local['width']), measured))
    return metrics, local
