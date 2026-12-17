"""Compression-aware Bcat initialization. Distances and areas are in physical µm.

The principal frame uses the outward-normal convention (positive on a sphere).
Nuclei are deliberately absent from the shape model and all initial fitting.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..projection.lateral import dot, unit
from ..projection.membrane_tracking import _basis
from . import bcat, bcat_polygons as poly


def surface_frame(surface, normals, radius):
    """Fit the differential of the normal using heat-weighted local covariances.

    Graph diffusion of the first and second moments avoids mixing nearby folds
    across the lumen. Regularize the two tangential normal derivatives jointly.
    """
    x = surface.v - surface.v.mean(0)
    n = unit(normals)
    xn = np.column_stack((x, n))
    moments = (x[:, :, None] * xn[:, None, :]).reshape(len(x), -1)
    # Two implicit steps approximate a Gaussian, using the existing mass matrix.
    def blur(a):
        return surface.smooth(surface.smooth(a, radius / np.sqrt(2)), radius / np.sqrt(2))

    mean = np.stack([blur(col) for col in xn.T], axis=1)
    cov = np.stack([blur(col) for col in moments.T], axis=1).reshape(len(x), 3, 6)
    cov -= mean[:, :3, None] * mean[:, None, :]
    normal = unit(mean[:, 3:])
    frame = _basis(normal)
    xx = frame @ cov[:, :, :3] @ frame.transpose(0, 2, 1)
    xn = frame @ cov[:, :, 3:] @ frame.transpose(0, 2, 1)
    d = np.linalg.solve(xx + np.eye(2) * 1.e-6, xn)
    k, basis = np.linalg.eigh((d + d.transpose(0, 2, 1)) / 2)
    direction = np.einsum('bi,bij->bj', basis[:, :, 0], frame)
    return dict(k=k, direction=direction, normal=normal)


def shape_samples(net, fields):
    """Measure width ratios on a previous membrane-only fit at several scales."""
    ids = list(net.cells)
    points = [np.array([net.xyz[j] for j in net.cells[c]]) for c in ids]
    centers = np.array([p.mean(0) for p in points])
    vertex = cKDTree(net.geometry.surface.v).query(centers)[1]
    strength = {e:net.edge_stats(e)['support'] for e in net.edges()}
    rows = []
    for c, p, v in zip(ids, points, vertex):
        edges = [tuple(sorted(e)) for e in zip(net.cells[c], np.roll(net.cells[c], -1))]
        support = np.mean([strength[e] for e in edges])
        area = net.cell_shape(c)['area']
        for scale, field in fields.items():
            k1, k2 = field['k'][v]
            n = net.cell_normals[c]
            direction = field['direction'][v]
            axis = poly._unit(direction - n * (n @ direction))
            uv = p @ np.column_stack([axis, np.cross(n, axis)])
            width = np.ptp(uv, axis=0)
            rows.append(dict(patch=c, vertex=v, scale=scale, k1=k1, k2=k2,
                             K=k1*k2, width_ratio=width[1]/max(.1, width[0]),
                             area=area, sides=len(p), support=support))
    return pd.DataFrame(rows)


def strata(K):
    """Fixed Gaussian curvature intervals, defined before the comparisons."""
    return np.select([K < -.003, K < -.001, K < 0, K < .001],
                     ['strong saddle', 'saddle', 'mild saddle', 'near flat'], 'convex')


def predictor(k, model):
    """Dimensionless log stretch, tapered to zero when either curvature vanishes."""
    lo, hi = k.T
    if model == 'round':
        return np.zeros(len(k))
    saddle = (lo < 0) & (hi > 0)
    geometric = np.log((1 - 6*np.minimum(lo, 0)) / np.maximum(.5, 1 - 6*hi))
    if model == 'offset':
        return np.where(saddle, geometric, 0.)
    if model == 'negative':
        return np.log1p(12*np.maximum(0., -lo))*np.clip(hi/.015, 0., 1.)
    if model == 'product':
        return np.where(saddle, np.sqrt(np.maximum(-lo*hi, 0.)), 0.)
    if model == 'tapered':
        return np.where(saddle, geometric * np.clip(-lo*hi/.0015, 0., 1.), 0.)
    raise ValueError(model)


def learn(samples, model):
    """Robust fit through the origin. No deformation at zero predicted compression."""
    from scipy.optimize import least_squares
    x = predictor(samples[['k1', 'k2']].to_numpy(), model)
    y = np.log(samples.width_ratio.to_numpy())
    select = ((samples.support >= .80) & samples.sides.between(5, 7)
              & (x > 0) & samples.area.between(8, 200)).to_numpy()
    if model in ('round','offset') or not select.any():
        return 1.
    return float(least_squares(lambda a: a[0]*x[select]-y[select], [1.], bounds=(0, 60),
                               loss='soft_l1', f_scale=.25).x[0])


def stretch(k, model, slope):
    return np.exp(np.clip(slope*predictor(k, model), 0., np.log(3.)))


def cross_validate(table):
    """Use a common 2 µm curvature grouping and width target for all candidates."""
    out = []
    for name in sorted(table.organoid.unique()):
        ref = table[(table.organoid==name) & (table.scale==2.)].set_index('patch')
        for scale, sub in table.groupby('scale'):
            train = sub[sub.organoid!=name]
            test = sub[sub.organoid==name].set_index('patch').loc[ref.index]
            for model in ('round','offset','negative','product','tapered'):
                slope = learn(train, model)
                predicted = stretch(test[['k1','k2']].to_numpy(), model, slope)
                # Account for rotation of the predicted axis between scales.
                cos = np.sum(ref[['dx','dy','dz']].values * test[['dx','dy','dz']].values, axis=1)
                aligned = (2*cos**2 - 1)*np.log(predicted)
                out.append(pd.DataFrame(dict(organoid=name, patch=ref.index, model=model,
                        scale=scale, slope=slope, K=ref.K, group=strata(ref.K),
                        observed=ref.width_ratio, stretch=predicted,
                        error=abs(aligned-np.log(ref.width_ratio)),
                        bias=aligned-np.log(ref.width_ratio), support=ref.support, sides=ref.sides)))
    return pd.concat(out, ignore_index=True)


@dataclass(frozen=True)
class Initialization:
    """Relative strengths of the geometric changes. Zero reproduces the old metric."""
    model: str = 'product'
    smoothing: float = .85
    spacing: float = .85
    size: float = .45
    merge: float = .5
    prominence: float = .10
    verify_seeds: bool = False


def metric_mesh(surface, field, ratio, settings):
    """Local primal and dual metrics, with physical coordinates left unchanged."""
    from copy import copy
    from scipy.sparse import coo_matrix, diags

    adjusted = copy(surface)
    a, b = surface.edges.T
    edge = unit(surface.v[a] - surface.v[b])
    direction = field['direction']
    cos2 = .5*(dot(edge, direction[a])**2 + dot(edge, direction[b])**2)
    s = np.sqrt(ratio[a]*ratio[b])
    aspect = s**settings.spacing
    size = ratio**(-settings.size)
    area_factor = np.sqrt(size[a]*size[b])
    # Lengths in standardized coordinates, including the perpendicular dual edge.
    adjusted.area = surface.area / size
    adjusted.length = surface.length*np.sqrt((cos2*aspect + (1.-cos2)/aspect)/area_factor)
    adjusted.dual_length = surface.dual_length*np.sqrt(((1.-cos2)*aspect + cos2/aspect)/area_factor)
    def symmetric(w):
        return coo_matrix((np.r_[w,w], (np.r_[a,b], np.r_[b,a])), shape=surface.graph.shape).tocsr()
    adjusted.graph = symmetric(adjusted.length)
    # Smaller diffusivity across compressed membranes. Do not blur more along
    # their length than the original physical scale.
    weight = np.exp(-2.*settings.smoothing*np.log(s)*cos2)/np.sqrt(3.)
    affinity = symmetric(weight)
    adjusted.laplacian = diags(np.asarray(affinity.sum(axis=1)).ravel())-affinity
    return adjusted


def _merge_evidence(surface, labels, evidence, field, ratio, weight):
    """Resist a weak-interface merge if it produces a highly distorted union.

    Evaluate moments of each pair in compression-corrected coordinates. A tiny
    dark fragment does not constitute a second plausible cell.
    """
    if not weight:
        return evidence
    edge = surface.edges
    uv = labels[edge]
    cut = (uv[:,0]!=uv[:,1]) & (uv.min(1)>=0)
    pairs, inverse = np.unique(np.sort(uv[cut], axis=1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    length = surface.dual_length[cut]
    shared = np.bincount(inverse, weights=length)
    strength = np.bincount(inverse, weights=length*evidence[edge[cut]].mean(1))/shared
    valid = labels>=0
    area = np.bincount(labels[valid], weights=surface.area[valid])
    hood = np.flatnonzero((strength<.30) & (strength>.09) & (area[pairs].min(1)>9))
    buckets = np.split(np.flatnonzero(valid)[np.argsort(labels[valid])],
                       np.cumsum(np.bincount(labels[valid]))[:-1])
    add = np.zeros(len(pairs))
    for j in hood:
        a,b = pairs[j]
        ids = np.r_[buckets[a],buckets[b]]
        scale = np.median(ratio[ids])
        if scale<=1.05:
            continue
        x = surface.v[ids]
        v = ids[np.argmin(np.linalg.norm(x-x.mean(0),axis=1))]
        axis = field['direction'][v]
        coords = x@np.stack([axis*np.sqrt(scale), np.cross(field['normal'][v],axis)/np.sqrt(scale)],1)
        vals = np.linalg.eigvalsh(np.cov(coords.T))
        aspect = np.sqrt(vals[1]/max(.05, vals[0]))
        add[j] = weight*.18*np.clip((aspect-1.6)/1.1, 0., 1.)
    # Only vertices on plausible shared ridges can gain protection.
    bonus = np.zeros(len(labels))
    np.maximum.at(bonus, edge[cut].ravel(), np.repeat(add[inverse], 2))
    return np.minimum(evidence+bonus, 1.)


def initialize(surface, z, field, ratio, settings, *, fit_parameters=None):
    """Anisotropic seed suppression, minimax flood, union review and shape prior."""
    mesh = metric_mesh(surface, field, ratio, settings)
    p = fit_parameters or bcat.FitParameters(shape_index_penalty=.09, seed_prominence=settings.prominence)
    flood = mesh.smooth(z['normalized_excess'], p.smoothing_um)
    evidence = np.clip(flood, 0., 1.)
    seeds, persistence = bcat.persistent_minima(mesh, flood, prominence=p.seed_prominence,
                                    spacing_um=p.seed_spacing_um, max_evidence=p.seed_max_evidence)
    if settings.verify_seeds:
        # A newly resolved minimum should have either scale-space support
        # or a deep valley in the less smoothed field.
        original = surface.v[z['seeds']]
        near = cKDTree(original).query(surface.v[seeds])[0]<1.4
        strong = (persistence[seeds]>.17)&(flood[seeds]<.40)
        seeds = seeds[near|strong]
    seeds = seeds[z['quality'][seeds]>=p.min_raw_quality]
    initial = bcat.watershed(mesh, flood, seeds)
    merge = _merge_evidence(mesh, initial, evidence, field, ratio, settings.merge)
    merged, _ = bcat.merge_basins(mesh, initial, merge, p)
    protected = [s[np.argmin(flood[s])] for c in np.unique(merged[seeds])
                 for s in [seeds[merged[seeds]==c]]]
    labels, _ = bcat.refine_partition(mesh, merged, evidence, p, protected=protected)
    return dict(seeds=seeds, watershed=initial, merged=merged, fitted=labels,
                evidence=evidence, quality=z['quality'], normalized_excess=z['normalized_excess'])



class ShapeMetric:
    """Freeze a soft anisotropic shape prior at the original junction anchors."""
    def __init__(self, surface, field, ratio, strength=1., size=.45):
        self.tree = cKDTree(surface.v)
        self.field, self.ratio = field, ratio
        self.strength, self.size = strength, size
        self.cache = {}

    def __call__(self, net, c):
        # A proposed network can reuse IDs for different trial junctions.
        # Cache only the stable cycles. Derive a new frame for altered polygons.
        cycle = net.cells[c]
        item = self.cache.get(c)
        # Clones share an immutable cycle tuple. A freshly created tuple can
        # reuse all the same corner numbers while referring to new anchors.
        if item is not None and item[0] is cycle:
            return item[1]
        point = np.mean([net.anchors[j] for j in cycle], axis=0)
        v = self.tree.query(point)[1]
        ratio = self.ratio[v]**self.strength
        transform = None
        if ratio > 1.001:
            xy = self.field['direction'][v] @ poly._basis(net.cell_normals[c])
            if np.linalg.norm(xy)>.5:
                x,y = poly._unit(xy)
                transform = np.array([[x,-y],[y,x]]) * [np.sqrt(ratio), 1./np.sqrt(ratio)]
        value = transform, ratio**(-self.size)
        if item is None:
            self.cache[c] = cycle, value
        return value

