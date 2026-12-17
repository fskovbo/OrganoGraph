"""Bcat-only polygons on the apical surface and direct, many-to-one occupancy."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from organograph.projection import adaptive
from . import bcat, bcat_polygons as poly
from .nucleus_assignment import PatchIndex


INITIAL = bcat.FitParameters(
    smoothing_um=.22, seed_prominence=.05, seed_spacing_um=1.6, seed_max_evidence=.60,
    merge_below=.22, min_area_um2=4.5, max_area_um2=60., max_gap_um=3.,
    shape_index_penalty=.09)
# The shared fitter uses fixed chart margins and topology search steps as well
# as configurable lengths. One fitting unit is half a micron throughout that
# stage, so the 18–240 area prior becomes 4.5–60 µm². All exports are in µm.
UNITS_PER_UM = 2.
POLYGONS = poly.PolygonParameters(geometry_weight=.45, side_penalty=5., proposals_to_refine=1)


def _fields(surface, values):
    """Estimate P10, P50, P90 together on the same intrinsic balls as notebook 25."""
    balls, spread = adaptive._neighborhoods(surface, adaptive.AdaptiveParameters(site_spacing_um=3.))
    quantiles = np.full((balls.shape[0], 3), np.nan)
    for i, (start, end) in enumerate(zip(balls.indptr[:-1], balls.indptr[1:])):
        patch = values[balls.indices[start:end]]
        w = balls.data[start:end]
        order = np.argsort(patch)
        mass = np.cumsum((w*np.isfinite(patch))[order])
        if mass[-1] >= .5*w.sum():
            ranks = np.searchsorted(mass, mass[-1]*np.array([.1, .5, .9]))
            quantiles[i] = patch[order[ranks]]
    weight = spread @ np.isfinite(quantiles).astype(float)
    low, median, high = ((spread @ np.nan_to_num(quantiles))/np.where(weight > 0, weight, np.nan)).T
    # The fitter divides excess by the local span. Use the measured mean
    # with unity gain so its independent noise check also sees the raw field.
    return dict(original_mean=values, equalized=values, gain=np.ones_like(values),
                local_low=low, local_median=median, local_high=high)


def fit(mesh, mean, *, initial=INITIAL, polygons=POLYGONS):
    """Fit shared surface curves before seeing any projected nucleus coordinates."""
    fields = _fields(bcat.SurfaceGraph(mesh), np.asarray(mean))
    init = bcat.initialize_bcat_surface(mesh, fields, initial)
    s = init['surface']
    if len(init['seeds']) < 4:
        raise ValueError('Insufficient Bcat interiors for a closed polygon network')
    scaled = bcat.SurfaceGraph(SimpleNamespace(v=s.v*UNITS_PER_UM, f=s.f))
    net, labels = poly.network_from_partition(dict(init, surface=scaled), polygons)
    # A basin touching an open mesh boundary may wind around the entire
    # fitted neighborhood. Its inner contour encloses the *other* patches.
    for patch in np.unique(labels[s.boundary_vertices]):
        if patch in net.cells:
            del net.cells[patch]
            net.omitted.append(dict(cell=int(patch), reason='truncated by mesh boundary'))
    if not net.cells:
        raise ValueError('No closed Bcat patches')
    net.set_area_targets()
    net.optimize()
    net, proposals = poly.improve_topology(net)
    return describe(net, init, proposals, initial)


def describe(net, init, proposals, initial=INITIAL):
    """Measure an existing half-micron network on its original physical surface."""
    s = init['surface']
    scaled = net.geometry.surface
    data = poly.describe_network(net)
    index = PatchIndex(net, data)
    edges = data['edges']
    cells = data.pop('cells').rename(columns={'cell_id': 'patch_id'})
    cells['chart_error'] = cells.patch_id.map(index.errors).fillna('')
    cells['usable'] = cells.geometry_valid & cells.chart_error.eq('')
    # Count missing or ambiguous coverage separately. No nearest-centre fallback.
    for patch in cells.loc[~cells.usable, 'patch_id']:
        index.regions.pop(patch, None)
    # Face-centre quadrature estimates area on the curved surface. Nuclei use
    # their exact endpoints below, even when a triangle straddles a border.
    owners, _ = index.locate(scaled.centres)
    ok = owners >= 0
    area = np.bincount(owners[ok], weights=s.face_area[ok], minlength=cells.patch_id.max()+1)
    unresolved = cells.usable & (area[cells.patch_id] == 0)
    cells.loc[unresolved, 'usable'] = False
    cells.loc[unresolved, 'chart_error'] = 'no uniquely covered triangle'
    for patch in cells.loc[unresolved, 'patch_id']:
        index.regions.pop(patch)
    cells['area_um2'] = np.where(cells.usable, area[cells.patch_id], np.nan)
    cells['tangent_area_um2'] /= UNITS_PER_UM**2
    edges['surface_length_um'] /= UNITS_PER_UM
    data['segments'] /= UNITS_PER_UM
    data['corners'] /= UNITS_PER_UM
    edges['weak'] = (~edges.valid | (edges.support < .4) | (edges.observed_fraction < .85)
                     | (edges.raw_quality < .15))
    flagged = edges.loc[edges.weak, ['cell_a', 'cell_b']].to_numpy().ravel()
    cells['weak_edges'] = cells.patch_id.map(pd.Series(flagged).value_counts()).fillna(0).astype(int)
    cells['supported'] = (cells.usable & cells.degree_ok & cells.weak_edges.eq(0)
                          & cells.area_um2.between(initial.min_area_um2, initial.max_area_um2))
    data.update(patches=cells, proposals=proposals, seeds=init['seeds'], face_patch=owners,
                evidence=init['evidence']['evidence'], initializer=init['fitted'])
    return data, index


def direct_assignment(index, points):
    """Accept a unique same-sheet hit, keeping all occupants and all unmatched rows."""
    points = np.asarray(points, float)*UNITS_PER_UM
    owners, hits = index.locate(points)
    margin = np.full(len(points), np.nan)
    for i in np.flatnonzero(owners >= 0):
        distance, _ = index.regions[owners[i]].boundary_distance(points[i])
        margin[i] = distance/UNITS_PER_UM
    return pd.DataFrame(dict(patch_id=owners, hits=hits, margin_um=margin))



def boundary_preview(data, points, *, eligible=None, width_um=.45):
    """Offer only isolated double-to-empty moves at a shared side, in one pass.

    A second possible destination or source cancels the offer. Keep the
    original coordinates and direct assignments, including any unresolved hits.
    """
    if not np.isfinite(width_um) or width_um < 0:
        raise ValueError('Boundary width must be finite and nonnegative')
    points = np.asarray(points, float)
    direct = data['direct']
    owner = direct.patch_id.to_numpy()
    preview = owner.copy()
    if not width_um:
        return preview
    eligible = np.ones(len(owner), bool) if eligible is None else np.asarray(eligible, bool)
    patches = data['patches']
    good = set(patches.loc[patches.usable & (patches.weak_edges <= 1)
                           & (patches.boundary_support >= .65), 'patch_id'])
    counts = direct.patch_id.value_counts()
    offers = []
    for edge in data['edges'].itertuples():
        a, b = edge.cell_a, edge.cell_b
        if edge.weak or edge.inferred or a not in good or b not in good:
            continue
        if counts.get(b, 0) == 2:
            a, b = b, a
        if counts.get(a, 0) != 2 or counts.get(b, 0) != 0:
            continue
        rows = np.flatnonzero(owner == a)
        if not eligible[rows].all():
            continue
        lo, hi = np.searchsorted(data['segment_edge'], [edge.edge_id, edge.edge_id+1])
        segments = data['segments'][lo:hi]
        if not len(segments):
            continue
        start = segments[:, 0]
        delta = segments[:, 1]-start
        offsets = points[rows, None]-start
        t = (offsets*delta).sum(axis=2)/np.maximum((delta**2).sum(axis=1), 1e-14)
        error = offsets-np.clip(t, 0., 1.)[:, :, None]*delta
        dist = np.linalg.norm(error, axis=2)
        near = dist.min(axis=1)
        k = near.argmin()
        i = rows[k]
        # The shared edge must be the nearest side. Avoid ties and junctions.
        if (near[k] > width_um or near[1-k] < 2*width_um
                or near[k] > direct.margin_um.iloc[i]+1.e-6):
            continue
        j = dist[k].argmin()
        foot = points[i]-error[k, j]
        if np.linalg.norm(foot-segments[[0, -1], [0, 1]], axis=1).min() >= width_um:
            offers.append((a, b, i))
    if offers:
        sources, destinations, _ = zip(*offers)
        for a, b, i in offers:
            if sources.count(a) == destinations.count(b) == 1:
                preview[i] = b
    return preview
