"""Refine residual multi-nucleus polygons without moving projected nuclei."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from . import bcat_polygons as poly, joint_fit as joint, joint_topology as topology
from .bcat_anomaly import _aspect
from .nucleus_assignment import PatchRegion, _edge_sites


@dataclass(frozen=True)
class CrowdingParameters:
    min_area_ratio: float = .85
    large_area_ratio: float = 1.55
    min_separation: float = .33
    min_spacing_um: float = 2.75
    max_depth_without_ridge: float = 1.5
    min_child_ratio: float = .36
    max_child_q: float = 4.55
    min_ridge: float = .025
    min_margin_um: float = .65

    def __post_init__(self):
        if (not all(np.isfinite(v) and v > 0 for v in vars(self).values())
                or self.large_area_ratio < self.min_area_ratio or self.min_child_ratio >= .5):
            raise ValueError('Invalid crowding thresholds')


def _typical_areas(net, owner, flag):
    """Use a fixed neighborhood on the surface, excluding other crowded cells."""
    adjacent = {c: set() for c in net.cells}
    for cells in net.edges().values():
        for a, b in combinations(cells, 2):
            adjacent[a].add(b)
            adjacent[b].add(a)
    cells, counts = np.unique(owner[owner >= 0], return_counts=True)
    single = set(cells[counts == 1]) - set(owner[flag])
    areas = {c: net.cell_shape(c)['area'] for c in single if 5 <= len(net.cells[c]) <= 7}
    typical = {}
    for c in cells[counts > 1]:
        seen = {c}
        for _ in range(3):
            seen |= set().union(*(adjacent[x] for x in seen))
            neighbors = seen & areas.keys()
            if len(neighbors) >= 8:
                break
        typical[int(c)] = (float(np.median([areas[x] for x in neighbors]))
                           if len(neighbors) >= 4 else net.area_targets[c])
    return typical


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _candidates(net, cell, region, points, flags, depth, typical, p):
    """Score straight chords in one chart. A depth flag weakens the vote for a wall."""
    cycle = net.cells[cell]
    edges = topology.cycle_edges(cycle)
    chart = region.chart
    corners = (np.array([net.xyz[k] for k in cycle])-chart.origin) @ chart.basis
    centers = (points-chart.origin) @ chart.basis
    n = len(cycle)
    scale = np.sqrt(typical)
    resolution = 25 if net.cell_shape(cell)['area'] > 1.9*typical else 15
    sites = [_edge_sites(net, e, np.linspace(.08, .92, resolution)) for e in edges]
    adj = net.edges()
    neighbor = [next((x for x in adj[e] if x != cell), None) for e in edges]
    options = []
    for i, j in combinations(range(n), 2):
        if min(j-i, n-j+i) < 2 or neighbor[i] is None or neighbor[j] is None:
            continue
        sides = (j-i+2, n-j+i+2)
        loss = sum(max(5-d, 0)**2 + max(d-7, 0)**2 for d in sides)
        loss += sum(max(0, len(net.cells[neighbor[k]])-6) for k in (i, j))
        options.extend((i, j, a, b, loss) for a in sites[i] for b in sites[j])
    if not options:
        return
    i, j = np.array([v[:2] for v in options]).T
    ends = np.array([v[2:4] for v in options])
    xy = (ends-chart.origin) @ chart.basis
    a, b = xy[:, 0], xy[:, 1]
    delta = b-a
    length = np.linalg.norm(delta, axis=1)
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / length.clip(1.e-6)[:, None]
    d = np.einsum('ijk,ik->ij', centers-a[:, None], normal)
    left, right = -d.min(axis=1), d.max(axis=1)
    margin = np.minimum(left, right)
    # A vote from each side. Prefer ordinary anchors, especially for groups of 3+.
    ordinary = (np.any((d > p.min_margin_um) & ~flags, axis=1) &
                np.any((d < -p.min_margin_um) & ~flags, axis=1))
    # A relative depth flag in a very shallow neighborhood is different from
    # a projection that is long even in units of local cell width.
    very_deep = flags & (depth > p.max_depth_without_ridge*scale)
    needs_ridge = ~(np.any((d > p.min_margin_um) & ~very_deep, axis=1) &
                    np.any((d < -p.min_margin_um) & ~very_deep, axis=1))
    # Areas and perimeters of both children via prefix sums on the parent's cycle.
    ring = np.vstack([corners, corners[0]])
    cross = np.r_[0., np.cumsum(_cross(ring[:-1], ring[1:]))]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    area = .5*(_cross(a, ring[i+1])+cross[j]-cross[i+1]+_cross(ring[j], b)+_cross(b, a))
    parts = np.column_stack([area, .5*cross[-1]-area])
    stubs = np.linalg.norm(xy[:, :, None]-ring[np.stack([i, j], axis=1)[:, :, None]+[0, 1]], axis=3)
    perim = arc[j]-arc[i+1]+stubs[:, 0, 1]+stubs[:, 1, 0]
    q = (np.column_stack([perim, arc[-1]-perim])+length[:, None])/np.sqrt(parts.clip(1.e-6))
    ok = ((margin >= p.min_margin_um) & (stubs.min(axis=(1, 2)) >= .8) &
          (length >= .25*scale) & (parts.min(axis=1) >= max(10., p.min_child_ratio*typical)) &
          (q.max(axis=1) <= p.max_child_q) & (np.abs(d).min(axis=1) >= .35))
    ids = np.flatnonzero(ok)
    if not len(ids):
        return
    mid = a[ids, None]+np.linspace(.1, .9, 15)[:, None]*delta[ids, None]
    inside = region.path.contains_points(mid.reshape(-1, 2)).reshape(len(ids), -1).all(axis=1)
    samples = mid[:, :, None]+np.array([0., -1., 1.])[:, None]*normal[ids, None, None]
    values = chart.sample(samples.reshape(-1, 2), net.evidence).reshape(len(ids), -1, 3)
    observed = np.isfinite(values).all(axis=2)
    ridge = np.nan_to_num(values[:, :, 0]-values[:, :, 1:].mean(axis=2))
    signal = np.nan_to_num(values[:, :, 0]).mean(axis=1)
    contrast = ridge.mean(axis=1)
    # Favor a compact, balanced cut through a ridge. Avoid gratuitous short
    # sides and prefer a divider that leaves a margin to every projection.
    # A cut that isolates one of three residents should leave enough room
    # for the other two. Share this area prior with the equal-size prior.
    balance = np.log(parts[ids, 0]/parts[ids, 1])
    if len(points) > 2:
        # Positive distances lie to the left of the chord (the second child).
        weights = np.where(flags, .4, 1.)
        mass = (d[ids] < 0) @ weights
        target = np.log(mass/(weights.sum()-mass))
        balance -= .6*target
    score = (3.*contrast + .55*signal + .35*ordinary[ids]
             + .55*np.minimum(1., (left[ids]+right[ids])/scale)
             + .4*np.minimum(1., np.abs(d[ids]).min(axis=1)/(.28*scale))
             - .85*np.sum(np.maximum(0., q[ids]-3.8)**2, axis=1)
             - .35*np.abs(balance)
             - .35*np.array([options[k][4] for k in ids])
             - .25*np.maximum(0., 2.-stubs[ids].min(axis=(1, 2))))
    for row in np.argsort(-score, kind='stable'):
        if not inside[row]:
            continue
        k = ids[row]
        strong = (observed[row].mean() >= .8 and contrast[row] >= p.min_ridge
                  and (ridge[row] > .02).mean() >= .35 and signal[row] >= .17)
        yield (i[k], j[k], ends[k]), dict(ridge=contrast[row], signal=signal[row], supported=strong,
            ordinary_pair=ordinary[k], needs_ridge=needs_ridge[k], clearance=np.abs(d[k]).min(), separation=(left[k]+right[k])/scale,
            spacing_um=np.linalg.norm(points[d[k].argmax()]-points[d[k].argmin()]),
            score=score[row])


def _divide(net, cell, args, points, typical, p):
    """Reuse the two original wall charts so adjacent boundaries stay in place."""
    i, j, ends = args
    trial, info = poly.split_proposal(net, cell, i, j, points=ends)
    sides = topology.cycle_edges(net.cells[cell])
    for edge, k in zip((sides[i], sides[j]), info['new_corners']):
        for a in edge:
            part = (a, k)
            # A centered chart with the original normal traces the same
            # straight line and remains reproducible on network reload.
            x, y = trial.xyz[a], trial.xyz[k]
            trial.edge_charts[part] = net.geometry.chart(
                (x+y)/2, .75*np.linalg.norm(x-y)+4., net.chart_for_edge(edge).normal)
            if edge in net.new_edges:
                trial.new_edges.add(part)
    changed, _ = poly._affected(net, trial)
    topology._feasible(trial, changed)
    child = info['cell_b']
    masks = []
    for c in (cell, child):
        shape = trial.cell_shape(c)
        if shape['area'] < max(10., p.min_child_ratio*typical) or shape['shape_index'] > p.max_child_q:
            raise ValueError('Sliver or irregular child')
        region = PatchRegion(trial, c)
        inside = region.contains(points)
        if not inside.any() or _aspect(trial, c) > 2.45:
            raise ValueError('Empty or elongated child')
        masks.append(inside)
    if not (masks[0] ^ masks[1]).all() or topology._intersects(trial, changed):
        raise ValueError('Ambiguous containment or crossing')
    return trial, child, masks[1], info['new_edge']


def refine(net, owner, positions, flags, depth, parameters=None):
    """Inspect every crowded polygon and revisit children until no split qualifies."""
    p = parameters or CrowdingParameters()
    original = owner
    owner = owner.copy()
    typical = _typical_areas(net, owner, flags)
    queue = [(c, c) for c in sorted(typical)]
    log = []
    for root, cell in queue:
        rows = np.flatnonzero(owner == cell)
        if len(rows) < 2:
            continue
        points = positions[rows]
        scale = typical[root]
        ratio = net.cell_shape(cell)['area']/scale
        aspect = _aspect(net, cell)
        record = dict(root=root, parent=cell, count=len(rows), flagged=int(flags[rows].sum()),
                      typical_um2=scale, ratio=ratio, aspect=aspect, child=-1, accepted=False,
                      reason='No feasible divider')
        log.append(record)
        if ratio < p.min_area_ratio:
            record['reason'] = 'Small parent'
            continue
        residual = len(rows) < np.count_nonzero(original == root)
        region = PatchRegion(net, cell)
        for args, stats in _candidates(net, cell, region, points, flags[rows], depth[rows], scale, p):
            first = 'score' not in record
            if first:
                record.update(stats)
            clear = stats['supported'] and stats['ridge'] >= .06
            if stats['needs_ridge'] and not clear:
                if first:
                    record['reason'] = 'Very deep extra without a clear ridge'
                continue
            ordinary = stats['ordinary_pair']
            large_pair = ordinary and ratio >= p.large_area_ratio and stats['spacing_um'] >= .5*np.sqrt(scale)
            minimum = p.min_separation if ratio >= 1.9 or clear or large_pair else max(.5, p.min_separation)
            if stats['separation'] < minimum or stats['spacing_um'] < p.min_spacing_um:
                if first:
                    record['reason'] = 'Close projections'
                continue
            elongated = aspect >= 1.65 and stats['separation'] >= .65
            large = (ratio >= p.large_area_ratio and
                     (ordinary or stats['separation'] >= .6 or ratio >= 1.9))
            stretched = ordinary and aspect >= 1.6 and ratio >= 1.2 and stats['separation'] >= .8
            # Recheck crowded children. A clear local ridge and well-spaced
            # anchors can support another wall at the smaller child scale.
            ridge_pair = (ordinary and ratio >= 1.) or elongated or (residual and
                          stats['separation'] >= .65 and (ordinary or (ratio >= 1.1 and clear)))
            if not (large or stretched or (clear and ratio >= p.large_area_ratio) or
                    (stats['supported'] and ridge_pair)):
                if first:
                    record['reason'] = 'Insufficient evidence'
                continue
            try:
                trial, child, mask, wall = _divide(net, cell, args, points, scale, p)
            except ValueError as exc:
                record['reason'] = str(exc)
                continue
            net = trial
            owner[rows[mask]] = child
            record.update(stats, child=child, accepted=True, reason='accepted', wall=wall,
                          support=net.edge_stats(wall)['support'])
            queue.extend([(root, cell), (root, child)])
            break
    columns = ['root', 'parent', 'child', 'count', 'flagged', 'typical_um2', 'ratio', 'aspect',
               'accepted', 'reason', 'ridge', 'signal', 'supported', 'ordinary_pair', 'needs_ridge', 'clearance',
               'separation', 'spacing_um', 'score', 'wall', 'support']
    return net, owner, pd.DataFrame(log, columns=columns)


def match_children(net, ev, table, owner, parameters):
    """Keep earlier matches at their exact endpoints. Fill only newly split cells.

    A lone depth-flagged resident can receive a provisional match. Its original
    flag and surface score remain available for lineage and monolayer selection.
    """
    np.testing.assert_array_equal(ev.table.cell_id, table.cell_id)
    before = table.containing_patch.to_numpy()
    assigned = table.assigned_patch.to_numpy().copy()
    positions = table[['x', 'y', 'z']].to_numpy()
    choice = ev.anchors.copy()
    for i in np.flatnonzero(table.surface_move_um > 0):
        ids = np.flatnonzero(ev.rows == i)
        choice[i] = ids[np.argmin(np.linalg.norm(ev.xyz[ids]-positions[i], axis=1))]
    roots = np.unique(before[owner != before])
    costs = table.assignment_cost.to_numpy().copy()
    for c in np.unique(owner[np.isin(before, roots)]):
        rows = np.flatnonzero(owner == c)
        keep = rows[assigned[rows] >= 0]
        penalty = (joint.interior_cost(net, c, positions[rows], parameters)
                   + ev.cost[choice[rows]] + parameters.depth_penalty*(1.-ev.score[rows]))
        if len(keep):
            i = keep[0]
        else:
            i = rows[np.lexsort((penalty, ev.flag[rows]))[0]]
        assigned[i] = c
        costs[i] = penalty[rows == i].item()
    cost = np.nansum(costs) + parameters.empty_cost*(len(net.cells)-np.sum(assigned >= 0))
    result = joint.Assignment(assigned, choice, cost, costs, {})
    np.testing.assert_allclose(result.positions(ev), positions, atol=1.e-7, rtol=0.)
    return result
