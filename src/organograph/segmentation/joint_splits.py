"""Recover missing dividers before matching, with fixed independent projections."""
from dataclasses import dataclass, replace
from itertools import combinations, product

import numpy as np
import pandas as pd

from . import bcat_polygons as poly
from . import joint_topology as topology
from .bcat_anomaly import _aspect, ridge_evidence, AnomalyParameters
from .nucleus_assignment import PatchRegion


@dataclass(frozen=True)
class SplitParameters:
    min_area_ratio: float = 1.25
    dim_area_ratio: float = 1.55
    min_separation: float = .55
    min_clearance: float = .10
    geometry_weight: float = 2.
    min_gain: float = .5

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in vars(self).values()) or
                not 1. <= self.min_area_ratio <= self.dim_area_ratio or
                min(self.min_separation, self.min_clearance, self.geometry_weight, self.min_gain) <= 0):
            raise ValueError('Invalid split thresholds')


@dataclass(frozen=True)
class Cut:
    cell: int
    edges: tuple
    fractions: tuple
    priority: float


def _cuts(net, cell, region, points):
    """Shortlist separated sides and sites near the bisector of two fixed anchors."""
    cycle = net.cells[cell]
    edges = topology.cycle_edges(cycle)
    n = len(edges)
    chart = region.chart
    centers = (points-chart.origin) @ chart.basis
    middle = centers.mean(axis=0)
    axis = poly._unit(centers[1]-centers[0])
    scale = np.sqrt(net.area_targets[cell])
    sides = []
    for edge in edges:
        uv = (np.array([net.xyz[k] for k in edge])-chart.origin) @ chart.basis
        diff = uv[1]-uv[0]
        length = np.linalg.norm(diff)
        distance = (uv-middle) @ axis
        # A collapsed side usually extends well past the missing junction.
        if length < .45*scale or min(distance) > .32*scale or max(distance) < -.32*scale:
            sides.append([])
            continue
        frac = .5 if abs(diff @ axis) < 1.e-6 else -distance[0]/(diff @ axis)
        sides.append([(t, uv[0]+t*diff) for t in sorted({.32, .5, .68, np.clip(frac, .22, .78)})
                      if min(t,1-t)*length > .9])
    choices = []
    for i, j in combinations(range(n), 2):
        if min(j-i, n-j+i) < 3 or max(j-i, n-j+i) > 5:
            continue
        best = None
        for (u, a), (v, b) in product(sides[i], sides[j]):
            delta = b-a
            normal = poly._unit(np.array([-delta[1],delta[0]]))
            d = (centers-a) @ normal
            if d[0]*d[1] >= 0 or np.abs(d).min() < .18*scale:
                continue
            samples = a+np.linspace(.12,.88,13)[:,None]*delta
            if not region.path.contains_points(samples).all():
                continue
            signal = chart.sample((samples[:,None]+np.array([0.,-1.,1.])[:,None]*normal).reshape(-1,2),
                                  net.evidence).reshape(-1,3)
            if not np.isfinite(signal).all():
                continue
            ridge = (signal[:,0]-signal[:,1:].mean(axis=1)).mean()
            score = (2.*ridge + .5*signal[:,0].mean() + abs(axis @ normal)
                     - abs(d.mean())/scale - .45*abs(u-.5) - .45*abs(v-.5))
            if best is None or score > best.priority:
                best = Cut(cell, (edges[i], edges[j]), (float(u),float(v)), float(score))
        if best:
            choices.append(best)
    return sorted(choices, key=lambda x: -x.priority)


def _construct(net, cuts):
    """Insert one or two walls, retaining the ordering along a common long side."""
    trial = net
    inserted = {}
    details = {}
    for cut in cuts:
        cycle = topology.cycle_edges(trial.cells[cut.cell])
        sites, indices = [], []
        for edge, t in zip(cut.edges, cut.fractions):
            sub = edge
            if edge in inserted:
                old_t, corner = inserted[edge]
                if abs(t-old_t)*net.edge_stats(edge)['length'] < .85:
                    raise ValueError('Overlapping junctions')
                sub = tuple(sorted((edge[int(t > old_t)],corner)))
            indices.append(cycle.index(sub))
            chart = net.chart_for_edge(edge)
            point = (1.-t)*net.xyz[edge[0]] + t*net.xyz[edge[1]]
            sites.append(chart.lift((point-chart.origin) @ chart.basis)[0])
        trial, info = poly.split_proposal(trial, cut.cell, *indices, points=sites)
        details[cut.cell] = info
        for k, position in zip(np.argsort(indices), info['new_corners']):
            inserted[cut.edges[k]] = cut.fractions[k], position
    return trial, details


def _local_score(net, cells, edges):
    """Cost of the local polygon shapes, their walls and unusually long sides."""
    value = sum(net.cell_shape(c)['cost'] + net.p.extra_cell_penalty for c in cells if c in net.cells)
    for edge in sorted(edges):
        stats = net.edge_stats(edge)
        # A regular hexagon of area A has side sqrt(2 A / (3 sqrt(3))).
        area = np.mean([net.area_targets[c] for c in net.edges()[edge]])
        side = np.sqrt(2*area/(3*np.sqrt(3)))
        value += stats['cost'] + 4.*max(stats['length']/side-1.42, 0.)**2
    return value


def _evaluate(net, cuts, index, owner, ev, p):
    trial, details = _construct(net, cuts)
    cells, _ = poly._affected(net, trial)
    added = [k for info in details.values() for k in info['new_corners']]
    for c in cells:
        if c in net.cells and len(trial.cells[c]) > max(7, len(net.cells[c])):
            raise ValueError('Too many sides on neighbor')
    for info in details.values():
        if any(not 5 <= len(trial.cells[c]) <= 7 for c in (info['cell_a'], info['cell_b'])):
            raise ValueError('Child side count')
    # Only new corners are free. The unsplit explanation has exactly the same exterior.
    trial.optimize(added, steps=(.9, .55, .35, .2, .12))
    topology._feasible(trial, cells)
    removed = net.edges().keys()-trial.edges().keys()
    created = trial.edges().keys()-net.edges().keys()
    delta = _local_score(net, cells, removed)-_local_score(trial, cells, created)
    rows = []
    for cut in cuts:
        c = cut.cell
        info = details[c]
        children = [c, info['cell_b']]
        shape = [trial.cell_shape(x) for x in children]
        ratios = [s['area']/net.area_targets[c] for s in shape]
        if min(ratios) < .45 or max(ratios) > 1.9 or min(ratios)/max(ratios) < .44:
            raise ValueError('Unbalanced children')
        if max(s['shape_index'] for s in shape) > 4.35 or max(_aspect(trial, x) for x in children) > 2.:
            raise ValueError('Irregular children')
        wall = info['new_edge']
        points = np.array([trial.xyz[k] for k in wall])
        ridge = ridge_evidence(index.regions[c].chart, points, net.evidence, net.quality, AnomalyParameters())
        if ridge['observed'] < .8 or ridge['raw_quality'] < .18:
            raise ValueError('Missing signal coverage')
        ratio = net.cell_shape(c)['area']/net.area_targets[c]
        stats = trial.edge_stats(wall)
        dim = (stats['support'] < net.p.support_threshold or ridge['ridge_contrast'] < .025
               or ridge['ridge_fraction'] < .28 or ridge['signal'] < .20)
        lengths = [net.edge_stats(e)['length']/np.sqrt(net.area_targets[c]) for e in cut.edges]
        if dim and (ratio < p.dim_area_ratio or _aspect(net,c) < 1.35 or min(lengths) < .73):
            raise ValueError('Insufficient geometry for dim divider')
        if stats['length'] < .25*np.sqrt(net.area_targets[c]):
            raise ValueError('Short divider')
        rows.append(dict(parent=c, child=children[1], area_ratio=ratio, ridge=ridge['ridge_contrast'],
                         signal=ridge['signal'], support=stats['support'],
                         dim=dim, wall=wall, sides=[s['sides'] for s in shape]))
    # An extra ordinary-depth nucleus supports a split only if both resulting
    # polygons contain distinct, well-inside anchors at their original positions.
    gain = delta + 3.*len(cuts) - sum(trial.anchor_cost(k) for k in added)
    if not np.isfinite(gain) or gain < p.min_gain*len(cuts):
        raise ValueError(f'Insufficient gain {gain:.3f}')
    regions = {c: PatchRegion(trial, c) for c in cells}
    for parent, info in details.items():
        src = ev.ref[owner == parent]
        if not (regions[parent].contains(src) ^ regions[info['cell_b']].contains(src)).all():
            raise ValueError('Projected nucleus would leave the parent')
        seeds = ev.ref[(owner == parent) & ~ev.flag]
        for region in (regions[parent], regions[info['cell_b']]):
            contained = seeds[region.contains(seeds)]
            margin = .13*np.sqrt(net.area_targets[parent])
            if not any(region.boundary_distance(x)[0] >= margin for x in contained):
                raise ValueError('Missing child interior anchor')
    for c in (cells & net.cells.keys()) - details.keys():
        if not regions[c].contains(ev.ref[owner == c]).all():
            raise ValueError('Displaced neighbor anchor')
    if topology._intersects(trial, cells):
        raise ValueError('Crossing surface edges')
    return trial, rows, gain, cells


def refine(net, index, ev, parameters=None):
    """Test adjacent splits together before isolated splits, with no nucleus motion."""
    p = parameters or SplitParameters()
    owner, hits = index.locate(ev.ref)
    if (hits[ev.valid] != 1).any():
        raise ValueError('Ambiguous independent projection')
    current = net.clone()
    current.p = replace(net.p, geometry_weight=p.geometry_weight)
    choices = {}
    for c, region in index.regions.items():
        rows = np.flatnonzero((owner == c) & ~ev.flag)
        if len(rows) < 2 or not 6 <= len(net.cells[c]) <= 10:
            continue
        scale = np.sqrt(net.area_targets[c])
        if net.cell_shape(c)['area'] < p.min_area_ratio*scale**2:
            continue
        anchors = [x for x in ev.ref[rows] if region.boundary_distance(x)[0] >= p.min_clearance*scale]
        if len(anchors) < 2:
            continue
        pair = max(combinations(anchors,2), key=lambda v: np.linalg.norm(v[0]-v[1]))
        if np.linalg.norm(pair[0]-pair[1]) < p.min_separation*scale:
            continue
        walls = topology.cycle_edges(net.cells[c])
        if np.mean([net.edge_stats(e)['support'] for e in walls]) < .52:
            continue
        options = _cuts(net, c, region, np.asarray(pair))
        if options:
            choices[c] = options
    queue = []
    for edge, neighbors in net.edges().items():
        if len(neighbors) == 2 and all(c in choices for c in neighbors):
            for a,b in product(*(choices[c] for c in neighbors)):
                if edge in a.edges and edge in b.edges:
                    i, j = a.edges.index(edge), b.edges.index(edge)
                    u, v = a.fractions[i], b.fractions[j]
                    if abs(u-v)*net.edge_stats(edge)['length'] >= .85:
                        queue.append((a,b))
                    else:
                        # Two dim dividers may both prefer the same bright spot.
                        # Test both orders with separated starts on the shared side.
                        center = np.clip(.5*(u+v), .36, .64)
                        for offset in (.16, -.16):
                            x, y = list(a.fractions), list(b.fractions)
                            x[i], y[j] = center-offset, center+offset
                            queue.append((replace(a, fractions=tuple(x)), replace(b, fractions=tuple(y))))
    queue.extend((cut,) for options in choices.values() for cut in options)
    queue.sort(key=lambda cuts: (-len(cuts), -sum(c.priority for c in cuts)))
    changes, log = set(), []
    for proposal, cuts in enumerate(queue):
        involved = {c for cut in cuts for e in cut.edges for c in net.edges()[e]}
        if changes & involved:
            continue
        record = dict(proposal=proposal, paired=len(cuts)==2, accepted=False)
        try:
            trial, rows, gain, cells = _evaluate(current, cuts, index, owner, ev, p)
        except ValueError as exc:
            for cut in cuts:
                log.append(dict(record, parent=cut.cell, reason=str(exc)))
            continue
        current = trial
        changes.update(cells)
        for row in rows:
            log.append(dict(record, **row, gain=gain, accepted=True, reason='accepted'))
    current.p = net.p
    columns = ['proposal','parent','child','paired','accepted','reason','area_ratio','ridge',
               'signal','support','dim','wall','sides','gain']
    return current, pd.DataFrame(log, columns=columns), changes
