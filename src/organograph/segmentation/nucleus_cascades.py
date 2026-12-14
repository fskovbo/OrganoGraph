"""Explore assignment changes on the fixed polygons just before refinement."""
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .bcat_polygons import ChartError
from .nucleus_assignment import AssignmentParameters, PatchIndex, load_fitted_network


@dataclass(frozen=True)
class Move:
    row: int
    source: int
    target: int
    path: np.ndarray
    length: float


def _cross_edge(index, curve, points, row, source, target, inset):
    """Measure a surface path to the common edge, then just inside the target."""
    start = points[row]
    a = curve[:, 0]
    d = curve[:, 1] - a
    t = np.clip(np.sum((start-a)*d, axis=1) / np.maximum(np.sum(d*d, axis=1), 1e-14), 0, 1)
    candidates = a + t[:, None]*d
    crossing = candidates[np.argmin(np.linalg.norm(candidates-start, axis=1))]
    src, dst = index.regions[source], index.regions[target]
    uv = (crossing-dst.chart.origin) @ dst.chart.basis
    inward = (dst.center-crossing) @ dst.chart.basis
    end = dst.chart.lift(uv + inset*inward/max(np.linalg.norm(inward), 1e-12))[0]
    if not np.isfinite(end).all() or not dst.contains(end)[0]:
        return None
    try:
        approach, _ = src.chart.line(start, crossing)
        entry, _ = dst.chart.line(crossing, end)
    except ChartError:
        return None
    # Avoid shortcuts through another patch at a fold or re-entrant corner.
    if not src.contains(approach.mean(axis=1)).all() or not dst.contains(entry.mean(axis=1)).all():
        return None
    path = np.vstack((start, approach[:, 1], entry[:, 1]))
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    return Move(int(row), source, target, path, length)


def scan_cascades(net, index, snapshot, deep, locked, *, inset_um=.1):
    """Enumerate one- and two-edge routes from ordinary extras into free patches.

    The source keeps its incumbent. A two-edge route moves the sole ordinary
    resident of the middle patch into the free patch, then fills the vacancy.
    Compute all routes from one snapshot so a move cannot seed another search.
    """
    if not np.isfinite(inset_um) or inset_um <= 0:
        raise ValueError('Entry inset must be positive')
    assigned, points = snapshot['assigned'], snapshot['positions']
    deep = np.asarray(deep, bool)
    owner, _ = index.locate(points)
    taken = np.flatnonzero(assigned >= 0)
    residents = {int(assigned[i]): i for i in taken}
    if len(residents) != len(taken) or np.any(owner[taken] != assigned[taken]) or deep[taken].any():
        raise ValueError('Expected unique, contained ordinary assignments before boundary refinement')
    locked = set(locked)
    extras = {}
    for i in np.flatnonzero((assigned < 0) & (owner >= 0) & ~deep):
        if owner[i] in residents:
            extras.setdefault(int(owner[i]), []).append(i)
    neighbors = {c: {} for c in net.cells}
    for edge, pair in net.edges().items():
        if len(pair) == 2:
            a, b = pair
            neighbors[a][b] = neighbors[b][a] = edge
    free = sorted(set(net.cells) - residents.keys())
    deep_patches = set(owner[deep])
    cache = {}

    def move(i, a, b):
        if (i, b) not in cache:
            curve, _ = net.edge_line(neighbors[a][b])
            cache[i, b] = _cross_edge(index, curve, points, i, a, b, inset_um)
        return cache[i, b]

    routes, rows, audit = [], [], []
    for target in free:
        first = set(neighbors[target])
        second = set().union(*(neighbors[c] for c in first)) - first - {target}
        audit.append(dict(empty=target, deep_only=target in deep_patches,
                          direct_sources=len(first & extras.keys()),
                          second_sources=len(second & extras.keys())))
        paths = [(a, -1) for a in sorted(first & extras.keys())]
        for mid in sorted(first & residents.keys() - extras.keys()):
            paths.extend((a, mid) for a in sorted(neighbors[mid].keys() & extras.keys()))
        for source, mid in paths:
            for i in extras[source]:
                reason, steps = '', ()
                if mid in locked or source in locked or target in locked:
                    reason = 'locked patch'
                elif target not in index.regions or (mid >= 0 and mid not in index.regions):
                    reason = 'invalid patch'
                else:
                    if mid < 0:
                        steps = (move(i, source, target),)
                    else:
                        steps = (move(i, source, mid), move(residents[mid], mid, target))
                    if None in steps:
                        reason, steps = 'no valid surface route', ()
                routes.append(steps)
                rows.append(dict(source=source, middle=mid, empty=target, extra_row=int(i),
                                 middle_row=int(residents.get(mid, -1)), deep_only=target in deep_patches,
                                 extra_um=steps[0].length if steps else np.nan,
                                 middle_um=steps[1].length if len(steps)==2 else np.nan, reason=reason))
    table = pd.DataFrame(rows, columns=['source','middle','empty','extra_row','middle_row',
                                        'deep_only','extra_um','middle_um','reason'])
    audit = pd.DataFrame(audit, columns=['empty','deep_only','direct_sources','second_sources'])
    return dict(before=snapshot, owner=owner, deep=deep, locked=locked, routes=routes,
                proposals=table, audit=audit)


def _select_disjoint(routes, eligible):
    """Maximize filled vacancies, then minimize the sum of squared travel distances."""
    if not len(eligible):
        return []
    resources, rows, cols, costs = {}, [], [], []
    for j, k in enumerate(eligible):
        moves = routes[k]
        keys = [('empty', moves[-1].target)] + [('nucleus', m.row) for m in moves]
        for key in keys:
            rows.append(resources.setdefault(key, len(resources)))
            cols.append(j)
        costs.append(sum(m.length**2 for m in moves))
    use = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(resources), len(costs)))
    # The entire distance term is < 1, so a feasible extra match always wins.
    objective = np.asarray(costs)/(1+sum(costs)) - 1
    result = milp(objective, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(use, 0, 1), options={'mip_rel_gap': 0.})
    if not result.success:
        raise RuntimeError(result.message)
    return [int(k) for k, x in zip(eligible, result.x) if x > .5]


def preview_moves(scan, selected):
    """Apply a set of proposals to copies. No polygon or measurement is edited."""
    after = {k: v.copy() for k, v in scan['before'].items()}
    used = set()
    for k in selected:
        moves = scan['routes'][k]
        if not moves:
            raise ValueError('Protected or invalid proposal')
        for m in moves:
            if m.row in used or scan['deep'][m.row] or m.source in scan['locked']:
                raise ValueError('Incompatible moves')
            used.add(m.row)
            after['assigned'][m.row] = m.target
            after['positions'][m.row] = m.path[-1]
            after['method'][m.row] = 'cascade' if len(moves)==2 else 'direct'
    ids = after['assigned'][after['assigned'] >= 0]
    if len(set(ids)) != len(ids) or len(ids) != np.sum(scan['before']['assigned'] >= 0)+len(selected):
        raise ValueError('Each route must fill exactly one distinct free patch')
    return after


def select_cascades(scan, max_step_um=AssignmentParameters.max_entry_um, include_deep_only=False):
    """Choose compatible moves. The limit applies independently to each nucleus."""
    if not np.isfinite(max_step_um) or max_step_um < 0:
        raise ValueError('Expected a nonnegative step limit')
    table = scan['proposals'].copy()
    table['longest_um'] = table[['extra_um','middle_um']].max(axis=1)
    if not include_deep_only:
        table.loc[(table.reason=='') & table.deep_only.astype(bool), 'reason'] = 'deep-only destination'
    table.loc[(table.reason=='') & (table.longest_um > max_step_um), 'reason'] = 'distance limit'
    eligible = table.index[table.reason==''].tolist()
    chosen = _select_disjoint(scan['routes'], eligible)
    table.loc[eligible, 'reason'] = 'competing route'
    table.loc[chosen, 'reason'] = 'selected'
    audit = scan['audit'].copy()
    audit['eligible'] = audit['empty'].map(table.loc[eligible,'empty'].value_counts()).fillna(0).astype(int)
    audit['filled'] = audit['empty'].isin(table.loc[chosen,'empty'])
    return dict(after=preview_moves(scan, chosen), selected=chosen, proposals=table, audit=audit)


def load_cascade_records(assignment_manifest, polygon_manifest):
    """Load notebook 07's ordinary assignment snapshot and notebook 05's original fit."""
    polygons = {r['organoid']: r for r in polygon_manifest['records']}
    records = {}
    for r in assignment_manifest['records']:
        name, mode, stem = r['organoid'], r['projection'], r['stem']
        fit = polygons[name]
        if name not in records:
            net, data = load_fitted_network(fit)
            src = fit['metadata']['source']
            with np.load(src['cache'], allow_pickle=False) as z:
                if json.loads(str(z['metadata_json']))['signature'] != src['signature']:
                    raise ValueError('Bcat cache changed')
                np.testing.assert_array_equal(z['vertices'], net.geometry.surface.v)
                np.testing.assert_array_equal(z['faces'], net.geometry.surface.f)
                intensity = z['equalized']
            records[name] = dict(name=name, net=net, data=data, index=PatchIndex(net, data),
                                 intensity=intensity, color_limits=fit['color_limits'], scans={})
        record = records[name]
        with np.load(stem+'.npz', allow_pickle=False) as z:
            metadata = json.loads(str(z['metadata_json']))
            if (metadata['source']['polygon_signature'] != fit['metadata']['signature']
                    or metadata['projection'] != mode or metadata['organoid'] != name
                    or metadata['source'] != r['source'] or metadata['parameters'] != assignment_manifest['parameters']):
                raise ValueError('Inconsistent notebook 05 and 07 inputs')
            before = {k: z['assigned_'+k] for k in ('positions','assigned','method')}
            locked = z['locked_cells']
            initial = z['locked_positions']
        # Restrict the CSV to immutable per-nucleus data. Never load final assignments.
        n = pd.read_csv(stem+'_nuclei.csv', dtype={'cell_id': str}, usecols=[
            'nucleus_row','cell_id','projection_depth_um','very_deep','input_x','input_y','input_z'])
        np.testing.assert_array_equal(n.nucleus_row, np.arange(len(before['assigned'])))
        np.testing.assert_allclose(n[['input_x','input_y','input_z']], initial, atol=1e-8, rtol=0, equal_nan=True)
        scan = scan_cascades(record['net'], record['index'], before, n.very_deep, locked,
                             inset_um=metadata['parameters']['entry_inset_um'])
        scan.update(nuclei=n, initial=initial, signature=metadata['signature'])
        record['scans'][mode] = scan
    return records
