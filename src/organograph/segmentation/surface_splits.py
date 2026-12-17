"""Local subdivision with stationary outer boundaries and stationary nuclei."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import apical_polygons as ap, bcat_polygons as poly, joint_crowding as cr
from . import joint_topology as topo, nucleus_assignment as na


def restore_apical(rec):
    """Reuse the actual 27 curves in the basal fitter's half-micron units."""
    scale = ap.UNITS_PER_UM
    mesh = SimpleNamespace(v=rec['sample_xyz']*scale, f=rec['sample_faces'])
    geom = poly.SurfaceGeometry(ap.bcat.SurfaceGraph(mesh))
    quality = np.isfinite(rec['evidence']).astype(float)
    net = poly.PolygonNetwork(geom, rec.get('refined_evidence',rec['evidence']), quality, ap.POLYGONS)
    cycles = json.loads((rec['folder']/'cycles.json').read_text())
    net.cells = {int(c):tuple(a) for c,a in cycles.items()}
    net.xyz = dict(zip(rec['corner_ids'], rec['corners']*scale))
    net.source_cells = {c:(c,) for c in net.cells}
    for c, cycle in net.cells.items():
        net.cell_normals[c] = geom.normal(np.mean([net.xyz[j] for j in cycle], axis=0))
    for row in rec['edges'].itertuples():
        key = (int(row.corner_a), int(row.corner_b))
        a, b = np.searchsorted(rec['segment_edge'], [row.edge_id, row.edge_id+1])
        if b > a:
            net.saved_curves[key] = (rec['segments'][a:b]*scale, rec['segment_faces'][a:b])
        if row.inferred:
            net.new_edges.add(key)
    net.set_area_targets()
    return net


def divide(net, cell, args, positions, owner, typical, params):
    """Insert one on-surface curve. Split existing curves exactly in place."""
    i, j, points = args
    trial, info = poly.split_proposal(net, cell, i, j, points=points)
    edges = topo.cycle_edges(net.cells[cell])
    trial.origins = getattr(net, 'origins', {}).copy()
    for edge, k in zip((edges[i], edges[j]), info['new_corners']):
        na._subdivide_curve(net, trial, edge, k)
        for vertex in edge:
            trial.origins[(vertex, k)] = trial.origins.get(edge, edge)
        if edge in net.new_edges:
            trial.new_edges.update((a, k) for a in edge)
    wall = info['new_edge']
    child = info['cell_b']
    changed, _ = poly._affected(net, trial)
    topo._feasible(trial, changed)
    if any(len(trial.cells[c]) > max(8, len(net.cells.get(c, ()))) for c in changed):
        raise ValueError('Too many sides')
    line, faces = trial.edge_line(wall)
    trial.saved_curves[wall] = (line, faces)
    local = set(topo.cycle_edges(trial.cells[cell]) + topo.cycle_edges(trial.cells[child]))
    if poly.crossing_edges(trial, local):
        raise ValueError('Crossing')
    parent = na.PatchRegion(net, cell)
    if not parent.contains(line.mean(axis=1)).all():
        raise ValueError('Leaves parent')
    regions, masks = [], []
    for c in (cell, child):
        shape = trial.cell_shape(c)
        if (len(trial.cells[c]) < 4 or shape['area'] < max(10., params.min_child_ratio*typical)
                or shape['shape_index'] > params.max_child_q or cr._aspect(trial, c) > 2.45):
            raise ValueError('Irregular child')
        region = na.PatchRegion(trial, c)
        regions.append(region)
        masks.append(region.contains(positions))
    if not all(m.any() for m in masks) or not np.array_equal(masks[0] ^ masks[1], owner == cell) or (masks[0] & masks[1]).any():
        raise ValueError('Changes unrelated containment or creates empty child')
    return trial, child, masks[1], regions, wall


def _support(stats, ratio, aspect):
    """A missing divider needs stronger independent size and separation cues."""
    sep = stats['separation']
    if stats['spacing_um'] < 3.2 or sep < .42:
        return 'Close endpoints'
    if stats['supported'] and sep >= .50 and (ratio >= 1.15 or aspect >= 1.85):
        return 'Ridge'
    if ratio >= 1.55 and (sep >= .60 or stats['signal'] >= .27):
        return 'Large parent'
    if aspect >= 1.70 and ratio >= 1.15 and sep >= .70 and stats['ridge'] >= -.01:
        return 'Elongated parent'
    return 'Insufficient evidence'


def confirmed_divider(chart, ends, bands):
    """Check the central part of a chord in both unsharpened depth halves."""
    a,b = (np.asarray(ends)-chart.origin)@chart.basis
    axis = b-a
    flank = poly._unit(np.array([-axis[1],axis[0]]))*ap.UNITS_PER_UM*.65
    line = a+np.linspace(.15,.85,15)[:,None]*axis
    sample = (line[:,None]+np.array([0.,-1.,1.])[:,None]*flank).reshape(-1,2)
    for band in bands:
        x = chart.sample(sample,band).reshape(-1,3)
        rise = x[:,0]-x[:,1:].mean(1)
        ok = np.isfinite(rise)
        if ok.mean()<.8 or (rise>.02).mean()<.35 or np.clip(rise[ok],-.15,.35).mean()<.012:
            return False
    return True


def refine_apical(rec, pairs):
    """Revisit all crowded polygons, including children. The ID list is never an input."""
    net = restore_apical(rec)
    scale = ap.UNITS_PER_UM
    positions = rec['projected_xyz']*scale
    owner = rec['direct'].patch_id.to_numpy().copy()
    face_owner = rec['face_patch'].copy()
    original = owner.copy()
    together = [(q.outer, q.inner) for q in pairs.loc[pairs.best & pairs.shared_apical].itertuples()]
    flags = rec['reason'] != 'hit'
    typical = cr._typical_areas(net, owner, flags)
    queue = [(k, k) for k in sorted(typical)]
    log = []
    margins = rec['direct'].margin_um.to_numpy().copy()
    regions = {}
    for root, c in queue:
        ids = np.flatnonzero(owner == c)
        if len(ids) < 2:
            continue
        area = typical[root]
        ratio = net.cell_shape(c)['area']/area
        aspect = cr._aspect(net, c)
        row = dict(root=root, parent=c, child=-1, count=len(ids), area_ratio=ratio, aspect=aspect,
                   typical_um2=area/scale**2, accepted=False, reason='No feasible divider')
        log.append(row)
        if ratio < .9 or (ratio < 1.15 and aspect < 1.85) or flags[ids].any():
            row['reason'] = 'Fallback route' if flags[ids].any() else 'Small parent'
            continue
        try:
            # A large, elongated patch holding at least three nuclei can
            # produce an imperfect intermediate child before another pass.
            limit = 5. if ratio >= 1.8 and aspect >= 2. and len(ids) >= 3 else 4.75
            params = cr.CrowdingParameters(min_child_ratio=.32, max_child_q=limit)
            row['max_child_q'] = limit
            region = na.PatchRegion(net, c)
            proposals = cr._candidates(net, c, region, positions[ids], flags[ids], rec['distance_um'][ids],
                                       area, params)
            for rank, (args, stats) in enumerate(proposals):
                if rank >= 60:
                    break
                reason = _support(stats, ratio, aspect)
                if not rank:
                    row.update(ridge=stats['ridge'], separation=stats['separation'], reason=reason)
                if reason in ('Close endpoints', 'Insufficient evidence'):
                    continue
                if 'split_bands' in rec and (not stats['supported'] or
                         not confirmed_divider(region.chart,args[2],rec['split_bands'])):
                    row['reason'] = 'Insufficient depth support'
                    continue
                try:
                    trial, child, mask, pair, wall = divide(net, c, args, positions, owner, area, params)
                    if any(mask[i] != mask[j] for i, j in together):
                        raise ValueError('Possible stacked pair')
                    fi = np.flatnonzero(face_owner == c)
                    centers = net.geometry.surface.centres[fi]
                    a, b = [r.contains(centers) for r in pair]
                    if not a.any() or not b.any() or not (a ^ b).all():
                        raise ValueError('Incomplete surface partition')
                except ValueError as exc:
                    row['reason'] = str(exc)
                    continue
                net = trial
                owner[mask] = child
                face_owner[fi[b]] = child
                regions.update(zip((c, child), pair))
                row.update(accepted=True, reason=reason, child=child, ridge=stats['ridge'],
                           separation=stats['separation'], edge_a=wall[0], edge_b=wall[1],
                           supported=bool(stats['supported']), spacing_um=stats['spacing_um']/scale)
                queue.extend([(root, c), (root, child)])
                break
        except ValueError as exc:
            row['reason'] = str(exc)
    for i in np.flatnonzero(np.isin(original, [k for k in regions])):
        margins[i] = regions[owner[i]].boundary_distance(positions[i])[0]/scale
    direct = rec['direct'].assign(patch_id=owner, margin_um=margins)
    columns = ['root','parent','child','count','area_ratio','aspect','typical_um2','max_child_q',
               'accepted','reason','ridge','separation','edge_a','edge_b','supported','spacing_um']
    return net, direct, face_owner, pd.DataFrame(log, columns=columns)


def curves(net, base, scale, log):
    """Export exact shared sides. Fragments inherit the support of the original side."""
    columns = ('segments', 'segment_faces', 'segment_edge')
    data = {k: [] for k in columns}
    edges = []
    observed = {(row.edge_a, row.edge_b): row.supported for row in log.itertuples() if row.accepted}
    old = {(e.corner_a, e.corner_b): e._asdict() for e in base['edges'].itertuples(index=False)}
    for number, (edge, cells) in enumerate(sorted(net.edges().items())):
        origin = getattr(net, 'origins', {}).get(edge, edge)
        if origin in old:
            row = old[origin].copy()
        else:
            support = net.edge_stats(origin)
            row = dict(support=support['support'], mean_evidence=support['mean'],
                       observed_fraction=support['observed'], raw_quality=support['quality'] if scale == 1. else np.nan,
                       weak=not observed[origin], valid=True, inferred=True, reason='')
        if edge in old:
            first, last = np.searchsorted(base['segment_edge'], [row['edge_id'], row['edge_id']+1])
            segments, faces = base['segments'][first:last], base['segment_faces'][first:last]
        else:
            segments, faces = net.edge_line(edge)
            segments = segments/scale
        data['segments'].append(segments)
        data['segment_faces'].append(faces)
        data['segment_edge'].append(np.full(len(faces), number))
        length = np.linalg.norm(segments[:, 0]-segments[:, 1], axis=1).sum()
        row.update(edge_id=number, corner_a=edge[0], corner_b=edge[1], cell_a=cells[0],
                   cell_b=cells[1] if len(cells)>1 else -1, surface_length_um=length,
                   added=origin not in old)
        edges.append(row)
    result = {k: np.concatenate(v) for k,v in data.items()}
    keys = net.used_corners()
    result.update(corner_ids=np.array(keys), corners=np.array([net.xyz[k] for k in keys])/scale,
                  cycles=net.cells, edges=pd.DataFrame(edges))
    return result


def apical_result(rec, pairs):
    net, direct, owners, log = refine_apical(rec, pairs)
    data = curves(net, rec, ap.UNITS_PER_UM, log)
    data.update(direct=direct, face_patch=owners, splits=log)
    edges = data['edges']
    old = rec['patches'].set_index('patch_id')
    areas = np.bincount(owners[owners >= 0], weights=net.geometry.surface.face_area[owners >= 0],
                        minlength=max(net.cells)+1)/ap.UNITS_PER_UM**2
    roots = {v.child: v.root for v in log.itertuples() if v.accepted}
    rows = []
    for c, cycle in sorted(net.cells.items()):
        root = roots.get(c,c)
        e = edges[(edges.cell_a == c) | (edges.cell_b == c)]
        usable = old.usable[root]
        support = usable and 5 <= len(cycle) <= 7 and 4.5 <= areas[c] <= 60. and not e.weak.any()
        rows.append(dict(patch_id=c, original_patch=root, sides=len(cycle), usable=usable,
                         degree_ok=5 <= len(cycle) <= 7, supported=support,
                         area_um2=areas[c] if usable else np.nan, boundary_support=e.support.mean(),
                         weak_edges=e.weak.sum()))
    data['patches'] = pd.DataFrame(rows)
    return data
