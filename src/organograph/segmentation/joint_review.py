"""Reconsider elongated pairs, then fill empty neighbors at fixed connectivity."""
from dataclasses import replace

import numpy as np
import pandas as pd

from . import joint_crowding as crowding, joint_fit as joint
from .joint_evidence import Evidence
from .nucleus_assignment import PatchRegion
from .nucleus_cascades import _cross_edge


def split_elongated(net, nuclei):
    """Scan all remaining pairs. Estimate squared long-axis length by area × aspect."""
    owner = nuclei.containing_patch.to_numpy().copy()
    flags = nuclei.second_layer_flag.to_numpy()
    depth = nuclei.projection_um.to_numpy()
    xyz = nuclei[list('xyz')].to_numpy()
    typical = crowding._typical_areas(net, owner, flags)
    default = crowding.CrowdingParameters()
    log = []
    for parent, area in typical.items():
        rows = np.flatnonzero(owner == parent)
        if len(rows) != 2 or flags[rows].all():
            continue
        i, j = rows
        ratio = net.cell_shape(parent)['area']/area
        aspect = crowding._aspect(net, parent)
        points = xyz[rows]
        if ratio < .9 or aspect < 1.4 or np.linalg.norm(points[1]-points[0]) < 3.:
            continue
        entry = dict(row=i, cell_id=nuclei.cell_id.iloc[i], partner=nuclei.cell_id.iloc[j],
                     parent=parent, child=-1, accepted=False, ratio=ratio, aspect=aspect,
                     reason='Insufficient geometry or membrane evidence')
        log.append(entry)
        region = PatchRegion(net, parent)
        large = ratio >= 1.2 and ratio*aspect >= 1.85
        # A long, narrow parent may leave one less compact child.
        settings = [default]
        if large and aspect >= 2.:
            settings.append(replace(default, max_child_q=4.75))
        for p in settings:
            for args, stats in crowding._candidates(net, parent, region, points, flags[rows],
                                                     depth[rows], area, p):
                separated = stats['separation'] >= .35 or aspect >= 2.
                if not (large and separated or aspect >= 1.6 and stats['separation'] >= .45):
                    continue
                try:
                    trial, child, move, wall = crowding._divide(net, parent, args, points, area, p)
                except ValueError:
                    continue
                support = trial.edge_stats(wall)['support']
                evidence = stats['supported'] or support >= .5
                if not (large and separated or evidence):
                    break
                if stats['needs_ridge'] and not (evidence or support >= .2 or aspect >= 2.):
                    break
                net = trial
                owner[rows[move]] = child
                entry.update(stats, child=child, accepted=True, reason='elongated pair', wall=wall,
                             support=support, max_q=p.max_child_q)
                break
            if entry['accepted']:
                break
    columns = ['row', 'cell_id', 'partner', 'parent', 'child', 'accepted', 'reason', 'wall',
               'ridge', 'signal', 'supported', 'support', 'clearance', 'spacing_um', 'max_q',
               'ratio', 'aspect']
    return net, owner, pd.DataFrame(log, columns=columns)


def _select(proposals):
    """Maximize ordinary matches, then total matches, then minimize travel cost."""
    eligible = proposals[proposals.reason == 'eligible']
    options, miss = {}, {}
    # All selected travel costs together are < 1. A missed ordinary nucleus
    # costs more than missing every flagged candidate combined.
    scale = 1. + eligible.cost.sum()
    for v in eligible.itertuples():
        miss[v.row] = 1. if v.flagged else len(eligible)+1.
        options.setdefault(v.target, {})[v.row] = (v.cost/scale, v.Index)
    matches, _ = joint.partial_matching(miss.keys(), options, miss, 0.)
    return [options[c][i][1] for c, i in matches.items()]


def _entry(index, curve, points, i, source, target, limit, contrast):
    """Try the nearest crossing and alternatives along the wall near a junction."""
    moves = []
    # Each piece lies in one mesh triangle. Testing the individual pieces
    # avoids always aiming straight at the end of a shared edge.
    for piece in curve:
        for inset in (.1, .35, .55, .75, 1., 1.25, 1.5, 1.75, 2., 2.25):
            move = _cross_edge(index, piece[None], points, i, source, target, inset)
            if move is None:
                continue
            clearance = index.regions[target].boundary_distance(move.path[-1])[0]
            moves.append((move, clearance))
            if move.length > limit:
                break
    if not moves:
        return None, np.nan
    # Within budget prefer an interior endpoint. For comparable margins
    # trade a little extra travel for a darker position on the measured field.
    valid = [(m, d) for m, d in moves if m.length <= limit]
    if not valid:
        return min(moves, key=lambda x: x[0].length)
    chart = index.regions[target].chart
    ends = np.array([m.path[-1] for m, _ in valid])
    values = chart.sample((ends-chart.origin) @ chart.basis, contrast)
    penalty = 2.5*np.maximum(np.nan_to_num(values, nan=1.)-.3, 0.)
    lengths = np.array([m.length for m, _ in valid])
    margins = np.minimum([d for _, d in valid], .65)
    return valid[np.lexsort((lengths+penalty, -margins))[0]]


def vacancy_moves(net, index, owner, positions, assigned, flagged, max_shift_um=5., *, contrast=None):
    """One simultaneous pass across shared edges. A source must keep its resident."""
    if not np.isfinite(max_shift_um) or max_shift_um < 0:
        raise ValueError('Expected a nonnegative surface distance')
    if contrast is None:
        contrast = net.evidence
    residents = set(assigned[assigned >= 0])
    empty = net.cells.keys() - set(owner)
    proposals, paths = [], {}
    for edge, pair in net.edges().items():
        if len(pair) != 2:
            continue
        source, target = pair
        if source in empty:
            source, target = target, source
        if target not in empty or source not in residents:
            continue
        extras = np.flatnonzero((owner == source) & (assigned < 0))
        for i in extras:
            entry = dict(row=i, source=source, target=target, flagged=flagged[i],
                         reason='No valid surface route')
            proposals.append(entry)
            curve, _ = net.edge_line(edge)
            move, clearance = _entry(index, curve, positions, i, source, target, max_shift_um, contrast)
            if move is None:
                continue
            entry.update(length_um=move.length, reason='Beyond distance limit')
            if move.length <= max_shift_um:
                cost = move.length**2 + max(0., .65-clearance)**2
                entry.update(clearance_um=clearance, cost=cost, reason='eligible')
                paths[len(proposals)-1] = move
    columns = ['row', 'source', 'target', 'flagged', 'reason', 'length_um', 'clearance_um', 'cost']
    table = pd.DataFrame(proposals, columns=columns)
    chosen = _select(table)
    table.loc[table.reason == 'eligible', 'reason'] = 'Competing move'
    table.loc[chosen, 'reason'] = 'Selected'
    return [paths[k] for k in chosen], table


def apply_moves(match, ev, cloud, moves):
    """Append measured paths as additional endpoints without disturbing the original cloud."""
    if not moves:
        return match, ev
    owner, choice, costs = match.owner.copy(), match.choice.copy(), match.match_cost.copy()
    new = []
    for move in moves:
        i = move.row
        if owner[i] >= 0 or move.target in owner or not ev.valid[i]:
            raise ValueError('A vacancy move would displace a resident or reuse a nucleus')
        np.testing.assert_allclose(move.path[0], ev.ref[i], atol=1.e-7, rtol=0.)
        choice[i] = len(cloud)+len(new)
        owner[i] = move.target
        # These moves do not have a stage 16 volumetric likelihood or joint cost.
        costs[i] = np.nan
        new.append([i, *move.path[-1], move.length, np.nan, np.nan, np.nan])
    updated = Evidence(ev.table, np.vstack([cloud, new]))
    return joint.Assignment(owner, choice, np.nan, costs, {}), updated
