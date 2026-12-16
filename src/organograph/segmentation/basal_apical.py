"""Conservative, auditable basal edits with independent apical evidence."""
from collections import defaultdict

import numpy as np
import pandas as pd

from . import joint_crowding as cr, nucleus_assignment as na, surface_splits as splits
from .nucleus_cascades import _cross_edge


class Evidence:
    """Frozen correspondence from shared nucleus IDs. A geometric split cannot corroborate itself."""
    def __init__(self, src, refined, basal):
        for r in (src, refined):
            np.testing.assert_array_equal(r['cell_id'], basal.cell_id)
            np.testing.assert_array_equal(r['source_row'], basal.source_row)
        self.original = src['direct'].patch_id.to_numpy()
        t = refined['nuclei']
        self.apical = t.patch_id.to_numpy()
        self.xyz = refined['projected_xyz']
        self.single = t.occupancy.eq(1).to_numpy()
        self.margin = t.margin_um.to_numpy()
        self.depth = basal.projection_um.to_numpy()
        self.travel = basal.surface_move_um.fillna(0.).to_numpy()
        self.distance = t.distance_um.to_numpy()
        self.protected = basal.protected.to_numpy()
        self.flag = basal.second_layer_flag.to_numpy()
        self.valid = basal.valid.to_numpy()
        pairs = refined['pairs']
        self.paired = np.zeros(len(t), bool)
        self.paired[pairs.loc[pairs.best, ['outer','inner']].to_numpy(int).ravel()] = True
        # Splits and moves also avoid deeper candidates with competing partners.
        self.blocked = self.paired.copy()
        self.blocked[pairs.loc[pairs.candidate, 'inner'].to_numpy(int)] = True
        p = refined['patches'].set_index('patch_id')
        supported = t.patch_id.map(p.boundary_support).fillna(0.).to_numpy() >= .60
        self.visible = (supported & (self.margin >= .3) & (t.reason.to_numpy() == 'hit')
                        & (self.apical >= 0))
        self.strong = self.visible & self.single & (self.margin >= .5)
        self.adjacent = defaultdict(set)
        for e in refined['edges'].itertuples():
            if e.cell_b >= 0 and not e.weak and e.valid:
                self.adjacent[e.cell_a].add(e.cell_b)
                self.adjacent[e.cell_b].add(e.cell_a)

    def separate(self, i, j):
        if (self.blocked[i] or self.blocked[j] or not (self.visible[i] and self.visible[j])
                or self.apical[i] == self.apical[j] or not (self.single[i] or self.single[j])):
            return False
        d = np.linalg.norm(self.xyz[i]-self.xyz[j])
        # Two different original interiors, or a new, directly supported side.
        contact = self.apical[i] in self.adjacent[self.apical[j]]
        if self.original[i] == self.original[j] and not contact:
            return False
        return (2. <= d <= 8.5 and abs(self.depth[i]-self.depth[j]) <= 6.
                and abs(self.distance[i]-self.distance[j]) <= 7.)


def split_conflicts(net, b, ev):
    """Only revisit residual doubles with distinct apical evidence and a plausible basal wall."""
    owner = b.containing_patch.to_numpy().copy()
    assigned = b.assigned_patch.to_numpy().copy()
    xyz = b[list('xyz')].to_numpy()
    typical = cr._typical_areas(net, owner, ev.flag)
    params = cr.CrowdingParameters(min_child_ratio=.32, max_child_q=4.65)
    # Freeze neighbors before proposing any edits, so a new divider cannot
    # serve as evidence for another edit in this pass.
    related = defaultdict(set)
    occupied = {a:k for k,a in enumerate(assigned) if a >= 0 and ev.visible[k] and not ev.blocked[k]}
    for pair in net.edges().values():
        if len(pair) == 2:
            a, d = pair
            if a in occupied:
                related[d].add(occupied[a])
            if d in occupied:
                related[a].add(occupied[d])
    log = []
    for c, area in typical.items():
        ids = np.flatnonzero(owner == c)
        ratio = net.cell_shape(c)['area']/area
        aspect = cr._aspect(net, c)
        row = dict(parent=c, child=-1, count=len(ids), area_ratio=ratio, aspect=aspect,
                   accepted=False, reason='Multiple or protected', supported=False,
                   edge_a=-1, edge_b=-1, added_row=-1)
        log.append(row)
        if len(ids) != 2 or ev.protected[ids].any() or np.sum(assigned[ids] >= 0) != 1:
            continue
        i, j = ids
        if not ev.separate(i, j):
            row['reason'] = 'Layer concern or insufficient apical separation'
            continue
        if ratio < .9 or (ratio < 1.15 and aspect < 1.55):
            row['reason'] = 'Limited basal room'
            continue
        witnesses = [{k for k in related[c] if ev.apical[k] in ev.adjacent[ev.apical[h]]}
                     for h in ids]
        distinct = len(witnesses[0] | witnesses[1])
        contact = ev.apical[i] in ev.adjacent[ev.apical[j]]
        agreement = (all(witnesses) and distinct >= 2 and ev.original[i] != ev.original[j]
                     and ev.strong[ids].all() and (contact or distinct >= 3))
        row.update(neighbor_matches=distinct, apical_contact=contact)
        region = na.PatchRegion(net, c)
        row['reason'] = 'No convincing divider'
        for rank, (args, stats) in enumerate(cr._candidates(
                net, c, region, xyz[ids], ev.flag[ids], ev.depth[ids], area, params)):
            if rank >= 60:
                break
            if stats['separation'] < .45 or stats['spacing_um'] < 3.:
                continue
            if ev.flag[ids].any() and not stats['supported']:
                continue
            shape = ratio >= 1.4 or (ratio >= 1. and aspect >= 1.65)
            corroborated = agreement and ratio >= 1.15 and (stats['signal'] >= .11 or distinct >= 4)
            if not stats['supported'] and not ((shape or corroborated) and ev.strong[ids].all()
                                                and stats['separation'] >= .55):
                continue
            try:
                trial, child, mask, _, wall = splits.divide(net, c, args, xyz, owner, area, params)
            except ValueError as exc:
                row['reason'] = str(exc)
                continue
            if not stats['supported'] and not shape:
                # A contact used to justify a weak divider has to survive on
                # the correct side. The two children need different witnesses.
                contacts = []
                for h, peers in zip(ids, witnesses):
                    cell = child if mask[h] else c
                    nearby = {v for e in splits.topo.cycle_edges(trial.cells[cell]) for v in trial.edges()[e]}
                    contacts.append({k for k in peers if assigned[k] in nearby})
                if not all(contacts) or len(set.union(*contacts)) < 2:
                    row['reason'] = 'Inconsistent neighbor contacts'
                    continue
            net = trial
            extra = ids[assigned[ids] < 0][0]
            owner[mask] = child
            assigned[ids] = owner[ids]
            row.update(accepted=True, reason='Supported divider' if stats['supported'] else (
                           'Neighbor agreement' if corroborated else 'Shape and two singles'),
                       child=child, added_row=extra, edge_a=wall[0], edge_b=wall[1],
                       supported=stats['supported'], ridge=stats['ridge'], separation=stats['separation'])
            break
    columns = ['parent','child','count','area_ratio','aspect','accepted','reason','supported',
               'edge_a','edge_b','added_row','neighbor_matches','apical_contact','ridge','separation']
    return net, owner, assigned, pd.DataFrame(log, columns=columns)


def vacancies(net, owner, assigned, xyz, ev, limit=5.):
    """Claim unpaired sole occupants in place. Require apical evidence for any moves."""
    assignment, points = assigned.copy(), xyz.copy()
    neighbors = defaultdict(dict)
    for edge, cells in net.edges().items():
        if len(cells) == 2:
            a, b = cells
            neighbors[a][b] = neighbors[b][a] = edge
    index = na.PatchIndex(net)
    residents = {c:i for i,c in enumerate(assigned) if c >= 0}
    empty = net.cells.keys()-set(owner)
    apical_neighbors = defaultdict(set)
    for c, i in residents.items():
        if ev.visible[i] and not ev.blocked[i]:
            for patch in ev.adjacent[ev.apical[i]]:
                apical_neighbors[patch].add(c)

    def votes(i, c):
        return len(apical_neighbors[ev.apical[i]].intersection(neighbors[c]))

    proposals, taken = [], set()
    for i in np.flatnonzero((assigned < 0) & (owner >= 0) & ev.valid & ~ev.paired):
        c = owner[i]
        j = residents.get(c)
        corroborated = ev.strong[i] and not ev.blocked[i]
        if j is None:
            # An occupied polygon is never an empty destination on a transfer
            # route. Claim it without moving the nucleus or clearing its flag.
            if not ev.protected[i] and np.count_nonzero(owner == c) == 1:
                score = votes(i, c)
                supported = corroborated and score >= 2 and ev.margin[i] >= .75
                kind = 'Unclaimed interior' if supported else 'Basal sole occupant'
                proposals.append((i, c, c, (), score, kind))
            continue
        if not corroborated or not ev.separate(i,j) or ev.protected[j] or np.count_nonzero(owner == c) != 2:
            continue
        for mover in (i, j):
            if ev.blocked[mover] or not ev.strong[mover]:
                continue
            for mid in neighbors[c]:
                routes = [(mid, [(mover, c, mid)])] if mid in empty else []
                other = residents.get(mid)
                if (other is not None and not ev.protected[other] and not ev.flag[other]
                        and not ev.blocked[other] and ev.visible[other] and (owner == mid).sum() == 1):
                    routes.extend((dst, [(mover,c,mid), (other,mid,dst)]) for dst in neighbors[mid] if dst in empty)
                for target, route in routes:
                    steps = []
                    score = 0
                    for k, a, dest in route:
                        support = votes(k, dest)
                        if support < 1 or a not in index.regions or dest not in index.regions:
                            break
                        curve, _ = net.edge_line(neighbors[a][dest])
                        move = _cross_edge(index, curve, xyz, k, a, dest, .55)
                        if move is None or ev.travel[k]+move.length > limit:
                            break
                        steps.append(move)
                        score += support
                    if len(steps) == len(route) and score >= len(route)+1:
                        proposals.append((i, c, target, steps, score, 'Vacancy'))
    log, paths = [], {}
    def priority(p):
        return (ev.flag[p[0]], len(p[3]), -p[4], sum(m.length for m in p[3]))
    for i, c, target, steps, score, kind in sorted(proposals, key=priority):
        patches = {c, target} | {m.target for m in steps}
        if patches & taken:
            continue
        taken.update(patches)
        assignment[i] = c
        for m in steps:
            assignment[m.row] = m.target
            paths[m.row] = m.path
            points[m.row] = m.path[-1]
        log.append(dict(added_row=i, source=c, destination=target, steps=len(steps), votes=score,
                        longest_um=max((m.length for m in steps), default=0.), kind=kind))
    return assignment, points, paths, pd.DataFrame(log, columns=[
        'added_row','source','destination','steps','votes','longest_um','kind'])

