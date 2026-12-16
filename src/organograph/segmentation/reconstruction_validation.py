"""Blinded local perturbations on copies of well-supported projected cells."""
from copy import copy
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import local_reconstruction as local, volume_conflicts as volume
from . import nucleus_assignment as na, joint_topology as topo, bcat_polygons as poly


def _copy(base):
    q = copy(base)
    q.net = base.net.clone()
    for key in ('t','owner','assigned','xyz','visible','protected','partners','travel','pairs','targets','sheets'):
        setattr(q,key,getattr(base,key).copy())
    return q


def _eligible(q):
    """Select by the original fit only, never by reconstruction success."""
    eligible = {}
    for c,cycle in q.net.cells.items():
        ids = np.flatnonzero(q.owner==c)
        if len(ids)!=1 or not 5<=len(cycle)<=7:
            continue
        i = ids[0]
        if q.assigned[i]!=c or i in q.partners or q.flags[i] or q.deferred[i]:
            continue
        support = [q.net.edge_stats(e)['support'] for e in topo.cycle_edges(cycle)]
        if np.mean(support)>=.78 and na.PatchRegion(q.net,c).boundary_distance(q.xyz[i])[0]>=.8:
            eligible[c] = i
    return eligible


def _false_divider(q,c,i):
    cycle = q.net.cells[c]
    edges = topo.cycle_edges(cycle)
    for a,b in combinations(range(len(edges)),2):
        if min(b-a,len(edges)-b+a)<2:
            continue
        try:
            sites = [na._edge_sites(q.net,edges[x],[.5])[0] for x in (a,b)]
            trial,info = poly.split_proposal(q.net,c,a,b,sites)
            child = info['cell_b']
            for endpoint,k in zip((a,b),info['new_corners']):
                na._subdivide_curve(q.net,trial,edges[endpoint],k)
            regions = local._members(trial,local.ring(q.net,c)|{child},q.xyz,q.owner,{c,child})
            if len(regions[child][1]):
                trial.cells[c],trial.cells[child] = trial.cells[child],trial.cells[c]
            if not .25<=trial.cell_shape(child)['area']/trial.area_targets[c]<=.6:
                continue
            if na.PatchRegion(trial,c).boundary_distance(q.xyz[i])[0]<.35:
                continue
            q.net = trial
            return child
        except ValueError:
            continue


def _remove(q,e,c,d,i,j):
    """Remove a side and its junctions. No removed endpoints enter proposal scoring."""
    q.net = local.absorb(q.net,e,c)
    q.owner[j] = c
    q.assigned[j] = -1
    q.protected[[i,j]] = False
    local._members(q.net,local.ring(q.net,c),q.xyz,q.owner,set())
    # Estimate scale from the corrupted neighborhood, omitting the affected cell.
    q.targets[c] = np.median([q.net.cell_shape(k)['area'] for k in local.ring(q.net,c)-{c}])


def _wrong_side(q,e,c,d,i):
    """Shift a projection across a shared side, without changing its measured XYZ."""
    region = na.PatchRegion(q.net,d)
    mid = na._edge_sites(q.net,e,[.5])[0]
    towards = poly._unit(region.center-mid)
    end = region.chart.lift((mid+.95*towards-region.chart.origin)@region.chart.basis)[0]
    if (not region.contains(end)[0] or np.linalg.norm(q.xyz[i]-end)>5.
            or region.boundary_distance(end)[0]<.4):
        return False
    q.xyz[i],q.owner[i],q.assigned[i],q.protected[i] = end,d,-1,False
    return True


def _distance(net,first,second,expected):
    shared = [e for e,cs in net.edges().items() if set(cs)=={first,second}]
    if len(shared)!=1:
        return np.inf
    recovered = na._edge_sites(net,shared[0],np.linspace(0,1,25))
    distances = cdist(expected,recovered)
    return float((distances.min(0).mean()+distances.min(1).mean())/2)


def challenge(base, vol, direction, grid, *, count=15, seed=37):
    """Test local interventions after a fit. These are consistency checks, not ground truth."""
    if count<1:
        raise ValueError('Specify at least one test per perturbation')
    rng = np.random.default_rng(seed)
    eligible = _eligible(base)
    log = []
    def add(kind,c,i,result,success,error=np.nan):
        log.append(dict(challenge=kind,cell_id=base.t.cell_id[i],patch=c,
                        action=result['method'],accepted=result['accepted'],recovered=bool(success),
                        reason=result['reason'],edge_error_um=error))
    order = rng.permutation(list(eligible))
    # Challenge the fragment rule on small, well outlined cells separately.
    small = [c for c in order[count:] if base.net.cell_shape(c)['area']
             <= base.p.max_fragment_ratio*base.net.area_targets[c]]
    for k,c in enumerate([*order[:count], *small[:count]]):
        q = _copy(base)
        i = eligible[c]
        q.xyz[i] = np.nan
        q.owner[i] = q.assigned[i] = -1
        q.visible[i] = False
        result = q.vacancy(c)
        add('Hidden nucleus' if k<count else 'Hidden in small cell',c,i,result,
            c in q.net.cells and c not in q.assigned)
    used = set()
    for c in rng.permutation(list(eligible)):
        q = _copy(base)
        i = eligible[c]
        child = _false_divider(q,c,i)
        if child is None:
            continue
        result = q.vacancy(child)
        add('Extra divider',c,i,result,child not in q.net.cells and result['neighbor']==c)
        used.add(c)
        if len(used)>=count:
            break
    edges = [(e,c,d) for e,(c,d) in sorted(base.net.edges().items()) if c in eligible and d in eligible
             and base.net.edge_stats(e)['support']>=.65]
    for kind in ('Wrong side','Missing divider'):
        used.clear()
        for idx in rng.permutation(len(edges)):
            e,c,d = edges[idx]
            if c in used or d in used:
                continue
            q = _copy(base)
            i,j = eligible[c],eligible[d]
            if kind=='Wrong side':
                if not _wrong_side(q,e,c,d,i):
                    continue
                result = q.vacancy(c)
                add(kind,c,i,result,q.assigned[i]==c)
            else:
                try:
                    _remove(q,e,c,d,i,j)
                except ValueError:
                    continue
                # Obtain a fresh 3D vote for this previously separate pair.
                key = tuple(sorted((i,j)))
                first,second = q.raw[list(key)]
                axis = volume.lateral.sample(direction,((first+second)/2)[None],vol,grid)
                q.sheets[key] = volume.sheet_test(vol,first[None],second[None],axis,
                                                   volume.Review()).iloc[0]
                result = q.split(c)
                error = np.nan
                if result['accepted']:
                    expected = na._edge_sites(base.net,e,np.linspace(0,1,25))
                    error = _distance(q.net,c,result['child'],expected)
                add(kind,c,i,result,error<=1.5 and q.assigned[j]==result['child'],error)
            used.update([c,d])
            if len(used)>=2*count:
                break
    return pd.DataFrame(log)

