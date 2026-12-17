"""Partial global nucleus matching and joint optimization at fixed connectivity."""
from dataclasses import dataclass, replace, astuple
from collections import defaultdict

import numpy as np
from matplotlib.path import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from . import bcat_polygons as poly
from .nucleus_assignment import PatchIndex


@dataclass(frozen=True)
class JointParameters:
    geometry_weight: float = 1.25
    side_penalty: float = 4.
    depth_ratio: float = 1.75
    empty_cost: float = 2.
    unmatched_cost: float = 4.5
    depth_penalty: float = 4.5
    margin_um: float = 1.
    margin_penalty: float = 1.35
    center_penalty: float = .22
    safe_margin_um: float = 1.1
    safe_support: float = .65
    corner_steps: tuple = (.35,.2,.12)
    junction_penalty: float = 1.4
    edit_penalty: float = .85
    min_gain: float = .35
    topology_rounds: int = 8
    max_edits: int = 45
    trials_per_kind: int = 32

    def __post_init__(self):
        if (not all(np.isfinite(v).all() for v in astuple(self)) or self.depth_ratio <= 1
                or not all(isinstance(v,int) for v in (self.topology_rounds,self.max_edits,self.trials_per_kind))
                or not self.corner_steps or min(self.corner_steps)<=0 or not 0<=self.safe_support<=1
                or min(self.topology_rounds,self.max_edits,self.trials_per_kind)<1
                or min(self.margin_um,self.safe_margin_um,self.geometry_weight,self.min_gain)<=0
                or min(self.side_penalty,self.empty_cost,self.unmatched_cost,self.depth_penalty,
                       self.margin_penalty,self.center_penalty,self.junction_penalty,self.edit_penalty)<0):
            raise ValueError('Invalid joint fitting parameters')


def interior_cost(net,c,points,p):
    """Continuous signed clearance approximation in the same frame as the shape prior.

    Exact containment on the mesh is imposed separately when constructing offers.
    """
    corners=np.array([net.xyz[k] for k in net.cells[c]])
    axes=poly._basis(net.cell_normals[c])
    center=corners.mean(axis=0)
    uv=(corners-center)@axes
    x=(np.atleast_2d(points)-center)@axes
    edge=np.roll(uv,-1,axis=0)-uv
    delta=x[:,None]-uv
    t=np.einsum('ijk,jk->ij',delta,edge)/np.maximum(1.e-10,np.sum(edge**2,axis=1))
    d=delta-np.clip(t,0.,1.)[:,:,None]*edge
    margin=np.sqrt(np.einsum('ijk,ijk->ij',d,d).min(axis=1))
    margin[~Path(uv).contains_points(x)]*=-1
    radius2=max(poly._signed_area(uv)/np.pi,1.)
    return (p.margin_penalty*np.maximum(1.-margin/p.margin_um,0.)**2+
            p.center_penalty*np.sum(x**2,axis=1)/radius2)


def offers(net,c,region,ev,p,move_inside=True):
    """Lowest-cost feasible endpoint for each nucleus that can enter one cell."""
    ids=np.asarray(ev.tree.query_ball_point(region.center,region.radius+1.e-5),int)
    ids=ids[region.contains(ev.xyz[ids])] if len(ids) else ids
    if not len(ids):
        return {}
    rows=ev.rows[ids]
    values=ev.cost[ids]+interior_cost(net,c,ev.xyz[ids],p)+p.depth_penalty*(1.-ev.score[rows])
    # At stage 15 an already contained resident stays at its independent position.
    # An assignment to another cell still requires a legitimate entry point.
    rank=values if move_inside else np.where(ids==ev.anchors[rows],-1.,values)
    order=np.lexsort((ids,rank,rows))
    best=order[np.r_[True,np.diff(rows[order])!=0]]
    return {int(rows[j]):(float(values[j]),int(ids[j])) for j in best}


def candidate_table(net,index,ev,p,move_inside=True):
    return {c:offers(net,c,r,ev,p,move_inside) for c,r in index.regions.items()}


def partial_matching(rows,options,miss,empty):
    """Exact minimum-cost partial assignment on a sparse bipartite graph.

    A private dummy column lets every nucleus remain unmatched. An empty
    patch costs 'empty' unless matched. Adding 'empty' to each dummy cost
    differs from that formulation only by a constant.
    """
    rows=sorted(rows)
    columns=sorted(options)
    loc={i:j for j,i in enumerate(rows)}
    matches={}
    if rows:
        a,b,v=[],[],[]
        for col,c in enumerate(columns):
            for i,(cost,_) in options[c].items():
                if i in loc and cost<miss[i]+empty:
                    a.append(loc[i]);b.append(col);v.append(cost+1.)
        for k,i in enumerate(rows):
            a.append(k);b.append(k+len(columns));v.append(miss[i]+empty+1.)
        graph=coo_matrix((v,(a,b)),shape=(len(rows),len(rows)+len(columns))).tocsr()
        i,j=min_weight_full_bipartite_matching(graph)
        matches={columns[y]:rows[x] for x,y in zip(i,j) if y<len(columns)}
    unmatched=set(rows)-set(matches.values())
    cost=sum(options[c][i][0] for c,i in matches.items())+sum(miss[i] for i in unmatched)
    return matches,float(cost+empty*(len(columns)-len(matches)))


@dataclass
class Assignment:
    owner: np.ndarray
    choice: np.ndarray
    cost: float
    match_cost: np.ndarray
    options: dict

    def positions(self,ev):
        xyz=ev.ref.copy()
        ok=self.owner>=0
        xyz[ok]=ev.xyz[self.choice[ok]]
        return xyz

    def residents(self):
        return {int(c):i for i,c in enumerate(self.owner) if c>=0}


def solve(options,ev,p,rows=None,locked=None):
    """Reoptimize the entire graph, or a restricted neighborhood with fixed exterior."""
    rows=set(np.flatnonzero(ev.valid) if rows is None else rows)
    miss=.25+p.unmatched_cost*ev.score
    locked=locked or {}
    if (len(set(locked.values()))!=len(locked) or
            any(i not in rows or i not in options.get(c,{}) for c,i in locked.items())):
        raise ValueError('Infeasible protected assignment')
    free={c:d for c,d in options.items() if c not in locked}
    matches,cost=partial_matching(rows-set(locked.values()),free,miss,p.empty_cost)
    matches.update(locked)
    cost+=sum(options[c][i][0] for c,i in locked.items())
    owner=np.full(len(ev.valid),-1,int)
    choice=ev.anchors.copy()
    costs=np.full(len(owner),np.nan)
    ids=sorted(rows)
    costs[ids]=miss[ids]
    for c,i in matches.items():
        owner[i]=c
        costs[i],choice[i]=options[c][i]
    return Assignment(owner,choice,cost,costs,options)


def validated_index(net):
    index=PatchIndex(net)
    if index.errors:
        raise poly.ChartError(str(index.errors))
    return index


def fixed_assignment(net,ev,p):
    index=validated_index(net)
    return solve(candidate_table(net,index,ev,p,False),ev,p),index


def junction_energy(net,p,cells=None):
    degree=defaultdict(int)
    for cycle in net.cells.values():
        for k in cycle:
            degree[k]+=1
    return p.junction_penalty*sum((v-3)**2 for k,v in degree.items() if cells is None or k in cells)


def energy(net,assignment,p,edits=0):
    """The same total energy is used throughout stages 16 and 17."""
    shape=sum(net.cell_shape(c)['cost'] for c in net.cells)
    image=sum(net.edge_stats(e)['cost'] for e in net.edges())
    regularization=(sum(net.anchor_cost(k) for k in net.used_corners())+junction_energy(net,p)
                    +net.p.extra_cell_penalty*len(net.cells)+p.edit_penalty*edits)
    total=shape+image+regularization+assignment.cost
    return dict(shape=shape,membrane=image,regularization=regularization,assignment=assignment.cost,total=total)


def safe_cells(net,index,assignment,ev,p):
    """Protect well-supported, unambiguous singletons from local changes."""
    owner,_=index.locate(ev.ref)
    counts,rows=np.unique(owner[owner>=0],return_counts=True)
    single=set(counts[rows==1])
    invalid=set()
    for e,cs in net.edges().items():
        s=net.edge_stats(e)
        if s['support']<p.safe_support or s['quality']<.2 or s['observed']<.85:
            invalid.update(cs)
    locked={}
    for c,i in assignment.residents().items():
        if (c in single and c not in invalid and owner[i]==c and not ev.flag[i]
                and 5<=len(net.cells[c])<=7 and net.cell_shape(c)['shape_index']<4.2
                and index.regions[c].boundary_distance(ev.ref[i])[0]>=p.safe_margin_um):
            locked[c]=i
    return locked


def fit_cost(assignment,ev,p):
    positions=assignment.positions(ev)
    rows=assignment.residents()
    def cost(net,c):
        if c not in rows:
            return 0.
        return interior_cost(net,c,positions[rows[c]],p)[0]
    return cost


def validate_geometry(net, *, boundary=frozenset()):
    if any(not net.cell_shape(c)['valid'] for c in net.cells):
        raise poly.ChartError('Invalid cell cycle')
    directed={(a,b) for cycle in net.cells.values() for a,b in zip(cycle,cycle[1:]+cycle[:1])}
    for e,cells in net.edges().items():
        if e in boundary and len(cells)==1:
            net.edge_line(e)
            continue
        if len(set(cells))!=2 or len(cells)!=2 or e not in directed or e[::-1] not in directed:
            raise poly.ChartError('Nonmanifold or unoriented shared edge')
        net.edge_line(e)
    if poly.crossing_edges(net):
        raise poly.ChartError('Crossing surface edges')


def validate_assignment(index,assignment,ev):
    selected=assignment.owner>=0
    owners=assignment.owner[selected]
    if len(set(owners))!=len(owners) or np.any(selected&~ev.valid):
        raise ValueError('Invalid or duplicate assignment')
    actual,hits=index.locate(assignment.positions(ev))
    if not np.all((hits[selected]==1)&(actual[selected]==owners)):
        raise ValueError('Assigned endpoint outside its fitted patch')


def joint_geometry(net,initial,index,ev,p,steps=None,locks=None,edits=0):
    """Alternate junction descent with exact matching over feasible surface samples."""
    current=net.clone()
    current.p=replace(net.p,geometry_weight=p.geometry_weight,side_penalty=p.side_penalty)
    fixed=safe_cells(current,index,initial,ev,p) if locks is None else locks
    frozen={k for c in fixed for k in current.cells[c]}
    movable=set(current.used_corners())-frozen
    before=energy(current,initial,p,edits)
    result=solve(candidate_table(current,index,ev,p),ev,p,locked=fixed)
    score=energy(current,result,p,edits)
    history=[dict(step_um=0.,junction_moves=0,accepted=True,before=before['total'],**score)]
    if score['total']>before['total']+1.e-6:
        raise ValueError('Freeing nucleus positions increased the objective')
    for step in (steps or p.corner_steps):
        trial=current.clone()
        moves=trial.optimize(movable,steps=(step,),cell_cost=fit_cost(result,ev,p))[0]['corner_moves']
        reason=''
        try:
            validate_geometry(trial)
            updated=validated_index(trial)
            candidate=solve(candidate_table(trial,updated,ev,p),ev,p,locked=fixed)
            validate_assignment(updated,candidate,ev)
            trial_score=energy(trial,candidate,p,edits)
            if trial_score['total']>=score['total']-1.e-7:
                reason='no decrease'
        except poly.ChartError as error:
            reason=str(error)
        previous=score['total']
        if not reason:
            current,result,index,score=trial,candidate,updated,trial_score
        history.append(dict(step_um=step,junction_moves=moves,accepted=not reason,
                            reason=reason,before=previous,**score))
    validate_assignment(index,result,ev)
    return current,result,index,fixed,history
