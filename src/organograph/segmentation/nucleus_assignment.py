"""Inspectable nucleus assignments and bounded, local nucleus-guided polygon edits.

Source nucleus coordinates and Bcat fits are never overwritten. Membership uses
the fitted surface curves, not the initializer's obsolete vertex labels.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra

from .bcat import SurfaceGraph
from .bcat_anomaly import _aspect, polygon_aspect
from .bcat_polygons import (SurfaceGeometry, PolygonNetwork, PolygonParameters,
    ChartError, split_proposal, merge_proposal, describe_network, crossing_edges, _affected, _signed_area)


@dataclass(frozen=True)
class AssignmentParameters:
    deep_ratio: float = 1.75
    depth_neighbors: int = 6
    neighbor_radius_um: float = 30.
    depth_tie_um: float = 3.
    safe_margin_um: float = .5
    edge_support: float = .4
    edge_observation: float = .85
    edge_quality: float = .15
    max_entry_um: float = 5.
    entry_inset_um: float = .1
    min_ridge_contrast: float = .025
    min_ridge_fraction: float = .3
    min_ridge_observation: float = .8
    min_ridge_quality: float = .1
    min_child_area_um2: float = 10.
    assignment_reward: float = 12.
    max_bcat_cost_increase: float = 8.
    min_improvement: float = .5
    max_boundary_shift_um: float = 1.5
    split_fractions: tuple = (.25, .5, .75)
    proposals_per_patch: int = 8
    refinement_rounds: int = 2
    max_changes: int = 30
    shape_review: bool = True
    large_area_ratio: float = 1.6
    elongated_aspect: float = 1.9
    review_fractions: tuple = (.12, .25, .375, .5, .625, .75, .88)
    review_ridge_contrast: float = .015
    min_child_ratio: float = .35
    small_area_ratio: float = .55
    small_irregular_ratio: float = .8
    max_merge_support: float = .7
    max_merge_contrast: float = .04
    max_shape_changes: int = 24

    def __post_init__(self):
        for key,value in asdict(self).items():
            if not np.isfinite(value).all() or np.any(np.asarray(value)<0):
                raise ValueError(f'Invalid parameter: {key}')
        if self.deep_ratio<=1 or self.depth_neighbors<1 or self.max_entry_um<=0:
            raise ValueError('Require depth ratio >1 and positive neighbourhood scales')
        if not 0<self.entry_inset_um<self.max_entry_um or any(not 0<x<1 for x in (*self.split_fractions,*self.review_fractions)):
            raise ValueError('Invalid entry inset or split fractions')
        if not (0<self.small_area_ratio<=self.small_irregular_ratio<1<self.large_area_ratio
                and self.elongated_aspect>1 and 0<self.min_child_ratio<1 and 0<=self.max_merge_support<=1):
            raise ValueError('Invalid shape review thresholds')


def load_fitted_network(row):
    """Restore notebook 05's final network without repeating any fitting."""
    stem=row['stem']
    with np.load(stem+'_initializer.npz',allow_pickle=False) as z:
        mesh=SimpleNamespace(v=z['vertices'],f=z['faces'])
        evidence=z['evidence_evidence'];quality=z['evidence_quality']
    geometry=SurfaceGeometry(SurfaceGraph(mesh))
    net=PolygonNetwork(geometry,evidence,quality,PolygonParameters(**row['metadata']['polygon_parameters']))
    with np.load(stem+'.npz',allow_pickle=False) as z:
        metadata=json.loads(str(z['metadata_json']))
        if metadata['signature']!=row['metadata']['signature']:raise ValueError('Polygon cache identity mismatch')
        data={k:z['final_'+k] for k in ('segments','segment_faces','segment_edge','corner_ids','corners')}
        net.cells={int(c):tuple(v) for c,v in json.loads(str(z['final_cycles_json'])).items()}
    for kind in ('cells','edges','omitted'):
        data[kind]=pd.read_csv(stem+'_final_'+kind+'.csv')
    for k,xyz in zip(data['corner_ids'],data['corners']):
        k=int(k);net.xyz[k]=xyz;net.anchors[k]=xyz.copy();net.coordinates[k]=np.zeros(2)
        net.node_limits[k]=net.p.max_corner_shift_um
    for c,cycle in net.cells.items():
        net.cell_normals[c]=geometry.normal(np.mean([net.xyz[k] for k in cycle],axis=0))
        net.source_cells[c]=(c,)
    net.new_edges={tuple(sorted((int(r.corner_a),int(r.corner_b)))) for r in data['edges'].itertuples() if r.inferred}
    # Reconstructing tangent charts at the fitted endpoints would slightly
    # change the paths drawn by notebook 05, even for an untouched safe cell.
    for r in data['edges'].itertuples():
        lo,hi=np.searchsorted(data['segment_edge'],[r.edge_id,r.edge_id+1])
        if hi>lo:net.saved_curves[(r.corner_a,r.corner_b)]=(data['segments'][lo:hi],data['segment_faces'][lo:hi])
    data['cycles']=net.cells.copy()
    return net,data


class PatchRegion:
    """Containment in the actual curved boundary, with a same-sheet lift check."""
    def __init__(self,net,cell,edge_curves=None):
        cycle=net.cells[cell];corners=np.array([net.xyz[k] for k in cycle])
        self.net=net;self.cell=cell;self.origin=corners.mean(axis=0)
        radius=np.linalg.norm(corners-self.origin,axis=1).max()+1.
        self.chart=net.geometry.chart(self.origin,radius,net.cell_normals[cell])
        contour=[]
        for a,b in zip(cycle,np.roll(cycle,-1)):
            edge=tuple(sorted((int(a),int(b))))
            curve=edge_curves.get(edge) if edge_curves is not None else None
            if curve is None:curve,_=net.edge_line(edge)
            if not len(curve):raise ChartError('Missing fitted boundary curve')
            curve=curve if a==edge[0] else curve[::-1,::-1]
            contour.extend(curve[:,0])
        self.boundary=np.array(contour);self.uv=(self.boundary-self.chart.origin)@self.chart.basis
        self.path=PolygonPath(np.r_[self.uv,self.uv[:1]])
        b=np.roll(self.uv,-1,axis=0);cross=self.uv[:,0]*b[:,1]-b[:,0]*self.uv[:,1]
        if cross.sum()<=1e-8:raise ChartError('Invalid fitted patch orientation')
        center=((self.uv+b)*cross[:,None]).sum(axis=0)/(3*cross.sum())
        xyz=self.chart.lift(center)[0]
        if not self.path.contains_point(center) or not np.isfinite(xyz).all():
            xy=(net.geometry.surface.centres[self.chart.faces]-self.chart.origin)@self.chart.basis
            inside=xy[self.path.contains_points(xy)]
            if not len(inside):raise ChartError('No observed patch interior')
            center=inside[np.argmin(np.linalg.norm(inside-center,axis=1))];xyz=self.chart.lift(center)[0]
        self.center=xyz;self.radius=np.linalg.norm(self.boundary-self.center,axis=1).max()

    def contains(self,points):
        points=np.atleast_2d(points);xy=(points-self.chart.origin)@self.chart.basis
        inside=self.path.contains_points(xy,radius=1e-8)
        ids=np.flatnonzero(inside)
        if len(ids):
            error=np.linalg.norm(self.chart.lift(xy[ids])-points[ids],axis=1)
            inside[ids]=np.isfinite(error)&(error<1e-5)
        return inside

    def boundary_distance(self,point):
        a=self.boundary;b=np.roll(a,-1,axis=0);d=b-a
        t=np.clip(np.sum((point-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
        nearest=a+t[:,None]*d
        distance=np.linalg.norm(nearest-point,axis=1);k=distance.argmin()
        return float(distance[k]),nearest[k]

    def entry(self,point,p):
        distance,boundary=self.boundary_distance(point)
        if distance>p.max_entry_um:return None
        xy=(boundary-self.chart.origin)@self.chart.basis
        direction=(self.center-boundary)@self.chart.basis
        direction/=max(np.linalg.norm(direction),1e-12)
        end=self.chart.lift(xy+p.entry_inset_um*direction)[0]
        if not np.isfinite(end).all() or not self.contains(end)[0]:return None
        try:
            chart=self.net.geometry.chart((point+end)/2,p.max_entry_um+2.,self.chart.normal)
            curve,_=chart.line(point,end)
        except ChartError:return None
        length=float(np.linalg.norm(curve[:,1]-curve[:,0],axis=1).sum())
        return (length,end) if length<=p.max_entry_um+1e-8 else None


class PatchIndex:
    def __init__(self,net,data=None):
        self.regions={};self.errors={};curves=None
        if data is not None and not net.saved_curves:
            curves={tuple(sorted((int(r.corner_a),int(r.corner_b)))):
                data['segments'][data['segment_edge']==r.edge_id] for r in data['edges'].itertuples()}
        for c in net.cells:
            try:self.regions[c]=PatchRegion(net,c,curves)
            except (ChartError,ValueError) as error:self.errors[c]=str(error)

    def locate(self,points):
        points=np.asarray(points);owners=np.full(len(points),-1,int);hits=np.zeros(len(points),int)
        valid=np.flatnonzero(np.isfinite(points).all(axis=1))
        if not len(valid):return owners,hits
        tree=cKDTree(points[valid])
        for c,region in self.regions.items():
            rows=valid[tree.query_ball_point(region.center,region.radius+1e-5)]
            rows=rows[region.contains(points[rows])]
            owners[rows]=c;hits[rows]+=1
        owners[hits!=1]=-1
        return owners,hits


def local_depths(surface,vertex_ids,depth,p):
    """Median depths of six surface-nearest projected neighbours; excludes self."""
    ids=np.asarray(vertex_ids);depth=np.asarray(depth);valid=np.flatnonzero((ids>=0)&np.isfinite(depth))
    median=np.full(len(ids),np.nan);count=np.zeros(len(ids),int)
    if len(valid)>1:
        xyz=surface.v[ids[valid]];tree=cKDTree(xyz)
        for i in valid:
            nearby=valid[tree.query_ball_point(surface.v[ids[i]],p.neighbor_radius_um)]
            nearby=nearby[nearby!=i]
            if not len(nearby):continue
            distances=dijkstra(surface.graph,indices=int(ids[i]),directed=False,limit=p.neighbor_radius_um)[ids[nearby]]
            order=np.argsort(distances);nearby=nearby[order[np.isfinite(distances[order])]][:p.depth_neighbors]
            count[i]=len(nearby)
            if len(nearby)>=min(3,p.depth_neighbors):median[i]=np.median(depth[nearby])
    ratio=depth/np.maximum(median,.5)
    return median,ratio,np.isfinite(ratio)&(ratio>=p.deep_ratio),count


def choose_keeper(rows,depth,center_distance,deep,p):
    rows=np.asarray(rows,int)
    if not len(rows):return -1
    shallow=rows[~deep[rows]]
    if len(shallow):rows=shallow
    pool=rows[depth[rows]<=depth[rows].min()+p.depth_tie_um]
    return int(min(pool,key=lambda i:(center_distance[i],depth[i],i)))


def _solve_candidates(rows,free,candidates,deep,depth):
    """Resolve competing routes jointly; ordinary nuclei precede very deep ones."""
    selected=[];free=set(free)
    for is_deep in (False,True):
        group=[i for i in rows if bool(deep[i])==is_deep and any((i,c) in candidates for c in free)]
        cells=sorted(free)
        if not group or not cells:continue
        unmatched_cost=1000.*(len(group)+1)
        cost=np.full((len(group),len(cells)+len(group)),1e12)
        cost[:,len(cells):]=unmatched_cost  # Maximize valid matches before ranking routes.
        for a,i in enumerate(group):
            for b,c in enumerate(cells):
                if (i,c) in candidates:
                    route=candidates[i,c]
                    if route['method']=='retained in patch':
                        # Reserve one resident per source before optimizing which
                        # other patches to fill. Only its own occupants can stay.
                        cost[a,b]=route['keep_cost']-unmatched_cost
                    else:
                        cost[a,b]=(0 if route['method']=='original position' else 100)+route['entry_um']+.001*depth[i]
        rr,cc=linear_sum_assignment(cost)
        for a,b in zip(rr,cc):
            if b<len(cells) and cost[a,b]<unmatched_cost:
                i,c=group[a],cells[b];selected.append((i,c,candidates[i,c]));free.remove(c)
    return selected


def assign_remaining(net,index,assigned,positions,original,deep,depth,method,p,allow_deep=False,excluded=None,
                     shared=None):
    """Choose keepers and neighbor entries jointly for initially crowded patches."""
    shared={} if shared is None else shared
    occupied=set(assigned[assigned>=0]);free=set(index.regions)-occupied-shared.keys()
    rows=np.flatnonzero((assigned<0)&np.isfinite(positions).all(axis=1))
    if not allow_deep:rows=rows[~deep[rows]]
    if excluded is not None:rows=rows[~excluded[rows]]
    owner,_=index.locate(positions);old_owner,_=index.locate(original)
    adjacency={c:set() for c in net.cells}
    for cells in net.edges().values():
        for c in cells:adjacency[c].update(set(cells)-{c})
    candidates={}
    for cell,residents in shared.items():
        # Within the depth tie prefer the center. Outside it, a deeper
        # resident may still stay if that enables a match or a shorter move.
        center=np.linalg.norm(positions[residents]-index.regions[cell].center,axis=1)
        excess=depth[residents]-depth[residents].min()-p.depth_tie_um
        penalty=center+np.where(excess>0,center[excess<=0].max()+excess,0.)
        for i,cost in zip(residents,penalty):
            candidates[i,cell]=dict(method='retained in patch',entry_um=0.,point=positions[i].copy(),
                                    keep_cost=float(cost))
    for i in rows:
        if old_owner[i] in free:
            candidates[i,int(old_owner[i])]=dict(method='original position',entry_um=0.,point=original[i].copy())
        sources={int(c) for c in (owner[i],old_owner[i]) if c>=0}
        targets=set().union(*(adjacency[c] for c in sources)) if sources else free
        for c in sorted(targets & free):
            if (i,c) in candidates:continue
            options=[]
            starts=[('original',original[i])]
            if not np.array_equal(positions[i],original[i]):starts.append(('corrected',positions[i]))
            for label,point in starts:
                if not np.isfinite(point).all():continue
                route=index.regions[c].entry(point,p)
                if route is not None:options.append(dict(method='neighbor from '+label,entry_um=route[0],point=route[1]))
            if options:candidates[i,c]=min(options,key=lambda x:x['entry_um'])
    chosen=_solve_candidates(rows,free|shared.keys(),candidates,deep,depth)
    routes=[]
    for i,c,route in chosen:
        assigned[i]=c;positions[i]=route['point'];method[i]=route['method']
        if route['method']=='retained in patch':continue
        routes.append(dict(nucleus_row=i,patch=c,method=route['method'],entry_um=route['entry_um']))
    assert all(np.sum(assigned[residents]==c)==1 for c,residents in shared.items())
    return routes


def _ridge(region,points,net,p):
    xy=(points-region.chart.origin)@region.chart.basis;d=xy[1]-xy[0];length=np.linalg.norm(d)
    side=np.array([-d[1],d[0]])/max(length,1e-12)
    t=np.linspace(.15,.85,15);mid=xy[0]+t[:,None]*d
    vals=region.chart.sample((mid[:,None]+np.array([-.15,0,.15,-.9,.9])[None,:,None]*side).reshape(-1,2),net.evidence).reshape(-1,5)
    valid=np.isfinite(vals).all(axis=1);contrast=np.nan_to_num(vals[:,:3]).mean(axis=1)-np.nan_to_num(vals[:,3:]).mean(axis=1)
    quality=np.nan_to_num(region.chart.sample(mid,net.quality)).mean()
    score=float(contrast[valid].mean()) if valid.any() else 0.
    fraction=float(np.mean(valid&(contrast>=p.min_ridge_contrast)))
    ok=score>=p.min_ridge_contrast and fraction>=p.min_ridge_fraction and valid.mean()>=p.min_ridge_observation and quality>=p.min_ridge_quality
    return ok,dict(ridge_contrast=score,ridge_fraction=fraction,ridge_observed=float(valid.mean()),ridge_quality=float(quality))


def _edge_sites(net,edge,fractions):
    segments,_=net.edge_line(edge)
    lengths=np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
    distance=np.r_[0.,lengths.cumsum()]
    path=np.vstack((segments[:,0],segments[-1,1]))
    return np.column_stack([np.interp(np.asarray(fractions)*distance[-1],distance,column) for column in path.T])


def _subdivide_curve(net,trial,edge,k):
    """Insert a junction in an existing curve without shifting either side."""
    segments,faces=net.edge_line(edge)
    a,b=segments[:,0],segments[:,1];d=b-a;point=trial.xyz[k]
    fraction=np.clip(np.sum((point-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-16),0,1)
    error=np.linalg.norm(point-(a+fraction[:,None]*d),axis=1)
    i=error.argmin()
    if error[i]>1e-6:raise ChartError('Junction off original boundary')
    left=segments[:i+1].copy();left[-1,1]=point
    right=segments[i:][::-1,::-1].copy();right[-1,1]=point
    for endpoint,curve,ids in [(edge[0],left,faces[:i+1]),(edge[1],right,faces[i:][::-1])]:
        if np.linalg.norm(curve[-1,0]-point)<1e-8:curve,ids=curve[:-1],ids[:-1]
        if not len(curve):raise ChartError('Split endpoint coincides with a junction')
        trial.saved_curves[(endpoint,k)]=(curve,ids)


def _split_options(net,cell,region,points,p,context=None):
    cycle=net.cells[cell];n=len(cycle);options=[]
    incidence=net.edges()
    uv=(points-region.chart.origin)@region.chart.basis
    corners=(np.array([net.xyz[k] for k in cycle])-region.chart.origin)@region.chart.basis
    for i in range(n):
        for j in range(i+2,n):
            if not (net.p.min_sides<=j-i+2<=net.p.max_sides and net.p.min_sides<=n-(j-i)+2<=net.p.max_sides):continue
            edges=[tuple(sorted((cycle[k],cycle[(k+1)%n]))) for k in (i,j)]
            if any(len(incidence.get(e,[]))!=2 for e in edges):continue
            # A junction would turn a previously compliant neighbour into an octagon.
            if any(len(net.cells[k])==net.p.max_sides for e in edges for k in incidence[e] if k!=cell):continue
            try:
                sites=[_edge_sites(net,e,p.split_fractions) for e in edges]
            except ChartError:continue
            for a in sites[0]:
                for b in sites[1]:
                    if not np.isfinite([a,b]).all():continue
                    ends=np.array([a,b]);xy=(ends-region.chart.origin)@region.chart.basis;d=xy[1]-xy[0]
                    if not region.path.contains_points(xy[0]+np.linspace(.01,.99,19)[:,None]*d).all():continue
                    side=(uv[:,0]-xy[0,0])*d[1]-(uv[:,1]-xy[0,1])*d[0]
                    if not (np.any(side>.1) and np.any(side<-.1)):continue
                    ok,stats=_ridge(region,ends,net,p)
                    if not ok:continue
                    rank=stats['ridge_contrast']
                    if context is not None:
                        # Rank the *two* interiors, so a bright ridge that would
                        # cut off a sliver cannot monopolize the shortlist.
                        children=(np.vstack((xy[0],corners[i+1:j+1],xy[1])),
                                  np.vstack((xy[1],corners[j+1:],corners[:i+1],xy[0])))
                        losses=[_shape_loss(_signed_area(v)/context['neighbor_area_um2'],polygon_aspect(v))
                                for v in children]
                        rank-=.15*max(losses)
                    options.append((rank,i,j,ends,edges,stats))
    return sorted(options,key=lambda x:x[0],reverse=True)[:p.proposals_per_patch]


def _trial_regions(trial,changed,index):
    regions=index.regions.copy()
    for c in changed:
        if c in trial.cells:regions[c]=PatchRegion(trial,c)
        else:regions.pop(c,None)
    return regions


def _edit_gain(current,trial,cells,nodes):
    old=set(current.edges());new=set(trial.edges())
    moved={k for k in nodes if k not in current.xyz or not np.array_equal(current.xyz[k],trial.xyz[k])}
    changed=(old^new)|{e for e in old|new if set(e)&moved}
    before=sum(current.edge_stats(e)['cost'] for e in changed&old)
    after=sum(trial.edge_stats(e)['cost'] for e in changed&new)
    before+=sum(current.cell_shape(c)['cost'] for c in cells if c in current.cells)
    after+=sum(trial.cell_shape(c)['cost'] for c in cells if c in trial.cells)
    before+=sum(current.anchor_cost(k) for k in moved if k in current.xyz)
    after+=sum(trial.anchor_cost(k) for k in moved)
    return before-after+current.p.extra_cell_penalty*(len(current.cells)-len(trial.cells))


def _shape_context(net):
    """Local reference area uses only directly edge-adjacent, valid polygons."""
    neighbors={c:set() for c in net.cells}
    for pair in net.edges().values():
        if len(pair)==2:
            a,b=pair;neighbors[a].add(b);neighbors[b].add(a)
    shapes={c:net.cell_shape(c) for c in net.cells}
    context={}
    for c,shape in shapes.items():
        areas=[shapes[k]['area'] for k in neighbors[c] if shapes[k]['valid'] and shapes[k]['area']>0]
        scale=float(np.median(areas)) if len(areas)>=3 else np.nan
        context[c]=dict(sides=shape['sides'],area_um2=shape['area'],neighbor_area_um2=scale,
                        area_ratio=shape['area']/scale,aspect=_aspect(net,c))
    return context


def _shape_loss(ratio,aspect):
    """Symmetric size penalty and a soft penalty for elongation."""
    return np.log(max(ratio,1e-6))**2+max(0.,aspect-1.5)**2


def refine_conflicts(net,index,assigned,positions,deep,depth,method,locked,p,*,review=False):
    """Propose straight dividers or bounded shifts of an unlocked shared edge."""
    current=net;logs=[];accepted_count=0;changed_cells=set()
    if review:
        context=_shape_context(net)
        p=replace(p,split_fractions=p.review_fractions,min_ridge_contrast=p.review_ridge_contrast,
                  refinement_rounds=1,max_changes=p.max_shape_changes)
    for round_number in range(p.refinement_rounds):
        owner,_=index.locate(positions);touched=set();progress=False
        targets=[c for c in current.cells if c not in locked and np.sum((owner==c)&(~deep))>=2
                 and np.any((owner==c)&(assigned<0)&(~deep))]
        for c in targets:
            if c in touched or c not in index.regions or accepted_count>=p.max_changes:continue
            info=context[c] if review else {}
            if review and not (np.isfinite(info['area_ratio']) and
                    (info['area_ratio']>=p.large_area_ratio or info['aspect']>=p.elongated_aspect)):continue
            involved_rows=np.flatnonzero((owner==c)&(~deep))
            options=_split_options(current,c,index.regions[c],positions[involved_rows],p,info if review else None)
            proposals=[]
            for _,i,j,ends,edges,stats in options:
                try:
                    trial,detail=split_proposal(current,c,i,j,points=ends)
                    for e,k in zip(edges,detail['new_corners']):_subdivide_curve(current,trial,e,k)
                    proposals.append((trial,'split',detail,stats))
                except (ChartError,ValueError):continue
            # An overcrowded patch beside an empty unlocked patch can instead
            # be repaired by moving their shared boundary, without adding a cell.
            frozen={k for cell in locked for k in current.cells[cell]} if not review else set()
            for e,cells in (() if review else current.edges().items()):
                if c not in cells or len(cells)!=2 or set(e)&frozen:continue
                other=next(x for x in cells if x!=c)
                if other in locked or np.any(assigned==other):continue
                a,b=(current.xyz[k] for k in e);normal=current.cell_normals[c]
                direction=np.cross(normal,b-a);direction/=max(np.linalg.norm(direction),1e-12)
                for amount in (-p.max_boundary_shift_um,-p.max_boundary_shift_um/2,p.max_boundary_shift_um/2,p.max_boundary_shift_um):
                    trial=current.clone()
                    try:
                        for k in e:
                            chart=current.node_charts.get(k) or current.geometry.chart(current.xyz[k],p.max_boundary_shift_um+2.5)
                            old_uv=(current.xyz[k]-chart.origin)@chart.basis
                            point=chart.lift(old_uv+amount*(direction@chart.basis))[0]
                            if not np.isfinite(point).all():raise ChartError('Shift leaves surface')
                            trial.xyz[k]=point;trial.coordinates[k]=old_uv+amount*(direction@chart.basis)
                            trial.node_charts[k]=chart
                        ok,stats=_ridge(index.regions[c],np.array([trial.xyz[k] for k in e]),trial,p)
                        if ok:proposals.append((trial,'boundary adjustment',dict(cell_a=c,cell_b=other,new_corners=[],new_edge=e),stats))
                    except ChartError:continue
            best=None
            if not proposals:
                logs.append(dict(round=round_number+1,parent=c,kind='shape split' if review else 'review',
                                 accepted=False,reason='no supported separating proposal',**info))
            for trial,kind,detail,stats in proposals:
                row=dict(round=round_number+1,parent=c,kind='shape split' if review else kind,
                         other=detail['cell_b'],accepted=False,reason='not selected',**stats,**info);logs.append(row)
                row['corner_a'],row['corner_b']=detail['new_edge']
                cells,nodes=_affected(current,trial)
                if kind=='boundary adjustment':
                    nodes=set(detail['new_edge']);cells={k for k,cycle in current.cells.items() if set(cycle)&nodes}
                if cells&touched:row['reason']='overlapping local edit';continue
                if kind=='boundary adjustment' and cells&locked:row['reason']='locked boundary';continue
                if any(not trial.cell_shape(k)['valid'] for k in cells if k in trial.cells):row['reason']='invalid shape';continue
                children=(detail['cell_a'],detail['cell_b'])
                if kind=='split' and any(not trial.p.min_sides<=len(trial.cells[k])<=trial.p.max_sides or
                    trial.cell_shape(k)['area']<p.min_child_area_um2 for k in children):row['reason']='child shape constraints';continue
                shape_gain=0.
                if review:
                    ratios=[trial.cell_shape(k)['area']/info['neighbor_area_um2'] for k in children]
                    aspects=[_aspect(trial,k) for k in children]
                    shape_gain=_shape_loss(info['area_ratio'],info['aspect'])-np.mean(
                        [_shape_loss(r,a) for r,a in zip(ratios,aspects)])
                    row.update(shape_gain=shape_gain,min_child_ratio=min(ratios),max_child_aspect=max(aspects))
                    if min(ratios)<p.min_child_ratio or max(aspects)>max(p.elongated_aspect,info['aspect']) or shape_gain<=0:
                        row['reason']='no plausible shape improvement';continue
                if any(trial.p.min_sides<=len(current.cells[k])<=trial.p.max_sides and
                    not trial.p.min_sides<=len(trial.cells[k])<=trial.p.max_sides for k in cells&set(current.cells)):
                    row['reason']='would spoil neighbour degree';continue
                try:
                    regions=_trial_regions(trial,cells,index)
                    relevant=np.flatnonzero(np.isfinite(positions).all(axis=1)&
                        (np.isin(owner,list(cells))|np.isin(assigned,list(cells))))
                    hit=np.zeros(len(relevant),int);where=np.full(len(relevant),-1,int)
                    for k in cells:
                        if k not in regions:continue
                        inside=regions[k].contains(positions[relevant]);hit+=inside;where[inside]=k
                    remap={}
                    if kind=='split':
                        remap={int(i):int(k) for i,k,h in zip(relevant,where,hit)
                            if assigned[i]==c and h==1 and k in children and k!=c}
                    displaced=(assigned[relevant]>=0)&((hit!=1)|(where!=assigned[relevant]))
                    displaced&=~np.isin(relevant,list(remap))
                    if displaced.any():
                        row['reason']='would displace an existing assignment';continue
                    trial_assigned=assigned.copy()
                    for i,k in remap.items():trial_assigned[i]=k
                    available=[k for k in children if not np.any(trial_assigned==k)]
                    additions=[]
                    for k in available:
                        candidates=relevant[(hit==1)&(where==k)&(assigned[relevant]<0)&(~deep[relevant])]
                        if len(candidates):
                            distance=np.linalg.norm(positions-regions[k].center,axis=1)
                            additions.append((choose_keeper(candidates,depth,distance,deep,p),k))
                    if not additions:row['reason']='does not resolve an assignment';continue
                    gain=_edit_gain(current,trial,cells,nodes);score=gain+p.assignment_reward*len(additions)+shape_gain
                    row.update(bcat_shape_gain=gain,improvement=score,additional_assignments=len(additions))
                    if not np.isfinite(score) or gain < -p.max_bcat_cost_increase or score<p.min_improvement:
                        row['reason']='Bcat / shape cost';continue
                    # All changed edges must be continuous on the original mesh.
                    for e,incident in trial.edges().items():
                        if set(incident)&cells:trial.edge_line(e)
                    local_edges={e for e,incident in trial.edges().items() if set(incident)&cells}
                    if crossing_edges(trial,local_edges):row['reason']='crossing surface boundaries';continue
                    if best is None or score>best[0]:best=(score,trial,regions,cells,additions,remap,row)
                except (ChartError,ValueError):row['reason']='unresolved local geometry'
            if best is not None:
                _,current,regions,cells,additions,remap,row=best;row['accepted']=True;row['reason']='accepted'
                index.regions=regions;changed_cells.update(cells);touched.update(cells)
                for i,k in remap.items():assigned[i]=k
                for i,k in additions:assigned[i]=k;method[i]=row['kind']
                accepted_count+=1;progress=True
        if not progress:break
    return current,index,pd.DataFrame(logs),changed_cells


def _merge_fragments(net,index,assigned,positions,locked,ignored,p):
    """Absorb extreme empty fragments only across a weak, observed shared edge."""
    context=_shape_context(net);owner,_=index.locate(positions)
    occupied=set(assigned[assigned>=0]);empty=set(index.regions)-occupied-set(owner)
    conflicts=set(owner[(assigned<0)&~ignored])
    frozen={k for c in locked for k in net.cells[c]}
    logs=[];touched=set();count=0
    for c in sorted(empty,key=lambda c:(np.nan_to_num(context[c]['area_ratio'],nan=np.inf),c)):
        if count>=p.max_shape_changes:break
        info=context[c];ratio=info['area_ratio']
        irregular=info['sides']<net.p.min_sides or info['aspect']>=p.elongated_aspect
        if c in touched or not 0<ratio<=(p.small_irregular_ratio if irregular else p.small_area_ratio):continue
        best=None
        for edge,pair in net.edges().items():
            if len(pair)!=2 or c not in pair:continue
            other=pair[1] if pair[0]==c else pair[0]
            if other not in occupied or other in conflicts:continue
            row=dict(parent=c,other=other,kind='empty merge',corner_a=edge[0],corner_b=edge[1],
                     accepted=False,reason='not selected',**info)
            logs.append(row)
            if other in locked or frozen.intersection(edge):
                row['reason']='locked boundary';continue
            if other in touched:row['reason']='overlapping local edit';continue
            stats=net.edge_stats(edge)
            _,ridge=_ridge(index.regions[c],np.array([net.xyz[k] for k in edge]),net,p)
            row.update(support=stats['support'],**ridge)
            if ridge['ridge_observed']<p.min_ridge_observation or ridge['ridge_quality']<p.min_ridge_quality:
                row['reason']='insufficient membrane observations';continue
            if (stats['support']>p.max_merge_support or ridge['ridge_contrast']>p.max_merge_contrast
                    or ridge['ridge_fraction']>=.6):
                row['reason']='supported membrane';continue
            try:
                trial,detail=merge_proposal(net,edge)
                # The occupied ID must survive regardless of edge iteration order.
                if detail['cell_a']==c:
                    trial.cells[other]=trial.cells.pop(c)
                    trial.source_cells[other]=trial.source_cells.pop(c)
                    trial.cell_normals.pop(c)
                    trial.cell_normals[other]=net.cell_normals[other]
                cells,nodes=_affected(net,trial)
                if cells&(locked|touched) or not cells.issubset(index.regions):
                    row['reason']='protected or invalid neighborhood';continue
                if any(not trial.cell_shape(k)['valid'] or not trial.p.min_sides<=len(trial.cells[k])<=trial.p.max_sides
                       for k in cells-{c}):
                    row['reason']='invalid shape or degree';continue
                size=trial.cell_shape(other)['area']/info['neighbor_area_um2'];aspect=_aspect(trial,other)
                shape_gain=_shape_loss(ratio,info['aspect'])-_shape_loss(size,aspect)
                row.update(merged_area_ratio=size,merged_aspect=aspect,shape_gain=shape_gain)
                if not (p.small_area_ratio<size<p.large_area_ratio and aspect<p.elongated_aspect and shape_gain>0):
                    row['reason']='no plausible shape improvement';continue
                gain=_edit_gain(net,trial,cells,nodes)
                score=gain+shape_gain
                row.update(bcat_shape_gain=gain,improvement=score)
                if not np.isfinite(score) or gain < -p.max_bcat_cost_increase or score<p.min_improvement:
                    row['reason']='Bcat / shape cost';continue
                regions=_trial_regions(trial,cells,index)
                # A merge may straighten two adjacent boundaries. Do not silently
                # move any assigned or unresolved nucleus across either of them.
                if any(not np.array_equal(regions[k].contains(positions),owner==k) for k in cells-{c}):
                    row['reason']='would change nucleus membership';continue
                local_edges={e for e,incident in trial.edges().items() if set(incident)&cells}
                if crossing_edges(trial,local_edges):row['reason']='crossing surface boundaries';continue
                if best is None or score>best[0]:best=(score,trial,regions,cells,row)
            except (ChartError,ValueError):row['reason']='unresolved local geometry'
        if best is not None:
            _,net,index.regions,cells,row=best
            row.update(accepted=True,reason='accepted');touched.update(cells);count+=1
    return net,pd.DataFrame(logs),touched


def match_nuclei(net,polygon_data,nuclei,correction,parameters=None,*,projection='corrected'):
    """Run independent assignments from either corrected or raw surface projections."""
    if projection not in ('corrected','raw'):raise ValueError('Expected corrected or raw projection')
    p=parameters or AssignmentParameters();index=PatchIndex(net,polygon_data)
    centers={c:r.center for c,r in index.regions.items()}
    initial_patches=pd.DataFrame([dict(patch=c,x=centers[c][0],y=centers[c][1],z=centers[c][2],**info)
                                  for c,info in _shape_context(net).items() if c in centers])
    original=np.asarray(nuclei['projected_xyz'] if 'projected_xyz' in nuclei else correction['original_xyz'])
    initial=original if projection=='raw' else np.asarray(correction['corrected_xyz'])
    positions=initial.copy()
    depth=np.asarray(nuclei['projection_distance_um']);ids=np.asarray(nuclei['projected_vertex_ids'])
    median,ratio,deep,neighbor_count=local_depths(net.geometry.surface,ids,depth,p)
    owner,hits=index.locate(positions);boundary=np.full(len(ids),np.nan);center=np.full(len(ids),np.inf)
    for i in np.flatnonzero(owner>=0):
        region=index.regions[owner[i]];boundary[i]=region.boundary_distance(positions[i])[0]
        center[i]=np.linalg.norm(positions[i]-region.center)
    assigned=np.full(len(ids),-1,int);method=np.full(len(ids),'unassigned',dtype='<U64');locked=set()
    edges=polygon_data['edges'];cell_table=polygon_data['cells'].set_index('cell_id')
    edge_bad=(~edges.valid)|(edges.support<p.edge_support)|(edges.observed_fraction<p.edge_observation)|(edges.raw_quality<p.edge_quality)
    unsafe=set(edges.loc[edge_bad,'cell_a'])|set(edges.loc[edge_bad,'cell_b'])
    for c in net.cells:
        rows=np.flatnonzero(owner==c)
        if len(rows)==1 and c not in unsafe and cell_table.loc[c,'degree_ok'] and cell_table.loc[c,'geometry_valid']:
            i=rows[0]
            if not deep[i] and boundary[i]>=p.safe_margin_um:locked.add(c);assigned[i]=c;method[i]='locked safe'
    snapshots={}
    def snapshot(key):snapshots[key]=dict(assigned=assigned.copy(),positions=positions.copy(),method=method.copy())
    snapshot('locked')
    shared={}
    for c in net.cells:
        if c in locked:continue
        rows=np.flatnonzero(owner==c)
        # Deep singletons remain provisional until all ordinary candidates have
        # had access to the empty patches.
        rows=rows[~deep[rows]]
        if len(rows)>1:
            shared[c]=rows
        elif len(rows)==1:
            assigned[rows]=c;method[rows]='retained in patch'
    routes=assign_remaining(net,index,assigned,positions,original,deep,depth,method,p,shared=shared)
    snapshot('assigned')
    net,index,proposals,changed=refine_conflicts(net,index,assigned,positions,deep,depth,method,locked,p)
    if p.shape_review and p.refinement_rounds and p.max_changes:
        net,index,splits,edits=refine_conflicts(net,index,assigned,positions,deep,depth,method,locked,p,review=True)
        changed.update(edits)
        proposals=pd.concat([proposals,splits],ignore_index=True)
    # Allocate newly available interiors, including deep nuclei only after
    # ordinary nuclei, without letting them alone trigger a split.
    current_owner,_=index.locate(positions)
    for is_deep in (False,True):
        if is_deep:routes+=assign_remaining(net,index,assigned,positions,original,deep,depth,method,p)
        for c in net.cells:
            if np.any(assigned==c):continue
            rows=np.flatnonzero((current_owner==c)&(assigned<0)&(deep==is_deep))
            distance=np.linalg.norm(positions-index.regions[c].center,axis=1) if c in index.regions else center
            i=choose_keeper(rows,depth,distance,deep,p)
            if i>=0:assigned[i]=c;method[i]='deep last priority' if is_deep else 'retained after refinement'
    # Keep the measurements but do not use a deep extra to fill a nearby hole.
    ignored=deep&(assigned<0)&(current_owner>=0)&np.isin(current_owner,assigned[assigned>=0])
    method[ignored]='ignored deep extra'
    routes+=assign_remaining(net,index,assigned,positions,original,deep,depth,method,p,allow_deep=True,excluded=ignored)
    if p.shape_review and p.refinement_rounds and p.max_changes:
        net,merges,edits=_merge_fragments(net,index,assigned,positions,locked,ignored,p)
        changed.update(edits)
        proposals=pd.concat([proposals,merges],ignore_index=True)
    snapshot('final')
    final=describe_network(net)
    result_table=pd.DataFrame(dict(nucleus_row=np.arange(len(ids)),cell_id=nuclei['cell_id'],initial_patch=owner,
        assigned_patch=assigned,method=method,projection_depth_um=depth,neighbor_median_depth_um=median,
        depth_ratio=ratio,depth_neighbor_count=neighbor_count,very_deep=deep,initial_membership_count=hits,
        initial_boundary_distance_um=boundary,locked=np.isin(assigned,list(locked)),projection=projection,
        ignored_deep_extra=ignored,unresolved=(ids>=0)&(assigned<0)&~ignored))
    reason=np.where(ids<0,'original projection rejected',np.where(hits>1,'ambiguous patch overlap',
        np.where(deep,'deep candidate unresolved',np.where(owner<0,'outside valid fitted patches','unresolved excess nucleus'))))
    result_table['unassigned_reason']=np.where(ignored,'ignored deep extra',np.where(assigned<0,reason,''))
    for label,xyz in [('original',original),('corrected',correction['corrected_xyz']),('input',initial),('matched',positions)]:
        for j,axis in enumerate('xyz'):result_table[label+'_'+axis]=xyz[:,j]
    final_owner,_=index.locate(positions);patch_rows=[]
    result_table['final_containment']=final_owner
    context=_shape_context(net)
    for c in net.cells:
        residents=np.flatnonzero(assigned==c);unassigned=np.sum((final_owner==c)&(assigned<0)&~ignored)
        region=index.regions.get(c)
        status='locked safe' if c in locked else 'empty' if not len(residents) else 'unresolved excess' if unassigned else 'modified' if c in changed else 'assigned'
        point=region.center if region is not None else net.xyz[net.cells[c][0]]
        patch_rows.append(dict(patch=c,status=status,nucleus_row=int(residents[0]) if len(residents) else -1,
            assigned_count=len(residents),unassigned_inside=int(unassigned),locked=c in locked,modified=c in changed,
            ignored_inside=int(np.sum((final_owner==c)&ignored)),**context[c],
            membership_valid=c in index.regions,geometry_reason=index.errors.get(c,''),x=point[0],y=point[1],z=point[2]))
    assert len(set(assigned[assigned>=0]))==np.sum(assigned>=0)
    assert all(assigned[i]==snapshots['locked']['assigned'][i] for i in np.flatnonzero(snapshots['locked']['assigned']>=0))
    for i in np.flatnonzero(assigned>=0):
        assert index.regions[assigned[i]].contains(positions[i])[0]
    return dict(nuclei=result_table,initial_patches=initial_patches,patches=pd.DataFrame(patch_rows),proposals=proposals,
        routes=pd.DataFrame(routes),snapshots=snapshots,initial_polygons=polygon_data,final_polygons=final,
        parameters=asdict(p),locked_cells=np.array(sorted(locked),int))


def save_assignment(result,stem,metadata):
    stem=Path(stem);arrays={}
    for key in ('nuclei','initial_patches','patches','proposals','routes'):result[key].to_csv(str(stem)+'_'+key+'.csv',index=False)
    for name,snapshot in result['snapshots'].items():
        for key,value in snapshot.items():arrays[name+'_'+key]=value
    data=result['final_polygons']
    for key in ('segments','segment_faces','segment_edge','corners','corner_ids'):arrays['final_'+key]=data[key]
    arrays['final_cycles_json']=json.dumps(data['cycles']);arrays['locked_cells']=result['locked_cells']
    for kind in ('cells','edges','omitted'):data[kind].to_csv(str(stem)+'_final_'+kind+'.csv',index=False)
    arrays['metadata_json']=json.dumps(metadata)
    np.savez_compressed(str(stem)+'.npz',**arrays)


def load_assignment(stem,initial):
    stem=Path(stem);result={}
    for key in ('nuclei','initial_patches','patches','proposals','routes'):
        if key=='initial_patches' and not Path(str(stem)+'_'+key+'.csv').exists():continue
        try:
            # Keep source IDs verbatim, but restore empty numeric fields as NaN
            # (not strings), particularly for rejected surface projections.
            result[key]=pd.read_csv(str(stem)+'_'+key+'.csv',keep_default_na=False,
                na_values=[''],dtype={'cell_id':str} if key=='nuclei' else None)
        except pd.errors.EmptyDataError:result[key]=pd.DataFrame()
    with np.load(str(stem)+'.npz',allow_pickle=False) as z:
        result['snapshots']={s:{k:z[s+'_'+k] for k in ('assigned','positions','method')} for s in ('locked','assigned','final')}
        final={k:z['final_'+k] for k in ('segments','segment_faces','segment_edge','corners','corner_ids')}
        final['cycles']={int(c):tuple(v) for c,v in json.loads(str(z['final_cycles_json'])).items()}
        result['locked_cells']=z['locked_cells'];metadata=json.loads(str(z['metadata_json']))
    for kind in ('cells','edges','omitted'):final[kind]=pd.read_csv(str(stem)+'_final_'+kind+'.csv')
    result.update(final_polygons=final,initial_polygons=initial,parameters=metadata['parameters'],metadata=metadata)
    return result
