"""Shared surface polygons with endpoint-only fitting and explicit topology moves.

Edges are straight in injective local tangent charts and are lifted through the
original mesh triangles. They are normal sections, not exact global geodesics.
No free polyline vertices, nuclei, or Voronoi territories enter the fit. Projected
polygon areas are used only as broad priors, not exported as measured cell areas.
"""
from dataclasses import dataclass, asdict
from copy import copy
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
import matplotlib.tri as mtri


@dataclass(frozen=True)
class PolygonParameters:
    max_corner_shift_um: float = 1.5
    new_corner_shift_um: float = 2.5
    corner_steps_um: tuple = (.4, .2)
    strip_half_width_um: float = .25
    flank_offset_um: float = 1.0
    flank_weight: float = .2
    edge_samples: int = 13
    min_edge_length_um: float = .6
    side_penalty: float = 12.0
    min_sides: int = 5
    max_sides: int = 7
    min_area_um2: float = 18.0
    max_area_um2: float = 240.0
    area_penalty: float = 5.0
    angle_penalty: float = 1.0
    corner_anchor_penalty: float = .15
    unsupported_cost: float = .65
    signal_reward: float = 1.5
    extra_cell_penalty: float = 2.0
    min_improvement: float = .5
    min_context_support: float = .55
    min_context_quality: float = .2
    merge_max_support: float = .35
    support_threshold: float = .4
    topology_rounds: int = 2
    max_changes_per_round: int = 60
    proposals_to_refine: int = 2
    geometry_weight: float = 0.

    def __post_init__(self):
        for name,value in asdict(self).items():
            v=np.asarray(value)
            if not np.isfinite(v).all() or np.any(v < 0):
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.min_sides < 3 or self.max_sides < self.min_sides:
            raise ValueError('Require 3 <= min_sides <= max_sides')
        if not 0 < self.min_area_um2 < self.max_area_um2 or self.max_corner_shift_um <= 0:
            raise ValueError('Require positive scales and ordered area bounds')
        for key in ('edge_samples','topology_rounds','max_changes_per_round','proposals_to_refine','min_sides','max_sides'):
            if not isinstance(getattr(self,key),int): raise ValueError(f'{key} must be an integer')
        if self.edge_samples < 3 or not self.corner_steps_um: raise ValueError('Insufficient fitting samples')


def _unit(v):
    return v / max(np.linalg.norm(v),1e-12)


def _basis(normal):
    n=_unit(normal); axis=np.eye(3)[np.argmin(np.abs(n))]
    u=_unit(np.cross(axis,n)); return np.column_stack([u,np.cross(n,u)])


def _signed_area(x):
    return .5*np.sum(x[:,0]*np.roll(x[:,1],-1)-x[:,1]*np.roll(x[:,0],-1))


def _simple_polygon(x):
    if len(x)<3 or _signed_area(x)<=1e-7: return False
    a=x; b=np.roll(x,-1,axis=0); d=b-a
    # Proper intersections; adjacent edges share only their common corner.
    for i in range(len(x)):
        for j in range(i+2,len(x)):
            if i==0 and j==len(x)-1: continue
            cross=lambda u,v:u[0]*v[1]-u[1]*v[0]
            den=cross(d[i],d[j])
            if abs(den)<1e-10: continue
            t=cross(a[j]-a[i],d[j])/den; u=cross(a[j]-a[i],d[i])/den
            if -1e-8<t<1+1e-8 and -1e-8<u<1+1e-8: return False
    return True


class ChartError(ValueError):
    """The local surface cannot safely be represented as one tangent chart."""


class LocalChart:
    """Original triangle connectivity, with exact barycentric lift/interpolation."""
    def __init__(self, geometry, origin, normal, radius):
        self.geometry=geometry; self.origin=np.asarray(origin); self.normal=_unit(normal)
        self.basis=_basis(self.normal)
        face_ids=np.asarray(geometry.tree.query_ball_point(origin,radius),int)
        face_ids=face_ids[geometry.normals[face_ids]@self.normal > .2]
        if not len(face_ids): raise ChartError('No surface faces in chart')
        seed=face_ids[np.argmin(np.linalg.norm(geometry.surface.centres[face_ids]-origin,axis=1))]
        # Avoid mixing spatially close but disconnected folds.
        allowed=set(face_ids); connected={int(seed)}; queue=[int(seed)]
        while queue:
            u=queue.pop()
            for v in geometry.face_neighbors[u]:
                if v in allowed and v not in connected: connected.add(v); queue.append(v)
        self.faces=np.array(sorted(connected),int)
        face_vertices=geometry.surface.f[self.faces]
        ids,inverse=np.unique(face_vertices,return_inverse=True)
        self.vertex_ids=ids; self.xyz=geometry.surface.v[ids]
        self.uv=(self.xyz-self.origin)@self.basis
        triangles=inverse.reshape(-1,3)
        tri_uv=self.uv[triangles]
        d1,d2=tri_uv[:,1]-tri_uv[:,0],tri_uv[:,2]-tri_uv[:,0]
        determinant=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]
        # mtri requires consistently counterclockwise triangles.
        negative=determinant < 0
        triangles[negative]=triangles[negative][:,[0,2,1]]
        self.triangles=triangles; self.tri_uv=self.uv[triangles]
        self.matrices=np.stack([self.tri_uv[:,1]-self.tri_uv[:,0],self.tri_uv[:,2]-self.tri_uv[:,0]],axis=2)
        try:
            self.inverse=np.linalg.inv(self.matrices)
            self.triangulation=mtri.Triangulation(self.uv[:,0],self.uv[:,1],triangles)
            self.finder=self.triangulation.get_trifinder()
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            raise ChartError('Non-injective or degenerate tangent chart') from error

    def barycentric(self, xy):
        xy=np.atleast_2d(xy)
        face=np.asarray(self.finder(xy[:,0],xy[:,1]),int)
        valid=face>=0; weights=np.full((len(xy),3),np.nan)
        ab=np.einsum('nij,nj->ni',self.inverse[face[valid]],xy[valid]-self.tri_uv[face[valid],0])
        weights[valid]=np.column_stack([1-ab.sum(axis=1),ab])
        return face,weights

    def lift(self, xy):
        faces,weights=self.barycentric(xy); xyz=np.full((len(faces),3),np.nan)
        valid=faces>=0
        xyz[valid]=np.einsum('ni,nij->nj',weights[valid],self.xyz[self.triangles[faces[valid]]])
        return xyz

    def sample(self, xy, values):
        if hasattr(values, 'sample_chart'):
            return values.sample_chart(self, xy)
        faces,weights=self.barycentric(xy); result=np.full(len(faces),np.nan)
        valid=faces>=0
        result[valid]=np.sum(weights[valid]*values[self.vertex_ids[self.triangles[faces[valid]]]],axis=1)
        return result

    def line(self, a, b):
        """Clip a straight chart segment into exact on-triangle surface pieces."""
        uv=np.array([a-self.origin,b-self.origin])@self.basis
        ab0=np.einsum('nij,nj->ni',self.inverse,uv[0]-self.tri_uv[:,0])
        ab1=np.einsum('nij,nj->ni',self.inverse,uv[1]-self.tri_uv[:,0])
        w0=np.column_stack([1-ab0.sum(axis=1),ab0]); w1=np.column_stack([1-ab1.sum(axis=1),ab1])
        delta=w1-w0
        lower=np.zeros(len(w0)); upper=np.ones(len(w0))
        for j in range(3):
            increasing=delta[:,j]>1e-12; decreasing=delta[:,j]<-1e-12
            lower[increasing]=np.maximum(lower[increasing],-w0[increasing,j]/delta[increasing,j])
            upper[decreasing]=np.minimum(upper[decreasing],-w0[decreasing,j]/delta[decreasing,j])
            upper[(~increasing)&(~decreasing)&(w0[:,j]<-1e-9)]=-1
        selected=np.flatnonzero(upper-lower > 1e-9)
        if not len(selected): raise ChartError('Straight segment leaves the chart')
        # Remove duplicate coverage when the segment lies exactly on a mesh edge.
        middle=(lower[selected]+upper[selected])/2
        containing=self.finder(*(uv[0,None]+middle[:,None]*(uv[1]-uv[0])).T)
        selected=selected[containing==selected]
        selected=selected[np.argsort(lower[selected])]
        if (not len(selected) or lower[selected[0]]>1e-6 or upper[selected[-1]]<1-1e-6
                or np.any(np.abs(lower[selected[1:]]-upper[selected[:-1]])>1e-6)):
            raise ChartError('Straight segment crosses an uncovered chart region')
        weights0=w0[selected]+lower[selected,None]*delta[selected]
        weights1=w0[selected]+upper[selected,None]*delta[selected]
        tri_xyz=self.xyz[self.triangles[selected]]
        points0=np.einsum('ni,nij->nj',weights0,tri_xyz)
        points1=np.einsum('ni,nij->nj',weights1,tri_xyz)
        if np.linalg.norm(points0[0]-a)>1e-5 or np.linalg.norm(points1[-1]-b)>1e-5:
            raise ChartError('Endpoints lie on another surface sheet')
        return np.stack([points0,points1],axis=1),self.faces[selected]


class SurfaceGeometry:
    def __init__(self,surface):
        self.surface=surface; self.tree=cKDTree(surface.centres)
        tri=surface.v[surface.f]; cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        if np.sum(np.einsum('ij,ij->i',tri[:,0],cross)) < -1e-6: cross=-cross
        self.normals=cross/np.linalg.norm(cross,axis=1)[:,None]
        edge_faces=defaultdict(list)
        for face,edges in enumerate(surface.face_edges):
            for edge in edges: edge_faces[int(edge)].append(face)
        self.face_neighbors=[[] for _ in surface.f]
        for faces in edge_faces.values():
            if len(faces)==2:
                a,b=faces; self.face_neighbors[a].append(b); self.face_neighbors[b].append(a)

    def normal(self,point):
        _,ids=self.tree.query(point,k=min(12,len(self.surface.f)))
        reference=self.normals[np.atleast_1d(ids)[0]]
        normals=self.normals[np.atleast_1d(ids)]
        return _unit(normals[normals@reference>.5].sum(axis=0))

    def chart(self,point,radius,normal=None):
        return LocalChart(self,point,self.normal(point) if normal is None else normal,radius)


class PolygonNetwork:
    """One shared corner object and one shared edge for all incident cell cycles."""
    def __init__(self,geometry,evidence,quality,parameters):
        self.geometry=geometry; self.evidence=evidence; self.quality=quality; self.p=parameters
        self.xyz={}; self.anchors={}; self.coordinates={}; self.node_charts={}; self.node_limits={}
        self.cells={}; self.cell_normals={}; self.edge_charts={}; self.new_edges=set(); self.source_cells={}
        self.omitted=[];self.saved_curves={};self.area_targets={}
        self.shape_metric=None

    def clone(self):
        result=copy(self)
        for key in ('xyz','anchors','coordinates','node_charts','node_limits','cells','cell_normals','edge_charts','source_cells','saved_curves'):
            setattr(result,key,getattr(self,key).copy())
        result.new_edges=self.new_edges.copy(); result.omitted=self.omitted.copy()
        result.area_targets=self.area_targets.copy()
        return result

    def set_area_targets(self):
        """Freeze local scales before fitting so an edit cannot change its own prior."""
        areas={c:self.cell_shape(c)['area'] for c in self.cells}
        nearby=defaultdict(set)
        for incident in self.edges().values():
            for c in incident:
                nearby[c].update(set(incident)-{c})
        typical=float(np.median([a for a in areas.values() if a>0]))
        for c in self.cells:
            samples=[areas[x] for x in nearby[c] if areas[x]>0]
            self.area_targets[c]=float(np.median(samples)) if len(samples)>=3 else typical

    def add_corner(self,point,*,new=False):
        k=max(self.xyz,default=-1)+1; point=np.asarray(point,float)
        limit=self.p.new_corner_shift_um if new else self.p.max_corner_shift_um
        chart=self.geometry.chart(point,limit+2.5)
        lifted=chart.lift([[0,0]])[0]
        if not np.isfinite(lifted).all() or np.linalg.norm(lifted-point)>1e-5:
            raise ChartError('Junction cannot be represented in its local chart')
        self.xyz[k]=point.copy(); self.anchors[k]=point.copy(); self.coordinates[k]=np.zeros(2);self.node_charts[k]=chart;self.node_limits[k]=limit
        return k

    def edges(self):
        # Connectivity is immutable tuples, so coordinate fitting can reuse the
        # adjacency. Checking the cycles also catches direct proposal edits and
        # shallow clones without requiring callers to invalidate a cache.
        signature=tuple(self.cells.items())
        if getattr(self,'_edge_signature',None)==signature:
            return self._edge_cache
        edges=defaultdict(list)
        for cell,cycle in self.cells.items():
            for a,b in zip(cycle,cycle[1:]+cycle[:1]):
                edges[tuple(sorted((int(a),int(b))))].append(cell)
        self._edge_signature=signature;self._edge_cache=dict(edges)
        return self._edge_cache

    def chart_for_edge(self,key):
        if key not in self.edge_charts:
            a,b=(self.xyz[k] for k in key)
            normal=_unit(self.geometry.normal(a)+self.geometry.normal(b))
            self.edge_charts[key]=self.geometry.chart((a+b)/2,.75*np.linalg.norm(a-b)+3.,normal)
        return self.edge_charts[key]

    def edge_line(self,key):
        """Reuse an exported surface curve while its two endpoints are fixed."""
        a,b=(self.xyz[k] for k in key)
        if key in self.saved_curves:
            curve,faces=self.saved_curves[key]
            if np.linalg.norm(curve[0,0]-a)<1e-7 and np.linalg.norm(curve[-1,1]-b)<1e-7:
                return curve,faces
        return self.chart_for_edge(key).line(a,b)

    def edge_stats(self,key):
        a,b=(self.xyz[k] for k in key); length=np.linalg.norm(b-a)
        if length < 1e-5: return dict(cost=np.inf,support=0.,quality=0.,length=length,mean=0.,observed=0.)
        try: chart=self.chart_for_edge(key)
        except ChartError: return dict(cost=np.inf,support=0.,quality=0.,length=length,mean=0.,observed=0.)
        uv=np.array([a-chart.origin,b-chart.origin])@chart.basis
        direction=uv[1]-uv[0]; sideways=_unit(np.array([-direction[1],direction[0]]))
        t=np.linspace(.03,.97,self.p.edge_samples)
        center=uv[0]+t[:,None]*direction
        offsets=np.array([-self.p.strip_half_width_um,0,self.p.strip_half_width_um,-self.p.flank_offset_um,self.p.flank_offset_um])
        values=chart.sample((center[:,None]+offsets[None,:,None]*sideways).reshape(-1,2),self.evidence).reshape(-1,5)
        observed=np.isfinite(values[:,:3]).all(axis=1)
        signal=np.sum(np.nan_to_num(values[:,:3],nan=0)*[.25,.5,.25],axis=1)
        flanks=np.nan_to_num(values[:,3:],nan=0).mean(axis=1)
        score=np.clip(signal-self.p.flank_weight*flanks,0,1)
        quality=chart.sample(center,self.quality)
        mean=float(score.mean()); support=float(np.mean(observed & (signal>=self.p.support_threshold)))
        return dict(cost=float(length*(self.p.unsupported_cost-self.p.signal_reward*mean)
                    +3*max(self.p.min_edge_length_um-length,0)**2),support=support,
                    quality=float(np.nan_to_num(quality).mean()),length=float(length),mean=mean,
                    observed=float(observed.mean()))

    def cell_shape(self,cell):
        cycle=self.cells[cell]; xyz=np.array([self.xyz[k] for k in cycle]); basis=_basis(self.cell_normals[cell])
        uv=(xyz-xyz.mean(axis=0))@basis; area=_signed_area(uv)
        if not _simple_polygon(uv): return dict(cost=np.inf,area=area,sides=len(cycle),valid=False)
        incoming=uv-np.roll(uv,1,axis=0); outgoing=np.roll(uv,-1,axis=0)-uv
        lengths=np.linalg.norm(incoming,axis=1)
        if np.any(lengths<1e-5): return dict(cost=np.inf,area=area,sides=len(cycle),valid=False)
        cosine=np.sum(incoming*outgoing,axis=1)/(lengths*np.linalg.norm(outgoing,axis=1))
        turns=np.degrees(np.arccos(np.clip(cosine,-1,1)))
        # A local metric affects regularization, never the reported measurements.
        physical_q=float(lengths.sum()/np.sqrt(area))
        min_turn=float(turns.min())
        minimum=self.p.min_area_um2
        if self.shape_metric is not None:
            transform,scale=self.shape_metric(self,cell)
            minimum*=scale
            if transform is not None:
                uv=uv@transform
                incoming=incoming@transform
                outgoing=outgoing@transform
                lengths=np.linalg.norm(incoming,axis=1)
                cosine=np.sum(incoming*outgoing,axis=1)/(lengths*np.linalg.norm(outgoing,axis=1))
                turns=np.degrees(np.arccos(np.clip(cosine,-1,1)))
        side=max(self.p.min_sides-len(cycle),0)**2+max(len(cycle)-self.p.max_sides,0)**2
        # Avoid making artificial sides by inserting nearly collinear corners.
        angle=float(np.sum((np.maximum(15-turns,0)/15)**2+(np.maximum(turns-150,0)/30)**2))
        size=max(minimum/max(area,1e-9)-1,0)**2+max(area/self.p.max_area_um2-1,0)**2
        cost=self.p.side_penalty*side+self.p.area_penalty*size+self.p.angle_penalty*angle
        # Use the same tangent chart for perimeter and area. This is a soft
        # shape prior, not a measurement of surface area on a folded mesh.
        q=float(lengths.sum()/np.sqrt(area))
        if self.p.geometry_weight:
            from .bcat_anomaly import polygon_aspect
            aspect=polygon_aspect(uv)
            target=self.area_targets.get(cell,area)
            signed=np.where(incoming[:,0]*outgoing[:,1]<incoming[:,1]*outgoing[:,0],-turns,turns)
            cost+=self.p.geometry_weight*(
                1.8*max(q-3.78,0.)**2 + .75*max(aspect-1.42,0.)**2
                +1.8*np.log(area/target)**2 + .11*np.sum(((signed-60.)/40.)**2))
        return dict(cost=float(cost),area=float(area),sides=len(cycle),valid=True,
                    min_turn_deg=min_turn,shape_index=physical_q)

    def anchor_cost(self,k):
        return self.p.corner_anchor_penalty*float(np.sum(self.coordinates[k]**2))/self.node_limits[k]**2

    def objective(self):
        values=[self.edge_stats(key)['cost'] for key in self.edges()]
        values.extend(self.cell_shape(cell)['cost'] for cell in self.cells)
        values.extend(self.anchor_cost(k) for k in self.used_corners())
        return float(sum(values)+self.p.extra_cell_penalty*len(self.cells))

    def used_corners(self):
        return sorted(set(k for cycle in self.cells.values() for k in cycle))

    def optimize(self,corners=None,steps=None,cell_cost=None):
        edges=self.edges(); corners=self.used_corners() if corners is None else sorted(set(corners))
        incident={k:[e for e in edges if k in e] for k in corners}
        cells={k:[c for c,cycle in self.cells.items() if k in cycle] for k in corners}
        history=[]
        for step in (self.p.corner_steps_um if steps is None else steps):
            moves=0; improvement=0.
            for k in corners:
                if k not in self.node_charts: continue
                def local_cost():
                    extra=sum(cell_cost(self,c) for c in cells[k]) if cell_cost else 0.
                    return sum(self.edge_stats(e)['cost'] for e in incident[k])+sum(self.cell_shape(c)['cost'] for c in cells[k])+self.anchor_cost(k)+extra
                original_uv=self.coordinates[k].copy(); original_xyz=self.xyz[k].copy()
                before=local_cost(); best=before; best_uv=original_uv; best_xyz=original_xyz
                for delta in np.array([[1,0],[-1,0],[0,1],[0,-1]])*step:
                    candidate=original_uv+delta
                    if np.linalg.norm(candidate)>self.node_limits[k]: continue
                    point=self.node_charts[k].lift(candidate)[0]
                    if not np.isfinite(point).all(): continue
                    self.coordinates[k]=candidate; self.xyz[k]=point; value=local_cost()
                    if np.isfinite(value) and value < best-1e-8: best=value; best_uv=candidate.copy();best_xyz=point.copy()
                self.coordinates[k]=best_uv; self.xyz[k]=best_xyz
                if best<before-1e-8:
                    moves+=1
                    if np.isfinite(before): improvement+=before-best
            history.append(dict(step_um=float(step),corner_moves=moves,local_improvement=float(improvement)))
        return history


def network_from_partition(initializer,parameters=None):
    """Extract closed cell cycles and shared junctions from the existing partition.

    Tiny unlabelled holes are filled for network connectivity only; the observed
    fluorescence mask and quality are unchanged. Large unobserved holes remain.
    Open/degenerate cycles are reported instead of fabricated.
    """
    p=parameters or PolygonParameters(); surface=initializer['surface']; geometry=SurfaceGeometry(surface)
    network=PolygonNetwork(geometry,initializer['evidence']['evidence'],initializer['evidence']['quality'],p)
    labels=initializer['fitted'].copy()
    if np.any(labels<0) and np.any(labels>=0):
        distance,_,nearest=dijkstra(surface.graph,indices=np.flatnonzero(labels>=0),min_only=True,
            return_predecessors=True,limit=1.5,directed=False)
        fill=(labels<0)&np.isfinite(distance)
        labels[fill]=labels[nearest[fill]]
    by_cell=defaultdict(lambda:defaultdict(list)); node_xyz={}; node_degree=defaultdict(set)
    for fi,edges in enumerate(surface.face_edges):
        for edge in edges:
            a,b=surface.edges[edge]
            if labels[a]==labels[b]: continue
            u,v=int(edge),len(surface.edges)+fi
            node_xyz[u]=surface.midpoints[edge];node_xyz[v]=surface.centres[fi]
            node_degree[u].add(v);node_degree[v].add(u)
            for cell in (labels[a],labels[b]):
                if cell>=0: by_cell[int(cell)][u].append(v);by_cell[int(cell)][v].append(u)
    junctions={k for k,neighbors in node_degree.items() if len(neighbors)>=3}
    mapped={}
    for cell,adj in sorted(by_cell.items()):
        if any(len(v)!=2 for v in adj.values()):
            network.omitted.append(dict(cell=cell,reason='open or non-simple initializer boundary'));continue
        start=min(adj); loop=[start];previous=-1;current=start
        while True:
            nxt=next(v for v in adj[current] if v!=previous)
            if nxt==start: break
            if nxt in loop: break
            loop.append(nxt);previous,current=current,nxt
        corner_nodes=[k for k in loop if k in junctions]
        if len(loop)!=len(adj) or len(corner_nodes)<3 or len(set(corner_nodes))!=len(corner_nodes):
            network.omitted.append(dict(cell=cell,reason='multiple loops or fewer than three junctions'));continue
        try:
            for k in corner_nodes:
                if k not in mapped: mapped[k]=network.add_corner(node_xyz[k])
        except ChartError as error:
            network.omitted.append(dict(cell=cell,reason=str(error)));continue
        cycle=tuple(mapped[k] for k in corner_nodes)
        xyz=np.array([network.xyz[k] for k in cycle]);normal=geometry.normal(xyz.mean(axis=0))
        if _signed_area((xyz-xyz.mean(axis=0))@_basis(normal))<0:cycle=cycle[::-1]
        network.cells[cell]=cycle;network.cell_normals[cell]=normal;network.source_cells[cell]=(cell,)
    return network,labels


def split_proposal(network,cell,i,j,points=None,*,allow_triangle=False):
    """Insert shared junctions and a divider; optionally use explicit surface sites.

    Sites correspond to edges i and j and may move off the old straight edges:
    all incident polygons then share the new junction, allowing a missed bend.
    """
    trial=network.clone();cycle=list(trial.cells[cell]);n=len(cycle)
    if i>j:
        i,j=j,i
        if points is not None:points=points[::-1]
    if i==j or (not allow_triangle and min(j-i,n-(j-i))<2):
        raise ValueError('Split endpoints must be on separated edges')
    old_edges=[tuple(sorted((cycle[k],cycle[(k+1)%n]))) for k in (i,j)]
    if any(len(network.edges().get(e,[]))!=2 for e in old_edges): raise ValueError('Cannot split at unresolved boundary')
    new=[]
    for endpoint,edge in enumerate(old_edges):
        chart=trial.chart_for_edge(edge)
        uv=np.array([trial.xyz[k]-chart.origin for k in edge])@chart.basis
        point=chart.lift(uv.mean(axis=0))[0] if points is None else np.asarray(points[endpoint])
        if not np.isfinite(point).all(): raise ChartError('Missing split junction surface')
        new.append(trial.add_corner(point,new=True))
    for edge,k in zip(old_edges,new):
        # A split changes only the two cycles incident on each endpoint.
        for c in network.edges()[edge]:
            vertices=trial.cells[c]
            out=[]
            for a,b in zip(vertices,np.roll(vertices,-1)):
                out.append(int(a))
                if tuple(sorted((int(a),int(b))))==edge:out.append(k)
            trial.cells[c]=tuple(out)
    expanded=list(trial.cells[cell]);a,b=(expanded.index(k) for k in new)
    if a>b:a,b=b,a
    first=tuple(expanded[a:b+1]);second=tuple(expanded[b:]+expanded[:a+1])
    child=max(trial.cells)+1;trial.cells[cell]=first;trial.cells[child]=second
    trial.cell_normals[child]=trial.cell_normals[cell];trial.source_cells[child]=trial.source_cells[cell]
    if cell in trial.area_targets:trial.area_targets[child]=trial.area_targets[cell]
    edge=tuple(sorted(new));trial.new_edges.add(edge)
    return trial,dict(kind='split',cell_a=cell,cell_b=child,new_corners=new,new_edge=edge)


def merge_proposal(network,edge):
    """Remove a shared edge, then suppress its now two-way junctions everywhere."""
    incident=network.edges().get(tuple(edge),[])
    if len(incident)!=2: raise ValueError('Merge requires exactly two incident cells')
    a,b=incident;trial=network.clone();adj=defaultdict(list)
    for cell in incident:
        cycle=trial.cells[cell]
        for u,v in zip(cycle,np.roll(cycle,-1)):
            if tuple(sorted((int(u),int(v))))!=tuple(edge):adj[int(u)].append(int(v));adj[int(v)].append(int(u))
    if any(len(v)!=2 for v in adj.values()):raise ValueError('Merge would create non-simple boundary')
    start=min(adj);loop=[start];prev=-1;u=start
    while True:
        v=next(x for x in adj[u] if x!=prev)
        if v==start:break
        if v in loop:raise ValueError('Merge creates multiple loops')
        loop.append(v);prev,u=u,v
    if len(loop)!=len(adj):raise ValueError('Merge creates a hole')
    xyz=np.array([trial.xyz[k] for k in loop])
    if _signed_area((xyz-xyz.mean(axis=0))@_basis(trial.cell_normals[a]))<0:loop=loop[::-1]
    trial.cells[a]=tuple(loop);del trial.cells[b];trial.cell_normals.pop(b)
    trial.area_targets.pop(b,None)
    trial.source_cells[a]=tuple(sorted(set(trial.source_cells[a]+trial.source_cells.pop(b))))
    # Only the endpoints lose a neighbor. Inspect their incident cycles
    # directly instead of rebuilding the entire graph for each proposal.
    graph={k:set() for k in edge}
    affected=[]
    for cell,cycle in trial.cells.items():
        if edge[0] not in cycle and edge[1] not in cycle:
            continue
        affected.append(cell)
        for k in edge:
            if k in cycle:
                i=cycle.index(k)
                graph[k].update((cycle[i-1],cycle[(i+1)%len(cycle)]))
    removed=[k for k in edge if len(graph[k])==2]
    for cell in affected:
        updated=tuple(k for k in trial.cells[cell] if k not in removed)
        if len(updated)<3:raise ValueError('Merge collapses a neighbouring polygon')
        trial.cells[cell]=updated
    return trial,dict(kind='merge',cell_a=a,cell_b=b,new_corners=[],new_edge=None)


def _affected(network,trial):
    cells={c for c in set(network.cells)|set(trial.cells) if network.cells.get(c)!=trial.cells.get(c)}
    nodes=set(k for c in cells for k in network.cells.get(c,())+trial.cells.get(c,()))
    return cells,nodes


def _local_objective(network,nodes,cells):
    return (sum(network.edge_stats(e)['cost'] for e in network.edges() if set(e)&nodes)
            +sum(network.cell_shape(c)['cost'] for c in cells if c in network.cells)
            +sum(network.anchor_cost(k) for k in nodes & set(network.used_corners()))
            +network.p.extra_cell_penalty*sum(c in network.cells for c in cells))


def improve_topology(network):
    """Greedy local model comparison, with explicit strong 5–7-side preferences.

    Each proposal changes all incident cell cycles. Both original and proposed
    explanations are refit locally before comparison. Only geometrically valid,
    sufficiently constrained changes are accepted; unresolved cells are retained.
    """
    current=network.clone();log=[];next_proposal=0
    for round_index in range(current.p.topology_rounds):
        # Avoid overlapping changes within a round; reconsider the updated graph next round.
        locked=set();accepted=0
        candidates=[]
        for c in current.cells:
            shape=current.cell_shape(c)
            if shape['sides']>current.p.max_sides or shape['area']>current.p.max_area_um2:
                candidates.append(('split',c))
        for edge,cells in current.edges().items():
            if len(cells)==2 and any(len(current.cells[c])<current.p.min_sides or current.cell_shape(c)['area']<current.p.min_area_um2 for c in cells):
                candidates.append(('merge',edge))
        for kind,target in candidates:
            if accepted>=current.p.max_changes_per_round:break
            involved={target} if kind=='split' else set(current.edges().get(target,[]))
            if not involved or involved & locked or any(c not in current.cells for c in involved):continue
            touching=[(e,cells) for e,cells in current.edges().items() if involved & set(cells)]
            stats=[current.edge_stats(e) for e,_ in touching]
            context=np.mean([v['support'] for v in stats]) if stats else 0.
            if context<current.p.min_context_support or np.mean([v['quality'] for v in stats])<current.p.min_context_quality:continue
            proposal_indices=[];ranked=[]
            if kind=='split':
                n=len(current.cells[target])
                options=[(i,j) for i in range(n) for j in range(i+2,n) if
                    current.p.min_sides<=j-i+2<=current.p.max_sides and
                    current.p.min_sides<=n-(j-i)+2<=current.p.max_sides]
            else:
                if current.edge_stats(target)['support']>current.p.merge_max_support:continue
                options=[None]
            for option in options:
                next_proposal+=1
                row=dict(proposal=next_proposal,round=round_index+1,kind=kind,parent=str(target),
                         accepted=False,context_support=float(context),reason='not selected',improvement=np.nan,
                         endpoint_edge_i=option[0] if option else -1,endpoint_edge_j=option[1] if option else -1)
                index=len(log);log.append(row);proposal_indices.append(index)
                try:
                    trial,detail=split_proposal(current,target,*option) if kind=='split' else merge_proposal(current,target)
                    cells,nodes=_affected(current,trial)
                    if cells & locked:row['reason']='overlapping proposal';continue
                    if any(not trial.cell_shape(c)['valid'] for c in cells if c in trial.cells):
                        row['reason']='invalid polygon geometry';continue
                    # Newly created children must both meet the explicit degree interval.
                    if kind=='split' and any(not current.p.min_sides<=len(trial.cells[c])<=current.p.max_sides for c in (detail['cell_a'],detail['cell_b'])):
                        row['reason']='child side count';continue
                    if any(current.p.min_sides<=len(current.cells[c])<=current.p.max_sides and
                           not current.p.min_sides<=len(trial.cells[c])<=current.p.max_sides
                           for c in cells & set(current.cells) & set(trial.cells)):
                        row['reason']='would spoil neighbour side count';continue
                    if kind=='split' and any(not current.p.min_area_um2<=trial.cell_shape(c)['area']<=current.p.max_area_um2
                                             for c in (detail['cell_a'],detail['cell_b'])):
                        row['reason']='implausible child area';continue
                    before=_local_objective(current,nodes,cells);after=_local_objective(trial,nodes,cells)
                    if not np.isfinite(before+after):row['reason']='unresolved local chart';continue
                    row['improvement']=before-after
                    ranked.append((before-after,index,trial,detail,cells,nodes))
                except (ChartError,ValueError) as error:row['reason']=str(error)
            best=None
            for _,index,trial,detail,cells,nodes in sorted(ranked,key=lambda x:x[0],reverse=True)[:current.p.proposals_to_refine]:
                reference=current.clone()
                # Include neighbours whose shapes change when a shared junction moves.
                affected=set(c for c,cycle in trial.cells.items() if set(cycle)&nodes)|set(c for c,cycle in current.cells.items() if set(cycle)&nodes)
                reference.optimize(nodes & set(reference.xyz),steps=(.4,.2))
                if detail['new_corners']:
                    trial.optimize(detail['new_corners'],steps=(.8,.4,.2,.1))
                trial.optimize(nodes,steps=(.4,.2))
                before=_local_objective(reference,nodes,affected);after=_local_objective(trial,nodes,affected)
                actual_before=_local_objective(current,nodes,affected)
                if not np.isfinite([before,after,actual_before]).all():
                    log[index]['reason']='unresolved neighbouring polygon';continue
                improvement=before-after
                log[index]['improvement']=float(improvement) if np.isfinite(improvement) else np.nan
                # The fitted hypothesis must improve the unmodified current model too.
                actual=actual_before-after
                if not np.isfinite(improvement+actual) or improvement<current.p.min_improvement or actual<current.p.min_improvement:
                    log[index]['reason']='insufficient improvement';continue
                if any(not trial.cell_shape(c)['valid'] for c in affected if c in trial.cells):
                    log[index]['reason']='invalid fitted geometry';continue
                try:
                    for edge in trial.edges():
                        if set(edge)&nodes:trial.chart_for_edge(edge).line(*(trial.xyz[k] for k in edge))
                except ChartError:
                    log[index]['reason']='straight edge leaves surface chart';continue
                local_edges={e for e,c in trial.edges().items() if set(c)&affected}
                if crossing_edges(trial,local_edges):
                    log[index]['reason']='crossing surface edges';continue
                if best is None or improvement>best[0]:best=(improvement,index,trial,detail,affected)
            if best is not None:
                improvement,index,current,detail,affected=best
                log[index].update(accepted=True,reason='accepted',cell_a=detail['cell_a'],cell_b=detail['cell_b'])
                locked |= affected;accepted+=1
        if accepted==0:break
    columns=['proposal','round','kind','parent','accepted','context_support','reason','improvement','cell_a','cell_b','endpoint_edge_i','endpoint_edge_j']
    return current,pd.DataFrame(log,columns=columns)


def crossing_edges(network,selected=None):
    """Detect intersections of nonincident curves on the same original triangle."""
    by_face=defaultdict(list);bad=set()
    for key in network.edges():
        if selected is not None and key not in selected:continue
        try:segments,faces=network.edge_line(key)
        except ChartError:continue
        for segment,face in zip(segments,faces):by_face[int(face)].append((key,segment))
    for face,items in by_face.items():
        if len(items)<2:continue
        basis=_basis(network.geometry.normals[face])
        for i,(e,s) in enumerate(items):
            a,b=s@basis;direction=b-a
            for other,t in items[i+1:]:
                if e==other:continue
                c,d=t@basis;delta=d-c
                cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
                determinant=cross(direction,delta)
                if abs(determinant)<1e-10:continue
                u=cross(c-a,delta)/determinant;v=cross(c-a,direction)/determinant
                if not (-1e-7<=u<=1+1e-7 and -1e-7<=v<=1+1e-7):continue
                point=s[0]+u*(s[1]-s[0])
                if any(np.linalg.norm(point-network.xyz[k])<1e-6 for k in set(e)&set(other)):continue
                bad.update((e,other))
    return bad


def describe_network(network):
    """Exact curve pieces and topology, plus explicitly approximate shape diagnostics."""
    segments=[];segment_faces=[];segment_edge=[];edge_rows=[];edges=network.edges()
    for edge_index,(key,cells) in enumerate(sorted(edges.items())):
        stats=network.edge_stats(key);reason='';curve=np.empty((0,2,3));faces=np.array([],int)
        try:curve,faces=network.edge_line(key)
        except ChartError as error:reason=str(error)
        segments.extend(curve);segment_faces.extend(faces);segment_edge.extend([edge_index]*len(curve))
        length=float(np.linalg.norm(curve[:,1]-curve[:,0],axis=1).sum()) if len(curve) else np.nan
        edge_rows.append(dict(edge_id=edge_index,corner_a=key[0],corner_b=key[1],
            cell_a=cells[0],cell_b=cells[1] if len(cells)>1 else -1,
            support=stats['support'],mean_evidence=stats['mean'],raw_quality=stats['quality'],
            observed_fraction=stats['observed'],surface_length_um=length,
            inferred=key in network.new_edges,valid=not reason,reason=reason))
    crossing=crossing_edges(network)
    for row in edge_rows:
        if (row['corner_a'],row['corner_b']) in crossing:
            row['valid']=False;row['reason']='crossing surface edges'
    table=pd.DataFrame(edge_rows,columns=['edge_id','corner_a','corner_b','cell_a','cell_b','support','mean_evidence',
        'raw_quality','observed_fraction','surface_length_um','inferred','valid','reason'])
    cell_rows=[]
    for cell,cycle in sorted(network.cells.items()):
        shape=network.cell_shape(cell);incident=table[(table.cell_a==cell)|(table.cell_b==cell)]
        cell_rows.append(dict(cell_id=cell,sides=len(cycle),degree_ok=network.p.min_sides<=len(cycle)<=network.p.max_sides,
            tangent_area_um2=shape['area'],geometry_valid=shape['valid'] and bool(incident.valid.all()),
            boundary_support=float(incident.support.mean()) if len(incident) else 0.,
            inferred_edges=int(incident.inferred.sum()),source_cells=','.join(map(str,network.source_cells[cell]))))
    cells=pd.DataFrame(cell_rows,columns=['cell_id','sides','degree_ok','tangent_area_um2','geometry_valid','boundary_support','inferred_edges','source_cells'])
    ids=np.array(network.used_corners(),int);corner_xyz=np.array([network.xyz[k] for k in ids]).reshape(-1,3)
    return dict(segments=np.array(segments).reshape(-1,2,3),segment_faces=np.array(segment_faces,int),
                segment_edge=np.array(segment_edge,int),edges=table,cells=cells,
                corner_ids=ids,corners=corner_xyz,cycles={int(c):list(v) for c,v in network.cells.items()},
                omitted=pd.DataFrame(network.omitted,columns=['cell','reason']))


def fit_polygon_stages(initializer,parameters=None):
    network,labels=network_from_partition(initializer,parameters)
    before=describe_network(network)
    history=network.optimize()
    straight=describe_network(network)
    final,proposals=improve_topology(network)
    return dict(initial=before,straight=straight,final=describe_network(final),
                junction_refinement=pd.DataFrame(history),proposals=proposals,
                parameters=asdict(network.p),connectivity_labels=labels)


def save_polygon_stages(result,stem,metadata):
    stem=Path(stem);stem.parent.mkdir(parents=True,exist_ok=True)
    arrays={'connectivity_labels':result['connectivity_labels']}
    for stage in ('initial','straight','final','refined'):
        if stage not in result:continue
        r=result[stage]
        for k in ('segments','segment_faces','segment_edge','corner_ids','corners'):arrays[stage+'_'+k]=r[k]
        arrays[stage+'_cycles_json']=json.dumps(r['cycles'])
        for k in ('edges','cells','omitted'):r[k].to_csv(str(stem)+f'_{stage}_{k}.csv',index=False)
    result['proposals'].to_csv(str(stem)+'_proposals.csv',index=False)
    result['junction_refinement'].to_csv(str(stem)+'_junction_refinement.csv',index=False)
    arrays['metadata_json']=json.dumps(dict(metadata,parameters=result['parameters']),allow_nan=False)
    np.savez_compressed(stem.with_suffix('.npz'),**arrays)
    stem.with_suffix('.json').write_text(str(arrays['metadata_json']))
