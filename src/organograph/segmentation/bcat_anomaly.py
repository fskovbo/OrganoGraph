"""Evidence-gated local review of long edges and unusually large/elongated cells.

Shape outliers trigger a search, not an automatic correction. Off-centre splits
and merge/resplit hypotheses must contain a ridge above their immediate flanks.
Areas/aspects are tangent-plane approximations used only for fitting diagnostics.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import pandas as pd
from .bcat_polygons import (
    ChartError, _basis, _unit, _affected, _local_objective,
    split_proposal, merge_proposal, crossing_edges,
)


@dataclass(frozen=True)
class AnomalyParameters:
    long_edge_ratio: float = 1.8
    longest_margin: float = 1.02
    large_area_ratio: float = 1.6
    aspect_ratio: float = 2.2
    min_neighbors: int = 3
    endpoint_fractions: tuple = (.12, .3, .5, .7, .88)
    endpoint_offset_um: float = .6
    endpoint_offset_steps: int = 4
    sites_per_edge: int = 5
    flank_um: float = .9
    endpoint_cap_um: float = .5
    min_ridge_contrast: float = .04
    min_ridge_fraction: float = .45
    min_mean_signal: float = .15
    min_observed_fraction: float = .85
    min_raw_quality: float = .15
    min_junction_contrast: float = .04
    min_context_support: float = .35
    min_divider_um: float = 1.
    max_divider_ratio: float = 2.
    min_child_area_um2: float = 10.
    min_child_area_ratio: float = .4
    area_weight: float = 24.
    aspect_weight: float = 8.
    length_weight: float = 3.
    min_improvement: float = .5
    geometry_shortlist: int = 16
    proposals_to_refine: int = 2
    rounds: int = 2
    max_changes_per_round: int = 30

    def __post_init__(self):
        for k,v in asdict(self).items():
            if not np.isfinite(v).all() or np.any(np.asarray(v)<0):
                raise ValueError(f'{k} must be finite and nonnegative')
        for k in ('long_edge_ratio','large_area_ratio','aspect_ratio','longest_margin'):
            if getattr(self,k)<=1:raise ValueError(f'{k} must exceed one')
        for k in ('min_neighbors','sites_per_edge','endpoint_offset_steps','geometry_shortlist','proposals_to_refine','rounds','max_changes_per_round'):
            if not isinstance(getattr(self,k),int) or getattr(self,k)<1:raise ValueError(f'{k} must be a positive integer')
        if not self.endpoint_fractions or any(not 0<x<1 for x in self.endpoint_fractions):
            raise ValueError('Endpoint fractions must lie inside (0, 1)')
        for k in ('min_ridge_fraction','min_observed_fraction','min_raw_quality','min_context_support'):
            if getattr(self,k)>1:raise ValueError(f'{k} must not exceed one')
        if self.flank_um<=0 or self.min_divider_um<=0:raise ValueError('Sampling scales must be positive')


def polygon_aspect(xy):
    """Ratio of principal RMS radii of the filled polygon, not its vertices."""
    xy=np.asarray(xy,float);xy=xy-xy.mean(axis=0)
    x,y=xy.T;u,v=np.roll(xy,-1,axis=0).T;cross=x*v-u*y;area=cross.sum()/2
    if abs(area)<1e-10:return np.inf
    center=np.array([np.sum((x+u)*cross),np.sum((y+v)*cross)])/(6*area)
    xx=np.sum((x*x+x*u+u*u)*cross)/(12*area)
    yy=np.sum((y*y+y*v+v*v)*cross)/(12*area)
    x_y=np.sum((2*x*y+x*v+u*y+2*u*v)*cross)/(24*area)
    cov=np.array([[xx,x_y],[x_y,yy]])-np.outer(center,center)
    eig=np.linalg.eigvalsh(cov)
    return float(np.sqrt(eig[-1]/eig[0])) if eig[0]>1e-12 else np.inf


def _aspect(net,cell):
    xyz=np.array([net.xyz[k] for k in net.cells[cell]])
    return polygon_aspect((xyz-xyz.mean(axis=0))@_basis(net.cell_normals[cell]))


def diagnose_anomalies(net,parameters=None):
    """Immediate cell neighbours and the other edges of both incident polygons."""
    p=parameters or AnomalyParameters();edges=net.edges()
    neighbors={c:set() for c in net.cells};cell_edges={c:set() for c in net.cells}
    lengths={}
    for e,cells in edges.items():
        try:
            seg,_=net.chart_for_edge(e).line(*(net.xyz[k] for k in e))
            lengths[e]=float(np.linalg.norm(seg[:,1]-seg[:,0],axis=1).sum())
        except ChartError:lengths[e]=np.nan
        for c in cells:
            neighbors[c].update(set(cells)-{c});cell_edges[c].add(e)
    areas={c:net.cell_shape(c)['area'] for c in net.cells}
    aspects={c:_aspect(net,c) for c in net.cells};edge_rows=[];long_cells=set()
    for e,cells in sorted(edges.items()):
        surrounding=set().union(*(cell_edges[c] for c in cells))-{e}
        other=np.array([lengths[k] for k in surrounding]);other=other[np.isfinite(other)&(other>0)]
        median=float(np.median(other)) if len(other) else np.nan
        maximum=float(other.max()) if len(other) else np.nan
        ratio=lengths[e]/median;max_ratio=lengths[e]/maximum
        flag=bool(ratio>=p.long_edge_ratio and max_ratio>=p.longest_margin)
        if flag:long_cells.update(cells)
        edge_rows.append(dict(corner_a=e[0],corner_b=e[1],cell_a=cells[0],cell_b=cells[1] if len(cells)>1 else -1,
            surface_length_um=lengths[e],neighbor_median_um=median,neighbor_max_um=maximum,
            length_ratio=ratio,longest_ratio=max_ratio,long_edge=flag))
    rows=[]
    for c in sorted(net.cells):
        ns=sorted(neighbors[c]);enough=len(ns)>=p.min_neighbors
        a=float(np.median([areas[k] for k in ns])) if ns else np.nan
        aspect_ref=float(np.median([aspects[k] for k in ns])) if ns else np.nan
        ratio=areas[c]/a;large=bool(enough and ratio>=p.large_area_ratio)
        elongated=bool(aspects[c]>=p.aspect_ratio)
        reasons=[s for yes,s in ((c in long_cells,'long edge'),(large,'large area'),(elongated,'elongated')) if yes]
        rows.append(dict(cell_id=c,sides=len(net.cells[c]),tangent_area_um2=areas[c],neighbor_area_um2=a,
            area_ratio=ratio,aspect_ratio=aspects[c],neighbor_aspect=aspect_ref,neighbor_count=len(ns),
            large_area=large,elongated=elongated,long_edge=c in long_cells,flagged=bool(reasons),
            flags=', '.join(reasons)))
    return dict(cells=pd.DataFrame(rows),edges=pd.DataFrame(edge_rows))


def ridge_evidence(chart,points,evidence,quality,p):
    """Interior ridge minus BOTH local flanks; exclude bright endpoint caps."""
    uv=(np.asarray(points)-chart.origin)@chart.basis;d=uv[1]-uv[0];length=np.linalg.norm(d)
    if length<1e-8:return dict(ridge_contrast=0.,ridge_fraction=0.,signal=0.,observed=0.,raw_quality=0.)
    cap=min(.35,p.endpoint_cap_um/length);t=np.linspace(cap,1-cap,max(7,int(length/.3)))
    center=uv[0]+t[:,None]*d;side=_unit(np.array([-d[1],d[0]]))
    offsets=np.array([-.15,0,.15,-p.flank_um,p.flank_um])
    vals=chart.sample((center[:,None]+offsets[None,:,None]*side).reshape(-1,2),evidence).reshape(-1,5)
    ok=np.isfinite(vals).all(axis=1);signal=np.nan_to_num(vals[:,:3]).mean(axis=1)
    contrast=signal-np.nan_to_num(vals[:,3:]).mean(axis=1)
    q=chart.sample(center,quality)
    return dict(ridge_contrast=float(contrast[ok].mean()) if ok.any() else 0.,
        ridge_fraction=float(np.mean(ok&(contrast>=p.min_ridge_contrast))),
        signal=float(signal[ok].mean()) if ok.any() else 0.,observed=float(ok.mean()),
        raw_quality=float(np.nan_to_num(q).mean()))


def _ridge_ok(v,p):
    return (v['ridge_contrast']>=p.min_ridge_contrast and v['ridge_fraction']>=p.min_ridge_fraction
        and v['signal']>=p.min_mean_signal and v['observed']>=p.min_observed_fraction
        and v['raw_quality']>=p.min_raw_quality)


def _junction_score(chart,xy,values):
    # A third separated arm ranks candidate junctions. The final gate below uses
    # the actual three proposed edge directions, so an unrelated nearby peak is insufficient.
    angles=np.arange(24)*2*np.pi/24;directions=np.c_[np.cos(angles),np.sin(angles)]
    samples=chart.sample((xy+np.array([.65,1.05])[:,None,None]*directions).reshape(-1,2),values).reshape(2,24)
    if not np.isfinite(samples).all():return 0.
    arms=samples.mean(axis=0);arms-=np.percentile(arms,25);selected=[]
    for i in np.argsort(arms)[::-1]:
        if all(min(abs(i-j),24-abs(i-j))>=4 for j in selected):selected.append(i)
        if len(selected)==3:break
    return float(max(0,min(arms[selected])))


def _sites(net,cell,chart,p):
    cycle=net.cells[cell];sites={};adj=net.edges()
    for i,(a,b) in enumerate(zip(cycle,np.roll(cycle,-1))):
        edge=tuple(sorted((int(a),int(b))))
        if len(adj[edge])!=2:continue
        uv=(np.array([net.xyz[a],net.xyz[b]])-chart.origin)@chart.basis
        d=uv[1]-uv[0];side=_unit(np.array([-d[1],d[0]]));candidates=[]
        for t in p.endpoint_fractions:
            if min(t,1-t)*np.linalg.norm(d)<.45:continue
            for offset in np.arange(-p.endpoint_offset_steps,p.endpoint_offset_steps+1)*p.endpoint_offset_um:
                xy=uv[0]+t*d+offset*side;point=chart.lift(xy)[0]
                if np.isfinite(point).all():candidates.append((_junction_score(chart,xy,net.evidence),point,t,offset))
        selected=[]
        for candidate in sorted(candidates,key=lambda s:s[0],reverse=True):
            if all(np.linalg.norm(candidate[1]-v[1])>=.55 for v in selected):selected.append(candidate)
            if len(selected)>=p.sites_per_edge:break
        sites[i]=selected
    return sites


def _junction_arms(net,k,p):
    neighbors={b if a==k else a for a,b in net.edges() if k in (a,b)}
    if len(neighbors)!=3:return 0.
    chart=net.node_charts[k];xy=(net.xyz[k]-chart.origin)@chart.basis
    angle=np.arange(24)*2*np.pi/24
    ring=chart.sample(xy+p.flank_um*np.c_[np.cos(angle),np.sin(angle)],net.evidence)
    if not np.isfinite(ring).all():return 0.
    background=np.percentile(ring,25);strength=[]
    for n in neighbors:
        d=(net.xyz[n]-net.xyz[k])@chart.basis;length=np.linalg.norm(d)
        distances=np.minimum(np.array([.55,.9]),length*.4)
        vals=chart.sample(xy+distances[:,None]*_unit(d),net.evidence)
        strength.append(float(np.nan_to_num(vals).mean()-background))
    # Two visible arms suffice at a weak branch; the new divider has its own stricter ridge gate.
    return float(sorted(strength)[1])


def _regularizer(net,cells,refs,p):
    area_ref,aspect_ref,length_ref=refs;value=0.
    for c in cells:
        if c not in net.cells:continue
        area=net.cell_shape(c)['area'];aspect=_aspect(net,c)
        if not np.isfinite(area+aspect) or area<=0:return np.inf
        value+=p.area_weight*(max(np.log(area/area_ref)-np.log(1.25),0)**2
                            +max(np.log(.6)-np.log(area/area_ref),0)**2)
        value+=p.aspect_weight*max(np.log(aspect/max(1.5,1.25*aspect_ref)),0)**2
    for e,incident in net.edges().items():
        if set(incident)&cells:
            length=np.linalg.norm(net.xyz[e[1]]-net.xyz[e[0]])
            value+=p.length_weight*max(length/length_ref-1.6,0)**2
    return float(value)


def _valid_children(current,trial,detail,refs,p):
    cells,_=_affected(current,trial)
    if any(not trial.cell_shape(c)['valid'] for c in cells if c in trial.cells):return 'invalid polygon geometry'
    children=(detail['cell_a'],detail['cell_b'])
    if any(not trial.p.min_sides<=len(trial.cells[c])<=trial.p.max_sides for c in children):return 'child side count'
    if any(current.p.min_sides<=len(current.cells[c])<=current.p.max_sides and
           not trial.p.min_sides<=len(trial.cells[c])<=trial.p.max_sides
           for c in cells & set(current.cells) & set(trial.cells)):return 'would spoil neighbour side count'
    if any(trial.cell_shape(c)['area']<max(p.min_child_area_um2,p.min_child_area_ratio*refs[0]) for c in children):
        return 'child area too small'
    return ''


def refine_anomalies(network,parameters=None):
    """Conservative third stage; return network plus all search/decision diagnostics.

    Search includes off-centre junctions on suspect polygons and replacement of
    suspect edges by merging their two cells then resplitting. Frozen surrounding
    scale estimates score both explanations. Existing and proposed junctions are
    refit with the same base polygon objective before model comparison. Geometry
    alone never passes the interior ridge/junction gates.
    """
    p=parameters or AnomalyParameters();current=network.clone();before=diagnose_anomalies(current,p)
    log=[];targets_log=[];candidate_segments=[];candidate_faces=[];candidate_ids=[]
    for round_index in range(p.rounds):
        diag=before if round_index==0 else diagnose_anomalies(current,p)
        ct=diag['cells'].set_index('cell_id');et=diag['edges'];edges=current.edges()
        targets=[('split',int(c.cell_id)) for c in diag['cells'].itertuples() if c.flagged]
        suspect={tuple((int(r.corner_a),int(r.corner_b))) for r in et.itertuples() if r.long_edge}
        for c in ct.index[ct.flagged]:
            options=[e for e,cs in edges.items() if c in cs and len(cs)==2]
            if options:suspect.add(min(options,key=lambda e:current.edge_stats(e)['support']))
        # Try replacing an existing suspect boundary before increasing cell count.
        targets = [('reconnect',e) for e in sorted(suspect) if len(edges.get(e,[]))==2] + targets
        locked=set();accepted=0
        for kind,target in targets:
            involved={target} if kind=='split' else set(current.edges().get(target,[]))
            status=dict(round=round_index+1,kind=kind,target=str(target),reason='',tested=0,ridge_candidates=0)
            targets_log.append(status)
            if accepted>=p.max_changes_per_round:status['reason']='round change limit';continue
            if not involved or involved&locked or not involved<=set(current.cells):status['reason']='overlapping or obsolete target';continue
            touching=[e for e,cs in current.edges().items() if set(cs)&involved]
            stats=[current.edge_stats(e) for e in touching]
            if np.mean([s['support'] for s in stats])<p.min_context_support or np.mean([s['quality'] for s in stats])<p.min_raw_quality:
                status['reason']='weak surrounding evidence';continue
            surrounding=set(c for e,cs in current.edges().items() if set(cs)&involved for c in cs)-involved
            if len(surrounding)<p.min_neighbors:status['reason']='insufficient neighbours';continue
            refs=(float(np.median([current.cell_shape(c)['area'] for c in surrounding])),
                  float(np.median([_aspect(current,c) for c in surrounding])),
                  float(np.median([s['length'] for s in stats])))
            try:
                if kind=='split':base=current;cell=target
                else:base,merged=merge_proposal(current,target);cell=merged['cell_a']
                xyz=np.array([base.xyz[k] for k in base.cells[cell]]);origin=xyz.mean(axis=0)
                chart=base.geometry.chart(origin,np.linalg.norm(xyz-origin,axis=1).max()+4,base.cell_normals[cell])
                sites=_sites(base,cell,chart,p)
            except (ChartError,ValueError) as error:status['reason']=str(error);continue
            n=len(base.cells[cell]);ranked=[];screened=[]
            for i in sites:
                for j in sites:
                    if j<=i or not base.p.min_sides<=j-i+2<=base.p.max_sides or not base.p.min_sides<=n-(j-i)+2<=base.p.max_sides:continue
                    for s in sites[i]:
                        for t in sites[j]:
                            status['tested']+=1;points=np.array([s[1],t[1]]);length=np.linalg.norm(points[1]-points[0])
                            row=dict(proposal=len(log),round=round_index+1,kind=kind,target=str(target),
                                accepted=False,reason='',endpoint_edge_i=i,endpoint_edge_j=j,
                                fraction_i=s[2],fraction_j=t[2],offset_i_um=s[3],offset_j_um=t[3],
                                length_um=length,improvement=np.nan,base_gain=np.nan,shape_gain=np.nan,
                                endpoint_junction_score=min(s[0],t[0]))
                            log.append(row);idx=row['proposal']
                            if not p.min_divider_um<=length<=p.max_divider_ratio*refs[2]:row['reason']='divider length';continue
                            ev=ridge_evidence(chart,points,current.evidence,current.quality,p);row.update(ev)
                            if not _ridge_ok(ev,p):row['reason']='no continuous local ridge';continue
                            status['ridge_candidates']+=1
                            row['reason']='below evidence shortlist'
                            score=ev['ridge_contrast']+min(s[0],t[0])+.15*ev['ridge_fraction']-.02*length/refs[2]
                            screened.append((score,idx,i,j,points))
            for _,idx,i,j,points in sorted(screened,key=lambda v:v[0],reverse=True)[:p.geometry_shortlist]:
                row=log[idx]
                try:
                    trial,detail=split_proposal(base,cell,i,j,points=points)
                    reason=_valid_children(current,trial,detail,refs,p)
                    if reason:row['reason']=reason;continue
                    changed,nodes=_affected(current,trial)
                    if changed&locked:row['reason']='overlapping proposal';continue
                    affected={c for net in (current,trial) for c,cy in net.cells.items() if set(cy)&nodes}
                    old=_local_objective(current,nodes,affected);new=_local_objective(trial,nodes,affected)
                    gain=old-new+_regularizer(current,involved,refs,p)-_regularizer(trial,set((detail['cell_a'],detail['cell_b'])),refs,p)
                    if not np.isfinite(gain):row['reason']='unresolved chart';continue
                    row['reason']='not shortlisted';row['screen_gain']=gain
                    ranked.append((gain,idx,trial,detail,nodes,affected,refs,involved))
                except (ChartError,ValueError) as error:row['reason']=str(error)
            best=None
            for _,idx,trial,detail,nodes,affected,refs,involved in sorted(ranked,key=lambda v:v[0],reverse=True)[:p.proposals_to_refine]:
                row=log[idx];reference=current.clone();reference.optimize(nodes & set(reference.xyz),steps=(.3,.15))
                trial.optimize(detail['new_corners'],steps=(.6,.3,.15))
                trial.optimize(nodes,steps=(.3,.15))
                key=detail['new_edge'];points=np.array([trial.xyz[k] for k in key])
                try:
                    ec=trial.chart_for_edge(key);curve,faces=ec.line(*points)
                    candidate_segments.extend(curve);candidate_faces.extend(faces);candidate_ids.extend([idx]*len(curve))
                    ev=ridge_evidence(ec,points,current.evidence,current.quality,p);row.update(ev)
                    row['fitted_length_um']=float(np.linalg.norm(curve[:,1]-curve[:,0],axis=1).sum())
                    if not p.min_divider_um<=row['fitted_length_um']<=p.max_divider_ratio*refs[2]:
                        row['reason']='fitted divider length';continue
                    row['junction_contrast']=min(_junction_arms(trial,k,p) for k in detail['new_corners'])
                    row['cell_a']=detail['cell_a'];row['cell_b']=detail['cell_b']
                    if not _ridge_ok(ev,p) or row['junction_contrast']<p.min_junction_contrast:
                        row['reason']='weak fitted ridge or junction';continue
                    reason=_valid_children(current,trial,detail,refs,p)
                    if reason:row['reason']=reason;continue
                    children=set((detail['cell_a'],detail['cell_b']))
                    after=_local_objective(trial,nodes,affected);reg_after=_regularizer(trial,children,refs,p)
                    base_gain=_local_objective(reference,nodes,affected)-after
                    shape_gain=_regularizer(reference,involved,refs,p)-reg_after
                    actual_gain=_local_objective(current,nodes,affected)-after+_regularizer(current,involved,refs,p)-reg_after
                    row.update(base_gain=base_gain,shape_gain=shape_gain,improvement=min(base_gain+shape_gain,actual_gain))
                    if not np.isfinite(row['improvement']) or row['improvement']<p.min_improvement:
                        row['reason']='insufficient improvement';continue
                    if any(not trial.cell_shape(c)['valid'] for c in affected if c in trial.cells):
                        row['reason']='invalid fitted geometry';continue
                    local_edges={e for e,cs in trial.edges().items() if set(cs)&affected}
                    for e in local_edges:trial.chart_for_edge(e).line(*(trial.xyz[k] for k in e))
                    if crossing_edges(trial,local_edges):row['reason']='crossing surface edges';continue
                    row['reason']='better alternative selected'
                    if best is None or row['improvement']>best[0]:best=(row['improvement'],idx,trial,affected)
                except (ChartError,ValueError) as error:row['reason']=str(error)
            status['reason']='no supported improvement'
            if best is not None:
                _,idx,current,affected=best;log[idx].update(accepted=True,reason='accepted')
                locked.update(affected);accepted+=1;status['reason']='accepted'
        if accepted==0:break
    columns=['proposal','round','kind','target','accepted','reason','improvement','base_gain','shape_gain',
             'ridge_contrast','ridge_fraction','signal','observed','raw_quality','junction_contrast','cell_a','cell_b']
    proposals=pd.DataFrame(log) if log else pd.DataFrame(columns=columns)
    for k in columns:
        if k not in proposals:proposals[k]=np.nan
    return current,dict(before=before,after=diagnose_anomalies(current,p),proposals=proposals,
        targets=pd.DataFrame(targets_log),parameters=asdict(p),
        candidate_segments=np.array(candidate_segments).reshape(-1,2,3),candidate_faces=np.array(candidate_faces,int),
        candidate_proposal=np.array(candidate_ids,int))


def save_anomaly_review(review,stem):
    for stage in ('before','after'):
        for kind,table in review[stage].items():table.to_csv(str(stem)+f'_anomaly_{stage}_{kind}.csv',index=False)
    for kind in ('proposals','targets'):review[kind].to_csv(str(stem)+f'_anomaly_{kind}.csv',index=False)
    np.savez_compressed(str(stem)+'_anomaly_candidates.npz',
        **{k:review[k] for k in ('candidate_segments','candidate_faces','candidate_proposal')},
        parameters_json=json.dumps(review['parameters']))
