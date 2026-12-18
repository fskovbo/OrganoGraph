"""Pair independent Bcat polygons with basal cells, then review the unobserved surface."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import inspect_cells as data
import run_apical_fit as fit
import run_bcat_repairs as repairs
from organograph.segmentation import monolayer as mono, cell_caps as cc, shell_map as sm
from run_apical_fit import ROOT, folder, log, ap, S
from organograph.segmentation import apical_matching as am
from scipy.spatial.distance import cdist
import igl


def basal(name):
    """Reuse the clustered study's measured and synthetic IDs without inventing a missing one."""
    root = data.CLUSTER/name/'assignment/balanced/merged'
    net = repairs.rc.study.fit.restore(root/'model.npz',repairs.OUT/name/'fine/partition.npz',
                                       repairs.rc.fit.shape(name,'basal'))
    repairs.rc.study.set_metric(net,name)
    net.evidence = repairs.rc.field(name,clip=True)
    net = repairs.rc.study.load_curves(net,root/'curves.npz')
    t = pd.read_csv(root/'nuclei.csv',float_precision='round_trip')
    net,v,e = mono.resolve_vacancies(net,t,repairs.rc.field(name),ap.Ridges(name,'basal').alignment,
                                     defer_narrow=True)
    out = folder(name,'basal')
    ap.network(out,net)
    v.to_csv(out/'vacancies.csv',index=False)
    e.to_csv(out/'vacancy_edges.csv',index=False)
    a = pd.read_csv(data.CLUSTER/name/'final/audit.csv',float_precision='round_trip')
    active = a.loc[a.active].copy()
    ids = set(net.cells)
    unassigned = set(v.loc[v.deferred,'patch_id'])
    assert set(active.assigned_patch)==ids-unassigned and active.assigned_patch.is_unique
    assert set(active.loc[active.artificial,'assigned_patch'])==set(v.loc[v.eligible,'patch_id'])
    regions = fit.joint_fit.validated_index(net)
    owner,hits = regions.locate(active[list('xyz')].to_numpy())
    assert (hits==1).all() and (owner==active.assigned_patch).all()
    rows = []
    for c in sorted(ids):
        x = mono.interior(regions.regions[c])
        rows.append(dict(patch_id=c,sides=len(net.cells[c]),center_x=x[0],center_y=x[1],center_z=x[2]))
    p = pd.DataFrame(rows).merge(active[['cell_id','assigned_patch','artificial','status']],
                                 left_on='patch_id',right_on='assigned_patch',how='left')
    p['vacant'] = p.cell_id.isna()
    p['occupancy'] = (~p.vacant).astype(int)
    p['artificial'] = p.artificial.eq(True)
    p.loc[p.vacant,'status'] = 'unassigned'
    p.drop(columns='assigned_patch').to_csv(out/'patches.csv',index=False)
    a.to_csv(out/'audit.csv',index=False)
    active.to_csv(out/'nuclei.csv',index=False)
    log(name,'basal',len(p),'empty',unassigned)


def geometry(name,side):
    with np.load(data.io.field_dir(name,side)/'level0.npz') as z:
        return SimpleNamespace(xyz=z['xyz'],faces=z['faces'])


def network(root):
    with np.load(root/'network.npz') as z, np.load(root/'model.npz') as m:
        cycles = json.loads(str(m['meta']))['cells']
        side = {(i,j):int(c) for c,r in cycles.items() for i,j in zip(r,r[1:]+r[:1])}
        e = pd.read_csv(root/'edges.csv')
        owners = np.array([(side.get((i,j),-1),side.get((j,i),-1))
                           for i,j in e[['corner_a','corner_b']].to_numpy()])
        return z['segments'],z['segment_faces'],z['segment_edge'],owners


def measured_cap(name,key):
    """Cut the original mesh at actual curves. Leave unknown components as -1."""
    sheet = geometry(name,'apical')
    seg,face,edge,pair = network(ROOT/name/key)
    first,idx = cc._nodes(seg.reshape(-1,3))
    if sm.volume(sheet.xyz,sheet.faces)<0:
        pair = pair[:,::-1]
    return cc.partition(sheet,seg.reshape(-1,3)[first],idx.reshape(-1,2),face,pair[edge],allow_gaps=True)



def atlas(name):
    """Use the archived mapping only as a spatial prior. Trace the revised basal graph."""
    b,a = geometry(name,'basal'),geometry(name,'apical')
    with np.load(data.CLUSTER/name/'map/linked10.npz') as z:
        outer = sm.Sheet(b.xyz,b.faces,sm.prolong(z['basal'],b.faces))
        inner = sm.Sheet(a.xyz,a.faces,z['apical'])
    return outer,inner


def areas(cap):
    w = sm.face_area(cap.xyz,cap.faces)
    keep = cap.patch>=0
    return np.bincount(cap.patch[keep],weights=w[keep])


def metrics(cap,seg,owners):
    ids = np.unique(owners[owners>=0])
    area = areas(cap)[ids]
    length = np.linalg.norm(seg[:,0]-seg[:,1],axis=1)
    def total(q):
        return sum(np.bincount(c[c>=0],weights=q[c>=0],minlength=ids.max()+1)[ids] for c in owners.T)
    perim = total(length)
    center = np.stack([total(length*x)/perim for x in seg.mean(1).T],axis=1)
    return pd.DataFrame(dict(patch_id=ids,area_um2=area,perimeter_um=perim,q=perim/np.sqrt(area),
                             x=center[:,0],y=center[:,1],z=center[:,2])).set_index('patch_id')


def assess(name,key='regular'):
    path = ROOT/name/key
    cap = measured_cap(name,key)
    seg,_,idx,pair = network(path)
    p = metrics(cap,seg,pair[idx])
    net = fit.restore(name,key)
    # Assess every proposal with the original field and raw ridge sites.
    old = fit.field(name,'previous')
    ridges = ap.Ridges(name,'apical')
    rows = []
    for i,(edge,cells) in enumerate(sorted(net.edges().items())):
        line = net.edge_line(edge)[0]/S
        w = fit.mr.wall(net,edge,old,gaps=True)
        w['length'] /= S
        w['ridge_fraction'] = ridges.alignment(line)
        w['weak_fraction'] = float(w['ridge_fraction']<.10 and (w['covered']<.44 or w['support']<.28))
        for c in cells:
            rows.append(dict(patch_id=c,edge_id=i,**w))
    e = pd.DataFrame(rows)
    e.to_csv(path/'support.csv',index=False)
    for k in ('ridge_fraction','covered','support','observed','weak_fraction'):
        p['coverage' if k=='covered' else k] = (e[k]*e.length).groupby(e.patch_id).sum()/p.perimeter_um
    ag = am.adjacency(p.index,pair)
    p['sides'] = e.groupby('patch_id').size()
    p['regularity'] = am.regularity(p.sides,p.q)
    p['relative_area'] = [p.at[i,'area_um2']/np.median(
        [p.at[k,'area_um2'] for k in ag[i]] or [p.area_um2.median()]) for i in p.index]
    p['reason'] = am.accepted(p)
    p.to_csv(path/'quality.csv')
    np.savez(path/'caps.npz',xyz=cap.xyz,faces=cap.faces,patch=cap.patch)
    log(name,key,'quality',p.reason.value_counts().to_dict(),round(p.area_um2[p.reason=='fitted'].sum()/areas_total(cap),3))
    return p,cap,ag


def areas_total(cap):
    return sm.face_area(cap.xyz,cap.faces).sum()


def overlap(cap,reference,b,a):
    """Area quadrature on the same triangles as the measured lumen, in µm²."""
    xyz = cap.xyz[cap.faces]
    center = xyz.mean(1)
    area = sm.face_area(cap.xyz,cap.faces)
    common = np.zeros((int(b.index.max())+1,int(a.index.max())+1))
    for k in range(4):
        x = center if k==3 else .5*(center+xyz[:,k])
        d,i,_ = igl.point_mesh_squared_distance(x,reference.xyz,reference.faces)
        if d.max()>1.e-9:
            raise ValueError('Caps are on different surfaces')
        other = reference.patch[i]
        m = other>=0
        np.add.at(common,(cap.patch[m],other[m]),area[m]*.25)
    shared = common[np.ix_(b.index,a.index)]
    return shared/(areas(cap)[b.index,None]+a.area_um2.to_numpy()-shared)


def table(name,outer,inner,network_data):
    s = cc.trace(outer,inner,*network_data)
    cap = cc.partition(inner,s.apical,s.edges,s.apical_face,s.owners)
    basal_cap = cc.partition(outer,s.basal,s.edges,s.basal_face,s.owners)
    b = metrics(basal_cap,s.basal[s.edges],s.owners)
    projected = metrics(cap,s.apical[s.edges],s.owners)
    b[['px','py','pz','projected_area','mapped_q']] = projected[['x','y','z','area_um2','q']]
    p = pd.read_csv(ROOT/name/'basal/patches.csv').set_index('patch_id')
    b[['cell_id','sides','vacant','artificial']] = p[['cell_id','sides','vacant','artificial']]
    b['regularity'] = am.regularity(b.sides,b.q)
    o = ap.io.apical(name,stage='direct')['nuclei'].set_index('cell_id').reindex(b.cell_id)
    b[['nx','ny','nz']] = o[list('xyz')].where(o.valid.eq(True),np.nan).to_numpy()
    return b,cap,s


def match(name,key='regular'):
    out = folder(name,'match')
    (out/'source.txt').write_text(key)
    p,measured,ag = assess(name,key)
    outer,inner = atlas(name)
    source = network(ROOT/name/'basal')
    b,cap,seam = table(name,outer,inner,source)
    b.to_csv(out/'basal.csv')
    bg = am.adjacency(b.index,source[-1])
    iou = overlap(cap,measured,b,p)
    distance = cdist(b[['px','py','pz']],p[list('xyz')])
    nucleus = cdist(b[['nx','ny','nz']],p[list('xyz')])
    np.savez(out/'scores.npz',basal=b.index,apical=p.index,iou=iou,distance=distance,nuclear=nucleus)
    for strict,variant in [(False,'flexible'),(True,'fixed')]:
        assignment = am.secure(b,p,bg,ag,iou,distance,nucleus,strict=strict,lookahead=False)
        assignment.to_csv(out/(variant+'.csv'),index=False)
        assignment = am.secure(b,p,bg,ag,iou,distance,nucleus,strict=strict)
        assignment.to_csv(out/('alt_'+variant+'.csv'),index=False)
        log(name,variant,assignment.phase.value_counts().to_dict(),'anchors',len(assignment),
            'overlap',round(assignment.iou.median(),3),'area',round(p.loc[assignment.apical,'area_um2'].sum()/areas_total(cap),3))



def loadcap(path):
    with np.load(path) as z:
        return cc.Cap(**dict(z))


def borders(cap):
    """Triangle edges separating two labels, counted once."""
    twin = igl.triangle_triangle_adjacency(cap.faces)[0]
    if (twin<0).any():
        raise ValueError('Open surface')
    i,k = np.where((cap.patch[:,None]!=cap.patch[twin]) & (np.arange(len(twin))[:,None]<twin))
    a,b = cap.faces[i,k],cap.faces[i,(k+1)%3]
    return np.stack((cap.xyz[a],cap.xyz[b]),axis=1),np.stack((cap.patch[i],cap.patch[twin[i,k]]),axis=1)


def summarize(name,label,cap,b,assignment,*,write=True):
    """All scores use the same raw ridge detector and the same apical surface."""
    seg,pair = borders(cap)
    c = metrics(cap,seg,pair)
    bg = am.adjacency(b.index,network(ROOT/name/'basal')[-1])
    ag = am.adjacency(c.index,pair)
    c['sides'] = [len(ag[k]) for k in c.index]
    c['different'] = [len(ag[k]^bg[k]) for k in c.index]
    c['basal_area_um2'] = b.area_um2
    c['basal_sides'] = b.sides
    c['cell_id'] = b.cell_id
    c['phase'] = assignment.set_index('basal').phase
    c['target'] = assignment.set_index('basal').apical
    c['inferred'] = c.phase.isna()
    c['vacant'] = b.vacant
    c['artificial'] = b.artificial
    c['review'] = c.inferred | (c.q>5.05) | (c.area_um2<3.2) | ~c.sides.between(4,8)
    d = ap.Ridges(name,'apical')
    score = d.score(seg[(pair>=0).all(1)])
    total = areas_total(cap)
    row = dict(name=name,method=label,cells=len(c),targets=len(assignment),
               coverage_area=c.area_um2.sum()/total,anchor_area=c.loc[~c.inferred,'area_um2'].sum()/total,
               missing=len(b)-len(c),elongated=(c.q>5.05).sum(),severe=(c.q>7).sum(),
               small=(c.area_um2<3.2).sum(),changed=(c.different>0).sum(),median_q=c.q.median(),**score)
    if write:
        path = folder(name,label)
        c.to_csv(path/'cells.csv')
        np.savez(path/'caps.npz',xyz=cap.xyz,faces=cap.faces,patch=cap.patch)
        pd.DataFrame([row]).to_csv(path/'score.csv',index=False)
    log(name,label,len(c),len(assignment),'F',round(score['aligned'],4),'elongated',row['elongated'],
        'different',row['changed'],'area',round(row['coverage_area'],3))
    return row,c


def template(x,y,center,area):
    """Best rigid rotation from original to transported ring, with isotropic area scaling."""
    a = x-x.mean(0)
    u,_,v = np.linalg.svd(a.T@(y-y.mean(0)))
    if np.linalg.det(u@v)<0:
        u[:,-1] *= -1
    return center+area**.5*(a@(u@v))


def targets(name,b,seam,inner,links,key):
    """Build ordered contour and basal shape controls at common material positions."""
    stage = network(ROOT/name/key)
    seg,_,idx,owners = stage
    lookup = links.set_index('basal')
    result = []
    # Arc-length subsampling avoids weighting the many tiny pieces at triangle edges.
    for i,r in b.iterrows():
        ids = np.where((seam.owners==i).any(1))[0]
        along = seam.edges[ids]
        x = seam.basal[along]
        length = np.linalg.norm(x[:,1]-x[:,0],axis=1)
        ticks = length.sum()*(np.arange(24)+.5)/24
        at = np.searchsorted(np.cumsum(length),ticks)
        t = ((ticks-np.r_[0.,np.cumsum(length)][at])/length[at])[:,None]
        u,v = along[at].T
        x = seam.basal[u]*(1-t)+seam.basal[v]*t
        y = seam.apical[u]*(1-t)+seam.apical[v]*t
        ref = inner.directions(y,seam.apical_face[ids[at]])
        center = np.array([r.px,r.py,r.pz])
        if i in lookup.index:
            a = lookup.loc[i]
            pieces = seg[np.isin(idx,np.where((owners==a.apical).any(1))[0])]
            start,end = pieces.transpose(1,0,2)
            line = end-start
            delta = y[:,None]-start
            frac = (sm.dot(delta,line)/sm.dot(line,line).clip(1.e-12)).clip(0,1)
            near = start+frac[:,:,None]*line
            target = near[np.arange(len(y)),np.linalg.norm(near-y[:,None],axis=2).argmin(1)]
            phase = int(a.phase)
            w = (1.5+3.*a.iou)*min(25.,r.perimeter_um*.50)/len(t)
        else:
            phase = 5 if r.regularity>=.56 else 6
            target = template(x,y,center,r.projected_area/r.area_um2)
            w = (.17+.42*r.regularity)*min(25.,r.perimeter_um*.5)/len(t)
        result.append((ref,target,np.full(len(t),w),np.full(len(t),phase)))
    return tuple(np.concatenate(x) for x in zip(*result))


def fixed(name,key='regular',*,variant='fixed'):
    from organograph.segmentation.apical_registration import Registration,Warp
    root = ROOT/name
    outer,inner = atlas(name)
    source = network(root/'basal')
    b = pd.read_csv(root/'match/basal.csv',index_col=0)
    links = pd.read_csv(root/'match'/('alt_fixed.csv' if variant in ('calm','ridge') else 'fixed.csv'))
    seam = cc.trace(outer,inner,*source)
    ray,goal,weight,phase = targets(name,b,seam,inner,links,key)
    field = ap.Ridges(name,'apical')
    fitmap = Registration(outer,inner,*source[:2],field,network=source)
    scores = []
    label = variant
    path = folder(name,label)
    prior = cc.partition(inner,seam.apical,seam.edges,seam.apical_face,seam.owners)
    scores.append(summarize(name,'transport',prior,b,links,write=not (root/'transport/caps.npz').exists() or variant=='fixed')[0])
    for step in (1,2,3,4,5,6):
        # Earlier correspondences remain locked to the same targets in later rounds.
        active = phase<=step
        fitmap.targets = (ray[active],goal[active],weight[active])
        p = Warp(ridge=.80,paired=1.,smooth=.49,anchor=.071,pressure=.047,
                 tension=.44,onset=4.10,rate=.62,max_update=.32)
        if variant=='mobile':
            p = Warp(ridge=1.6,paired=1.,smooth=.49,anchor=.079,pressure=.012,
                     tension=.062,onset=4.8,rate=.46,max_update=.20)
        if variant=='ridge':
            p = Warp(ridge=2.5,paired=.85,smooth=.73,anchor=.25,pressure=.025,
                     tension=.17,onset=4.25,radius=.68,rate=.21,max_update=.10)
        if variant=='calm':
            p = Warp(ridge=1.6,paired=1.,smooth=.90,anchor=.25,pressure=.035,
                     tension=.19,onset=4.2,rate=.26,max_update=.13)
        if variant=='fixed':
            p = Warp(ridge=1.2,paired=1.,smooth=1.,anchor=.22,pressure=.035,
                     tension=.31,onset=4.05,rate=.37,max_update=.20)
        for u,record in fitmap.run(p,1 if variant in ('fixed','calm','ridge') else 3):
            pass
        fitmap.initial = u.copy()
        updated = sm.Sheet(inner.xyz,inner.faces,u)
        seam = cc.trace(outer,updated,*source)
        cap = cc.partition(updated,seam.apical,seam.edges,seam.apical_face,seam.owners)
        np.savez(path/f'phase_{step}.npz',apical=u)
        row,c = summarize(name,label if step==6 else f'phase_{step}',cap,b,
                          links[links.phase<=step],write=step==6)
        if row['changed'] or row['missing']:
            raise ValueError('Lost basal contacts')
        scores.append(row)
    pd.DataFrame(scores).to_csv(path/'phases.csv',index=False)
    p = pd.read_csv(root/key/'quality.csv',index_col=0)
    matrix = overlap(cap,loadcap(root/key/'caps.npz'),b,p)
    c['target_iou'] = [matrix[b.index.get_loc(i),p.index.get_loc(k)] if k>=0 else np.nan
                       for i,k in c.target.items()]
    c['review'] |= c.target_iou.lt(.45)
    c.to_csv(path/'cells.csv')


def reserve(name,key,links):
    """Retriangulate only at secured boundaries. Release all untrusted sides."""
    sheet = geometry(name,'apical')
    seg,face,edge,pair = network(ROOT/name/key)
    lut = dict(zip(links.apical,links.basal))
    pair = np.array([[lut.get(a,-1),lut.get(b,-1)] for a,b in pair])
    keep = (pair[edge]>=0).any(1)
    first,idx = cc._nodes(seg[keep].reshape(-1,3))
    return cc.partition(sheet,seg[keep].reshape(-1,3)[first],idx.reshape(-1,2),face[keep],
                        pair[edge[keep]],allow_gaps=True)


def holes(cap):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    twin = igl.triangle_triangle_adjacency(cap.faces)[0]
    rows = np.flatnonzero(cap.patch<0)
    if not len(rows):
        return []
    e = twin[rows].ravel()
    take = cap.patch[e]<0
    graph = coo_matrix((np.ones(take.sum()),(rows.repeat(3)[take],e[take])),
                       shape=(len(cap.faces),)*2).tocsr()
    count,label = connected_components(graph[rows][:,rows],directed=False)
    return [rows[label==k] for k in range(count)]


def positions(name,cap,b,links,prior):
    """Reserve seed cores in order of basal regularity inside the remaining area."""
    groups = holes(cap)
    centers = cap.xyz[cap.faces].mean(1)
    weights = sm.face_area(cap.xyz,cap.faces)
    near = lambda x: prior.patch[igl.point_mesh_squared_distance(x,prior.xyz,prior.faces)[1]]
    previous = near(centers)
    previous_v = near(cap.xyz)
    with np.load(ROOT/name/'signal.npz') as z,np.load(data.io.field_dir(name,'apical')/'level2.npz') as g:
        signal = np.nan_to_num(z['focused'][cKDTree(g['xyz']).query(cap.xyz)[1]],nan=.4)
    blank = b.drop(links.basal)
    groups_at = np.full(len(cap.faces),-1)
    for k,idx in enumerate(groups):
        groups_at[idx] = k
    size = np.array([weights[t].sum() for t in groups])
    remaining = np.maximum(0,(size/3.2).astype(int))
    candidates = []
    for r in blank.itertuples():
        ids = np.where((previous==r.Index)&(groups_at>=0))[0]
        area = np.bincount(groups_at[ids],weights=weights[ids],minlength=len(groups))
        for g in np.where((area>=.12)&(remaining>0))[0]:
            candidates.append((r.Index,g,area[g],area[g]/r.projected_area))
    matches = {}
    regular = blank.regularity.to_dict()
    # Reserve the strongest feasible basal templates before admitting weaker shapes.
    for min_reg in [.67,.43,0.]:
        for c,g,overlap,fraction in sorted(candidates,key=lambda x:-(regular[x[0]]+.6*x[3])):
            if c in matches or regular[c]<min_reg or remaining[g]<=0:
                continue
            if fraction<.06 and overlap<1.:
                continue
            matches[c] = (g,overlap)
            remaining[g] -= 1
    # A reliable independently fitted patch may cover a basal template almost
    # entirely. Look for an adjacent free core only within a local radius.
    vertices = [np.unique(cap.faces[ids]) for ids in groups]
    free = np.flatnonzero(groups_at>=0)
    columns = ['basal','component','vertex','regularity','overlap_um2','seed_shift_um','phase']
    if not len(free):
        return groups,pd.DataFrame(columns=columns),previous_v,signal
    tree = cKDTree(centers[free])
    for c,r in blank.sort_values('regularity',ascending=False).iterrows():
        if c in matches:
            continue
        pos = np.array([r.px,r.py,r.pz])
        dist,idx = tree.query(pos,k=min(80,len(free)))
        for d,i in zip(np.atleast_1d(dist),np.atleast_1d(idx)):
            g = groups_at[free[i]]
            if d<min(2.4,.62*np.sqrt(r.projected_area)) and remaining[g]>0:
                matches[c] = (g,0.)
                remaining[g] -= 1
                break
    rows = []
    for g,v in enumerate(vertices):
        selected = [c for c,(k,_) in matches.items() if k==g]
        if not selected:
            continue
        xyz = cap.xyz[v]
        clearance = np.full(len(v),np.inf)
        for c in sorted(selected,key=lambda k:(-regular[k],k)):
            r = blank.loc[c]
            pos = np.array([r.px,r.py,r.pz])
            mark = np.array([r.nx,r.ny,r.nz])
            d = np.linalg.norm(xyz-pos,axis=1)
            dist = d.copy()
            if np.isfinite(mark).all() and np.linalg.norm(mark-pos)<3.:
                dist = .69*d+.31*np.linalg.norm(xyz-mark,axis=1)
            radius = np.sqrt(r.projected_area/np.pi).clip(.95,3.8)
            merit = (dist/radius+.45*signal[v]-.54*(previous_v[v]==c)
                     +1.45*np.maximum(0,1.3-clearance/radius))
            merit[(clearance<.75)|((previous_v[v]!=c)&(d>1.65*radius))] = np.inf
            if not np.isfinite(merit).any():
                continue
            j = merit.argmin()
            clearance = np.minimum(clearance,np.linalg.norm(xyz-xyz[j],axis=1))
            rows.append(dict(basal=c,component=g,vertex=v[j],regularity=regular[c],overlap_um2=matches[c][1],
                             seed_shift_um=d[j],phase=5 if regular[c]>=.67 else (6 if regular[c]>=.43 else 7)))
    return groups,pd.DataFrame(rows,columns=columns),previous_v,signal


def complete(name,key='regular',*,blend=.45,label='guided',balance=4,center=False):
    root = ROOT/name
    b = pd.read_csv(root/'match/basal.csv',index_col=0)
    preview = label=='flexible'
    link_file = label+'.csv' if label in ('tracked','adaptive','exhaustive') else ('flexible.csv' if preview else 'alt_flexible.csv')
    links = pd.read_csv(root/'match'/link_file)
    measured = pd.read_csv(root/key/'quality.csv',index_col=0)
    # An unmatched but well-supported contour stays intact. The temporary
    # indices are geometry keys only and never enter the nucleus table.
    extra = measured.index[(measured.reason=='fitted') & ~measured.index.isin(links.apical)]
    keep = links[['basal','apical']].copy()
    if not preview:
        keep = pd.concat([keep,pd.DataFrame(dict(apical=extra,basal=extra+b.index.max()+1))])
    cap = reserve(name,key,keep)
    np.testing.assert_allclose(areas(cap)[keep.basal],measured.loc[keep.apical,'area_um2'],rtol=1.e-7)
    prior = loadcap(root/'transport/caps.npz')
    groups,candidates,guide,signal = positions(name,cap,b,links,prior)
    if label=='exhaustive':
        candidates['phase'] += 1
    path = folder(name,label)
    keep.assign(resolved=keep.basal.isin(b.index)).to_csv(path/'locked.csv',index=False)
    candidates.sort_values(['phase','regularity'],ascending=[True,False]).to_csv(path/'seeds.csv',index=False)
    np.savez(path/'locked.npz',xyz=cap.xyz,faces=cap.faces,patch=cap.patch)
    outer,inner = atlas(name)
    seam = cc.trace(outer,inner,*network(root/'basal'))
    parts = []
    for g,d in candidates.groupby('component'):
        ids = d.basal.to_numpy()
        if len(ids)==1:
            parts.append((groups[g],np.full((len(groups[g]),3),ids[0]),{}))
            continue
        shapes = []
        for i in ids:
            j = np.unique(seam.edges[(seam.owners==i).any(1)])
            x,y = seam.basal[j],seam.apical[j]
            ring = template(x,y,0.,b.at[i,'projected_area']/b.at[i,'area_um2'])
            shapes.append(ring)
        tri = cap.faces[groups[g]]
        owner,cross = am.surface_partition(cap.xyz,tri,ids,d.vertex.to_numpy(),shapes,guide,signal,blend=blend,balance=balance,center=center)
        parts.append((groups[g],owner,cross))
    filled = am.split_faces(cap,parts)
    np.testing.assert_allclose(areas_total(filled),areas_total(cap),rtol=1.e-9)
    np.testing.assert_allclose(areas(filled)[keep.basal],areas(cap)[keep.basal],rtol=1.e-9)
    orphan = filled.patch>b.index.max()
    np.savez(path/'observed_only.npz',face=np.flatnonzero(orphan),apical=filled.patch[orphan]-b.index.max()-1)
    filled.patch[orphan] = -1
    row,c = summarize(name,label,filled,b,links)
    c.loc[c.inferred,'phase'] = candidates.set_index('basal').phase
    c.to_csv(path/'cells.csv')
    b.loc[~b.index.isin(c.index)].to_csv(path/'unresolved.csv')
    log(name,'holes',len(groups),'with seeds',candidates.component.nunique(),'guides',len(candidates))


def audit(name,variant):
    """Check continuous area conservation, contact incidence and connected components."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    root = ROOT/name
    path = root/variant
    cap = loadcap(path/'caps.npz')
    sheet = geometry(name,'apical')
    p = pd.read_csv(path/'cells.csv',index_col=0)
    links = pd.read_csv(root/'match'/('alt_fixed.csv' if variant in ('calm','ridge') else 'alt_flexible.csv'))
    if variant in ('tracked','adaptive','exhaustive'):
        links = pd.read_csv(root/'match'/(variant+'.csv'))
    if variant in ('transport','fixed'):
        links = pd.read_csv(root/'match/fixed.csv')
    twin = igl.triangle_triangle_adjacency(cap.faces)[0]
    weight = sm.face_area(cap.xyz,cap.faces)
    assert (twin>=0).all() and (weight>0).all() and p.index.is_unique
    np.testing.assert_allclose(weight.sum(),sm.face_area(sheet.xyz,sheet.faces).sum(),rtol=1.e-9)
    np.testing.assert_allclose(areas(cap)[p.index],p.area_um2,rtol=1.e-9)
    i,k = np.where(cap.patch[twin]==cap.patch[:,None])
    adj = coo_matrix((np.ones(len(i)),(i,twin[i,k])),shape=(len(twin),)*2)
    _,component = connected_components(adj,directed=False)
    split = pd.DataFrame(dict(owner=cap.patch,component=component)).groupby('owner').component.nunique()
    p['components'] = split.loc[p.index]
    # Check topology of each filled region independently, including enclosed holes.
    vertex = np.unique(np.column_stack((cap.patch.repeat(3),cap.faces.ravel())),axis=0)
    count = lambda x: np.bincount(x[x>=0],minlength=max(p.index)+1)[p.index]
    p['euler'] = count(vertex[:,0])-2*count(cap.patch)+count(cap.patch[i])//2
    p['review'] |= (p.euler!=1)|(p.components!=1)
    p['match_iou'] = links.set_index('basal').iou
    p['match_conflicts'] = links.set_index('basal').conflicts
    p['review'] |= p.match_iou.lt(.25) | p.vacant | p.artificial
    if variant=='exhaustive':
        p['provisional'] = p.phase.eq(5)
        p['review'] |= p.provisional
    if variant in ('adaptive','exhaustive'):
        original = pd.read_csv(root/'match/alt_flexible.csv').set_index('basal').apical
        alternate = pd.read_csv(root/'match/tracked.csv').set_index('basal').apical
        p['identity_sensitive'] = ~p.inferred & (
            p.target.ne(original.reindex(p.index))|p.target.ne(alternate.reindex(p.index)))
        p['center_distance_um'] = links.set_index('basal').distance_um
        p['review'] |= p.identity_sensitive | p.center_distance_um.gt(5.) | p.match_conflicts.ge(3)
    p.to_csv(path/'cells.csv')
    if variant in ('relaxed','tracked','adaptive','exhaustive'):
        with np.load(path/'observed_only.npz') as z:
            orphan = z['face']
            cap.patch[orphan] = -2-z['apical']
        locked = pd.read_csv(path/'locked.csv')
        q = pd.read_csv(root/'regular/quality.csv',index_col=0)
        assert set(locked.apical)==set(q.index[q.reason=='fitted'])
        assert locked.basal.is_unique and locked.apical.is_unique
        for r in locked.itertuples():
            j = r.basal if r.resolved else -2-r.apical
            np.testing.assert_allclose(weight[cap.patch==j].sum(),q.at[r.apical,'area_um2'],rtol=1.e-8)
    seg,owners = borders(cap)
    dist,face,_ = igl.point_mesh_squared_distance(seg.mean(1),sheet.xyz,sheet.faces)
    if dist.max()>1.e-8:
        raise ValueError('Off-surface segment')
    np.savez(path/'display.npz',segments=seg,owners=owners,segment_faces=face)
    full = ap.Ridges(name,'apical').score(seg)
    row = dict(name=name,method=variant,assigned=len(p),inferred=p.inferred.sum(),
               direct=(~p.inferred).sum(),unreliable=p.review.sum(),small=(p.area_um2<3.2).sum(),
               extreme=(p.q>5.05).sum(),severe=(p.q>7).sum(),changed=(p.different>0).sum(),
               disconnected=(p.components!=1).sum(),non_disk=(p.euler!=1).sum(),
               direct_area=p.loc[~p.inferred,'area_um2'].sum()/weight.sum(),
               guided_area=p.loc[p.inferred,'area_um2'].sum()/weight.sum(),
               unpaired_area=weight[cap.patch<-1].sum()/weight.sum(),
               blank_area=weight[cap.patch==-1].sum()/weight.sum(),**full)
    pd.DataFrame([row]).to_csv(path/'review.csv',index=False)
    log(name,variant,'disconnected',row['disconnected'],'non-disk',row['non_disk'],'F',row['aligned'])


def report(name):
    for variant in ['transport','ridge','adaptive']:
        audit(name,variant)
    dst = ROOT/name/'match'
    t = pd.read_csv(ROOT/name/'regular/quality.csv',index_col=0)
    for k in ('fixed','flexible'):
        a = pd.read_csv(dst/('adaptive.csv' if k=='flexible' else 'alt_fixed.csv')).set_index('apical')
        t[k+'_basal'] = a.basal
        t[k+'_phase'] = a.phase
        t[k+'_status'] = np.where(t.reason!='fitted',t.reason,np.where(t.index.isin(a.index),'paired','conflict'))
    t.to_csv(dst/'apical.csv')


def tracked(name,adaptive=False):
    """Test explicit containment of the tracked nucleus against the centroid-only control."""
    root = ROOT/name
    path = root/'match'
    b = pd.read_csv(path/'basal.csv',index_col=0)
    a = pd.read_csv(root/'regular/quality.csv',index_col=0)
    cap = loadcap(root/'regular/caps.npz')
    x = b[['nx','ny','nz']].to_numpy()
    valid = np.isfinite(x).all(1)
    d,idx,_ = igl.point_mesh_squared_distance(x[valid],cap.xyz,cap.faces)
    assert d.max()<1.e-9
    home = np.full(len(b),-1)
    home[valid] = cap.patch[idx]
    inside = home[:,None]==a.index.to_numpy()
    active = pd.read_csv(root/'basal/nuclei.csv').set_index('assigned_patch')
    usable = active.reindex(b.index).second_layer_flag.eq(False).to_numpy()
    bg = am.adjacency(b.index,network(root/'basal')[-1])
    ag = am.adjacency(a.index,network(root/'regular')[-1])
    label = 'adaptive' if adaptive else 'tracked'
    if adaptive:
        usable &= b.mapped_q.gt(5.5).to_numpy()
    with np.load(path/'scores.npz') as z:
        matches = am.secure(b,a,bg,ag,z['iou'],z['distance'],z['nuclear'],strict=False,
                            inside=inside & usable[:,None],adaptive=adaptive)
    matches['contains_track'] = home[b.index.get_indexer(matches.basal)]==matches.apical
    matches.to_csv(path/(label+'.csv'),index=False)
    log(name,'tracks',len(matches),matches.contains_track.sum(),matches.conflicts.sum(),
        matches.iou.median(),(matches.iou<.1).sum())
    complete(name,blend=.5,balance=4,center=True,label=label)
    audit(name,label)


def exhaustive(name):
    """Complete the flexible assignment with provisional IDs before growing guides."""
    path = ROOT/name/'match'
    b = pd.read_csv(path/'basal.csv',index_col=0)
    a = pd.read_csv(ROOT/name/'regular/quality.csv',index_col=0)
    locked = pd.read_csv(path/'adaptive.csv')
    with np.load(path/'scores.npz') as z:
        np.testing.assert_array_equal(b.index,z['basal'])
        np.testing.assert_array_equal(a.index,z['apical'])
        links = am.pair_remaining(b,a,locked,z['iou'],z['distance'],z['nuclear'])
    links.to_csv(path/'exhaustive.csv',index=False)
    complete(name,blend=.5,balance=4,center=True,label='exhaustive')
    audit(name,'exhaustive')


def run(name,*,controls=False):
    """Rebuild the study from the archived signals and notebook 43 basal inputs."""
    fit.fit_all(name)
    basal(name)
    assess(name,'checked')
    match(name)
    fixed(name,variant='fixed')
    fixed(name,variant='ridge')
    complete(name,blend=.5,balance=4,center=True,label='relaxed')
    tracked(name)
    tracked(name,adaptive=True)
    exhaustive(name)
    if controls:
        for variant in ('mobile','stiff','calm'):
            fixed(name,variant=variant)
        for label,blend,balance in [('radial',0.,0),('shape',.65,0),('light',.32,2),
                                    ('guided',.45,4),('flexible',.45,0)]:
            complete(name,blend=blend,label=label,balance=balance)
        audit(name,'calm')
    report(name)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',nargs='+',choices=ap.NAMES)
    parser.add_argument('--controls',action='store_true')
    args = parser.parse_args()
    for item in args.name:
        run(item,controls=args.controls)
