"""Follow potential separators in the measured volume. All distances in µm."""
from itertools import combinations
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

from ..projection import lateral
from ..projection.lateral import unit, dot
from ..projection.membrane_tracking import _basis
from . import volume_conflicts as volume_fit


def _sample(vol, xyz):
    zyx = ((xyz-vol['origin_xyz'])/vol['spacing_zyx'][::-1])[..., ::-1]
    coords = np.moveaxis(zyx, -1, 0)
    a = map_coordinates(vol['image'], coords, order=1, output=np.float32, cval=np.nan)
    mask = map_coordinates(vol['labels'], coords, order=0, cval=0) == vol['label_id']
    return np.where(mask, a, np.nan)


def _paths(start, direction, target, vol, field, grid, sign, *, step=.75, steps=48):
    """Integrate until the first approach to this surface. Parallel transport a transverse axis."""
    pos, axis, normal = [], [], []
    x, n = start, direction
    d = unit(lateral.sample(field, x, vol, grid))
    live = np.linalg.norm(d, axis=1) > .5
    for _ in range(steps):
        n = unit(n-dot(n,d)[:,None]*d)
        pos.append(x)
        normal.append(n)
        axis.append(d)
        arrived = target.query(x)[0] < 1.
        live &= ~arrived
        if not live.any():
            break
        y = x+sign*step*d
        new = unit(lateral.sample(field,y,vol,grid))
        # Do not continue through the lumen to a different fold.
        live &= (dot(d,new)>.35) & lateral.tissue(vol,y)
        d = np.where(live[:,None],unit(.3*d+.7*new),d)
        x = np.where(live[:,None],y,x)
    x,d,n = [np.stack(a,1) for a in (pos,axis,normal)]
    length = (np.linalg.norm(np.diff(x,axis=1),axis=2)>.1).sum(1)
    return x,d,n,length


def _route(rise, length, spacing=.4):
    """A continuous transverse displacement, pinned at the inter-nuclear plane."""
    batch,steps,width = rise.shape
    u = np.arange(width)-width//2
    penalty = .085*(u[:,None]-u)**2
    penalty[np.abs(u[:,None]-u)>2] = np.inf
    score = np.where(u==0,0.,-np.inf)[None,:].repeat(batch,0)
    parents = np.zeros_like(rise,dtype=int)
    for k in range(1,steps):
        choices = score[:,:,None]-penalty
        prev = choices.argmax(1)
        trial = choices.max(1)+np.clip(rise[:,k],-.15,.6)-.008*u**2
        live = (k<=length)[:,None]
        score = np.where(live,trial,score)
        parents[:,k] = np.where(live,prev,np.arange(width))
    winner = score.argmax(1)
    path = [winner]
    for k in range(steps-1,0,-1):
        winner = parents[np.arange(batch),k,winner]
        path.append(winner)
    index = np.stack(path[::-1],1)
    return u[index]*spacing,index


def follow(start, normal, rec, vol, field, grid, sign, trim=0.):
    """Trace a ribbon. Test five parallel rays against both flanks of the local Bcat ridge."""
    surface = cKDTree(rec['sample_xyz'])
    x,d,n,length = _paths(start,normal,surface,vol,field,grid,sign)
    tangent = unit(np.cross(d,n))
    b,k = x.shape[:2]
    off = np.arange(-8,9)*.4
    xyz = (x[:,:,None,None]+np.linspace(-1.6,1.6,5)[None,None,:,None,None]*tangent[:,:,None,None]
           +off[None,None,None,:,None]*n[:,:,None,None])
    a = _sample(vol,xyz)
    flank = np.maximum(a[...,6:],a[...,:-6])
    rise = np.nan_to_num((a[...,3:-3]-flank)/np.maximum(flank,450.),nan=-.15)
    shift,index = _route(np.median(rise,axis=2),length)
    trail = x+shift[...,None]*n
    values = np.take_along_axis(rise,index[:,:,None,None],axis=3)[...,0]
    strength = np.median(values,axis=2)
    depth = np.arange(k)[None,:]
    valid = depth<=length[:,None]
    windows = valid & ((length[:,None]-depth)*.75>=1.+trim)
    hit = (strength>.10) & windows
    coverage = hit.sum(1)/windows.sum(1).clip(1)
    # A missing stretch is more serious than isolated missing voxels.
    gaps = np.zeros(b,int)
    longest = gaps.copy()
    for j in range(k):
        gaps = np.where(windows[:,j]&~hit[:,j],gaps+1,0)
        longest = np.maximum(gaps,longest)
    idx = np.arange(b),length
    residual,vid = surface.query(trail[idx])
    end = rec['sample_xyz'][vid]
    reached = (residual<2.4)&(windows.sum(1)>=3)
    # At the outer surface inspect the membrane just inside the basal coat.
    band = windows & ((length[:,None]-depth)*.75<=4.+trim)
    tail = (band&hit).sum(1)/band.sum(1).clip(1)
    score = np.sqrt(coverage*tail)*np.exp(-.18*np.maximum(0,longest-2))*reached
    segments = rec['segments']
    nearby = cKDTree(segments.mean(1)).query(end,k=min(16,len(segments)))[1]
    lines = segments[nearby]
    vec = lines[:,:,1]-lines[:,:,0]
    off = end[:,None]-lines[:,:,0]
    along = dot(off,vec)/dot(vec,vec).clip(1.e-9)
    dist = np.linalg.norm(off-vec*along.clip(0,1)[...,None],axis=-1)
    orient = abs(dot(unit(vec),tangent[idx][:,None]))
    best = np.argmin(dist+1.25*(1.-orient),axis=1)
    take = np.arange(b),best
    edge = rec['segment_edge'][nearby[take]]
    matched = (dist[take]<1.25)&(orient[take]>.72)&reached
    status = np.select([~reached,(score<.22),matched],
                       ['Incomplete','Weak or interrupted','Existing edge'],default='Interior')
    data = dict(score=score,coverage=coverage,gap_um=.75*longest,tail=tail,
                reach=reached,status=status,edge=edge,edge_um=dist[take],alignment=orient[take],
                length_um=.75*length,**{a:end[:,i] for i,a in enumerate('xyz')},
                **{'t'+a:tangent[idx][:,i] for i,a in enumerate('xyz')})
    return pd.DataFrame(data),dict(path=np.where(valid[...,None],trail,np.nan),
                                   rise=np.where(valid,strength,np.nan),
                                   tangent=np.where(valid[...,None],tangent,np.nan))


def candidates(rec):
    t = rec['basal']['nuclei']
    cases = {tuple(sorted((int(r.first),int(r.second)))):int(r.patch)
             for r in rec['basal']['sheets'].itertuples()}
    for c,group in t[t.valid].groupby('containing_patch'):
        for i,j in combinations(group.index,2):
            cases[i,j] = c
    for r in rec['apical']['pairs'].query('candidate').itertuples():
        cases.setdefault(tuple(sorted((r.outer,r.inner))),-1)
    return pd.DataFrame([(i,j,c) for (i,j),c in sorted(cases.items())],columns=['i','j','patch'])


def trace(rec,vol,field,grid,cases,*,delta=(0.,0.,0.),trim=0.):
    """Compare a transverse partition with a continuous lateral sheet for each pair."""
    xyz = rec['apical']['nuclei_xyz']+np.asarray(delta)
    i,j = cases.i.to_numpy(),cases.j.to_numpy()
    a,b = xyz[i],xyz[j]
    axis = lateral.sample(field,.5*(a+b),vol,grid)
    tab = volume_fit.sheet_test(vol,a,b,axis,volume_fit.Review())
    axis = unit(axis)
    axis *= np.where(dot(axis,b-a)<0,-1.,1.)[:,None]
    normal = unit(b-a-dot(b-a,axis)[:,None]*axis)
    start = a+tab.lateral_position.to_numpy()[:,None]*(b-a)
    arrays = {}
    pieces = [cases.reset_index(drop=True),tab]
    for side,sign in [('basal',-1),('apical',1)]:
        df,lines = follow(start,normal,rec[side],vol,field,grid,sign,trim)
        pieces.append(df.add_prefix(side+'_'))
        arrays.update({side+'_'+key:x for key,x in lines.items()})
    out = pd.concat(pieces,axis=1)
    out['lateral_strength'] = (out.lateral_score.clip(0,1)*(.35+.65*np.sqrt(
        out.basal_score*out.apical_score))*(1.-.6*out.alignment**3))
    out['stack_strength'] = out.stack_score.clip(0,1)*out.alignment
    out['separation'] = out.lateral_strength-out.stack_strength
    out['verdict'] = np.select([
        (out.separation>.10)&(out.basal_score>=.22)&(out.apical_score>=.18)&(out.alignment<.83),
        (out.separation<-.10)&(out.alignment>.77)&(out.stack_fraction>=.55)],
        ['Continuous lateral','Transverse'],default='Uncertain')
    for col,ix in [('first_id',i),('second_id',j)]:
        out[col] = rec['basal']['nuclei'].cell_id.to_numpy()[ix]
    return out,arrays


def match(pairs, evidence):
    """Maximum total evidence over disjoint links. Unmatched has score zero."""
    p = pairs.copy()
    p['prior_best'],p['prior_likely'] = p.best,p.likely
    p['best'] = p['likely'] = False
    p['weight'] = np.nan
    p['competition'] = np.nan
    p['verdict'] = 'Outside candidate set'
    graph = nx.Graph()
    lookup = {(r.i,r.j):r for r in evidence.itertuples()}
    for k,row in p[p.candidate&~p.reopened].iterrows():
        a,b = sorted((int(row.outer),int(row.inner)))
        r = lookup[a,b]
        w = (row.score-.60+.4*row.sheet+1.6*r.stack_strength
             -1.5*r.lateral_strength-.5*(r.verdict=='Continuous lateral'))
        p.loc[k,['weight','verdict']] = [w,r.verdict]
        if w>0:
            graph.add_edge(a,b,weight=w,index=k)
    for a,b in nx.max_weight_matching(graph):
        k = graph[a][b]['index']
        other = [e['weight'] for u in (a,b) for v,e in graph[u].items() if v not in (a,b)]
        lead = p.at[k,'weight']-max(other,default=0.)
        p.at[k,'best'] = True
        p.at[k,'competition'] = lead
        # A likely stack needs a visible transverse separator and an unambiguous partner.
        p.at[k,'likely'] = (lead>=.20 and p.at[k,'verdict']=='Transverse'
                            and (p.at[k,'sheet'] or lookup[tuple(sorted((a,b)))].stack_strength>.4))
    return p


def local_scale(review,rec,vol,field,grid):
    """Estimate area conditional on tissue geometry, excluding each target from its own fit."""
    net = review.net
    ids = np.array(sorted(net.cells))
    surf = net.geometry.surface
    centers = np.array([np.mean([net.xyz[j] for j in net.cells[c]],0) for c in ids])
    normals = np.array([net.cell_normals[c] for c in ids])
    basis = _basis(normals)
    tree = cKDTree(surf.v)
    # Fit a quadratic in a tangent frame, rejecting samples across folds.
    h,k = np.zeros((2,len(ids)))
    for i,neighbors in enumerate(tree.query_ball_point(centers,10.)):
        disp = surf.v[neighbors]-centers[i]
        x,y = (disp@basis[i].T).T
        z = disp@normals[i]
        ok = abs(z)<4.
        M = np.column_stack((x*x/2,x*y,y*y/2,x,y,np.ones(len(x))))
        a,b,c,u,w,_ = np.linalg.lstsq(M[ok],z[ok],rcond=None)[0]
        den = 1+u*u+w*w
        h[i] = -((1+w*w)*a-2*u*w*b+(1+u*u)*c)/(2*den**1.5)
        k[i] = (a*c-b*b)/den**2
    # Propagate four surrounding columns to a common depth to measure area change.
    start = centers[:,None]+np.stack([np.zeros_like(normals),basis[:,0],-basis[:,0],basis[:,1],-basis[:,1]],1)*2.
    start = surf.v[tree.query(start)[1]]-1.25*normals[:,None]
    target = cKDTree(rec['apical']['sample_xyz'])
    paths,_,_,length = _paths(start.reshape(-1,3),basis[:,0].repeat(5,axis=0),target,
                              vol,field,grid,1)
    length = length.reshape(-1,5)
    paths = paths.reshape(len(ids),5,-1,3)
    endpoint = paths[np.arange(len(ids)),0,length[:,0]]
    valid = (target.query(endpoint)[0]<2.)&(length[:,0]>5)
    thickness = np.where(valid,1.25+length[:,0]*.75+target.query(endpoint)[0],np.nan)
    at = (length[:,0]*.55).astype(int)
    def cross(a):
        return np.cross(a[:,1]-a[:,2],a[:,3]-a[:,4])
    start_cross = cross(start)
    start_size = np.linalg.norm(start_cross,axis=1)
    mid = paths[np.arange(len(ids)),:,at]
    expansion = dot(cross(mid),unit(start_cross))/start_size.clip(1.)
    usable = valid&(length.min(1)>=at)&(start_size>5.)&(expansion>.12)&(expansion<4.)
    expansion = np.where(usable,expansion,np.nan)
    shapes = [net.cell_shape(i) for i in ids]
    area = np.array([a['area'] for a in shapes])
    features = np.column_stack((h,k,thickness,np.log(expansion)))
    features = np.nan_to_num(features-np.nanmedian(features,0))
    scale = np.maximum(1.48*np.median(abs(features),0),[.012,.0006,2.,.20])
    z = (features/scale).clip(-3,3)
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    graph.add_edges_from(net.edges().values())
    single = {c for c,n in zip(*np.unique(review.owner,return_counts=True)) if n==1}
    single -= set(review.owner[review.flags|~review.t.valid.to_numpy()|(review.assigned<0)])
    good = np.array([i in single and 5<=len(net.cells[i])<=7 and a['shape_index']<4.2
                     for i,a in zip(ids,shapes)])
    # Same donor pool for both estimates. Cap the correction on novel geometries.
    reference,expected = [],[]
    for i,c in enumerate(ids):
        steps = nx.single_source_shortest_path_length(graph,c,cutoff=4)
        hop = np.array([steps.get(j,10) for j in ids])
        local = good&(hop>0)&(hop<=4)
        donors = local if local.sum()>=6 else good&(hop>0)
        if not donors.any():
            reference.append(net.area_targets[c])
            expected.append(net.area_targets[c])
            continue
        base = np.median(area[donors])
        dist2 = ((z[donors]-z[i])**2).sum(1)
        w = np.exp(-dist2/6.-.55*hop[donors])
        prediction = np.exp(np.average(np.log(np.clip(area[donors],base*.45,base*2.2)),weights=w))
        reference.append(base)
        expected.append(np.clip(prediction,.73*base,1.28*base))
    return pd.DataFrame(dict(patch=ids,area=area,mean_curvature=h,gaussian_curvature=k,
                             thickness_um=thickness,expansion=expansion,donor=good,
                             reference=reference,expected=expected,
                             old_target=[review.targets.get(c,net.area_targets[c]) for c in ids]))


def controls(rec, count=40):
    """Well-supported, single-occupant neighbors for a blinded endpoint check."""
    t,b = rec['basal']['nuclei'],rec['basal']
    ids = {int(c):int(group.index[0]) for c,group in t[t.valid].groupby('containing_patch')
           if len(group)==1 and group.assigned_patch.iloc[0]==c and not group.second_layer_flag.iloc[0]}
    records = []
    for edge in b['edges'].itertuples():
        if edge.support<.8 or edge.surface_length_um<3. or {edge.cell_a,edge.cell_b}-ids.keys():
            continue
        i,j = sorted([ids[edge.cell_a],ids[edge.cell_b]])
        if np.linalg.norm(t.loc[i,list('xyz')].to_numpy(float)-t.loc[j,list('xyz')].to_numpy(float))<12.:
            records.append((i,j,-2,int(edge.edge_id)))
    table = pd.DataFrame(records,columns=['i','j','patch','control_edge'])
    return table.sample(min(len(table),count),random_state=42).reset_index(drop=True)


def shifted_fields(rec,vol,field,grid):
    """Perturb the optimized projection by the measured change around 3–5 µm."""
    b = rec['basal']
    x = b['sample_xyz'].copy()
    guide = -b['normals']
    bands = []
    for k in range(1,12):
        d = unit(lateral.sample(field,x,vol,grid))
        guide = np.where((dot(guide,d)>.3)[:,None],unit(.3*guide+.7*d),guide)
        x += .5*guide
        if k>=5:
            bands.append(_sample(vol,x))
    a = np.array(bands)
    center = a[1:-1].mean(0)
    # The same scale for both shifts. No change where a band leaves the image.
    near = cKDTree(b['sample_xyz']).query(b['sample_xyz'],k=48)[1]
    scale = np.maximum(450.,np.std(np.nan_to_num(center)[near],axis=1)*2.)
    return np.stack([np.nan_to_num((v.mean(0)-center)/scale).clip(-.5,.5)
                     for v in (a[:-2],a[2:])])


# One change at a time, keeping the remaining input settings fixed.
TESTS = {'reference':((0.,0.,0.),0.,1.),
         'shallower':((0.,0.,0.),-.5,1.), 'deeper':((0.,0.,0.),.5,1.),
         'shift +':((.35,.35,.20),0.,1.), 'shift -':((-.35,-.35,-.20),0.,1.),
         'softer':((0.,0.,0.),0.,.85), 'stiffer':((0.,0.,0.),0.,1.15)}


def measure(review,rec,vol,field,grid):
    cases = candidates(rec)
    control = controls(rec)
    cases = pd.concat([cases,control],ignore_index=True)
    cases['control_edge'] = cases.control_edge.fillna(-1).astype(int)
    tables,links = [],[]
    for key,(delta,trim,weight) in TESTS.items():
        if weight!=1.:
            continue
        df,lines = trace(rec,vol,field,grid,cases,delta=delta,trim=trim)
        if key=='reference':
            paths = lines
        tables.append(df.assign(test=key))
        links.append(match(review.pairs,df).assign(test=key))
    return (pd.concat(tables,ignore_index=True),pd.concat(links,ignore_index=True),
            local_scale(review,rec,vol,field,grid),dict(paths,shifts=shifted_fields(rec,vol,field,grid)))

