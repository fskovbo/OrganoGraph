"""Trace lateral membranes from actual basal junctions towards the lumen.

Only the source side and the tissue direction field enter trajectory fitting.
The other side is unlabelled until endpoint evaluation.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import lateral
from .lateral import unit, dot
from ..segmentation import tissue_walls as walls


@dataclass(frozen=True)
class Tracking:
    window: int = 5
    spring: float = .008
    tension: float = .085
    turn: float = 0.
    gain: float = 0.


def midpoint(curve):
    """Arc midpoint and robust chord direction."""
    seg = curve[:,1]-curve[:,0]
    length = np.linalg.norm(seg,axis=1)
    arc = np.cumsum(length)
    i = np.searchsorted(arc,arc[-1]/2)
    return curve[i,1]-(arc[i]-arc[-1]/2)*unit(seg[i]), unit(curve[-1,1]-curve[0,0])


def pairs(record, curvature, count=120, seed=76):
    """Challenge set with shared sides at both ends. Include weakly supported pairs."""
    b,a = record['basal'],record['apical']
    t, u = b['nuclei'],a['nuclei']
    ix = {r.assigned_patch:r.Index for r in t.itertuples()
          if r.assigned_patch>=0 and u.reason[r.Index]=='hit'}
    apical = {tuple(sorted([e.cell_a,e.cell_b])):e.edge_id for e in a['edges'].itertuples()
              if e.surface_length_um>1.8}
    tree = cKDTree(b['sample_xyz'])
    records = []
    for e in b['edges'].itertuples():
        if e.cell_a not in ix or e.cell_b not in ix or e.surface_length_um<2.5:
            continue
        i,j = ix[e.cell_a],ix[e.cell_b]
        other = apical.get(tuple(sorted([u.patch_id[i],u.patch_id[j]])))
        if other is None:
            continue
        center,_ = midpoint(b['segments'][b['segment_edge']==e.edge_id])
        supported = u.supported_single[i] and u.supported_single[j] and e.support>=.65
        records.append(dict(basal=e.edge_id,apical=other,first=t.cell_id[i],second=t.cell_id[j],
                            K=curvature[tree.query(center)[1]],strong=bool(supported)))
    df = pd.DataFrame(records).sample(frac=1., random_state=seed)
    # Stratify without inspecting route scores.
    group = df.strong.astype(int)*2+(df.K<-.001).astype(int)
    return df.loc[df.groupby(group).cumcount().sort_values(kind='stable').index].head(count).reset_index(drop=True)


def guide(start, tangent, target, vol, field, grid, sign):
    d = unit(lateral.sample(field, start, vol, grid))
    n = unit(np.cross(tangent,d))
    return walls._paths(start,n,cKDTree(target),vol,field,grid,sign)


def sample(geometry,vol):
    """A fixed 5-ray strip, sampled once and shared by competing routes."""
    x,d,n,_ = geometry
    tangent = unit(np.cross(d,n))
    result = []
    for sub in np.array_split(np.arange(len(x)), 1+len(x)//64):
        xyz = (x[sub,:,None,None]+np.arange(-2,3)[None,None,:,None,None]*.8*tangent[sub,:,None,None]
               +np.arange(-15,16)[None,None,None,:,None]*.4*n[sub,:,None,None])
        result.append(walls._sample(vol,xyz))
    return np.concatenate(result,0)


def response(slab, p):
    """Robust lateral prominence for several orientations relative to transport."""
    offsets = np.arange(-p.window,p.window+1)
    if p.window>9:
        raise ValueError('Offset exceeds sampled flank')
    angles = np.arange(-1,2) if p.turn else np.array([0])
    rows = np.arange(5)[:,None,None]
    idx = (slab.shape[-1]//2+offsets[:,None])+(rows-2)*angles
    center = slab[...,rows,idx]
    flank = np.maximum(slab[...,rows,idx+3],slab[...,rows,idx-3])
    relative = (center-flank)/np.maximum(flank,450.)
    if p.gain:
        # Saturate isolated hot voxels and use both sides to reject broad basal signal.
        outer = np.maximum(slab[...,rows,idx+4],slab[...,rows,idx-4])
        wide = (center-outer)/np.maximum(outer,450.)
        relative = (1-p.gain)*relative+p.gain*wide
    rise = np.median(np.nan_to_num(relative,nan=-.15),axis=2)
    return rise, offsets, angles


def follow(slab, length, p, omit=False, excluded=None):
    """Dynamic programming with transverse motion, bounded turns and a free far end."""
    rise,u,a = response(slab,p)
    batch,steps = slab.shape[:2]
    score = np.clip(rise,-.15,.60)
    if omit:
        score[:,2::3] = 0.
    if excluded is not None:
        score[excluded] = 0.
    width, tilt = len(u),len(a)
    penalty = p.tension*(u[:,None]-u)**2
    penalty[abs(u[:,None]-u)>2] = np.inf
    rotation = p.turn*(a[:,None]-a)**2
    cost = p.spring*u[:,None]**2+.03*a**2
    previous = np.where((u[:,None]==0)&(a==0),0.,-np.inf)[None,:,:]
    prev = np.broadcast_to(previous,(batch,width,tilt))
    back = []
    for k in range(1,steps):
        sweep = prev[:,:,None,:]-penalty[None,:,:,None]
        take = sweep.argmax(1)
        twists = sweep.max(1)[:,:,:,None]-rotation
        turn = twists.argmax(2)
        shift = np.take_along_axis(take,turn,2)
        new = twists.max(2)+score[:,k]-cost
        prev = np.where((k<=length)[:,None,None],new,prev)
        back.append(shift*tilt+turn)
    ix = prev.reshape(batch,-1).argmax(1)
    chosen = [ix]
    for k in range(steps-1,0,-1):
        parent = back[k-1][np.arange(batch),ix//tilt,ix%tilt]
        ix = np.where(k<=length,parent,ix)
        chosen.append(ix)
    path = np.stack(chosen[::-1],axis=1)
    return .4*u[path//tilt], .5*a[path%tilt], rise[np.arange(batch)[:,None],
                            np.arange(steps),path//tilt,path%tilt]


def describe(geometry,route,target,edge_ids,vol):
    """Evaluate target-side contact and held-back depth planes after tracking."""
    x,d,n,length = geometry
    shift,turn,rise = route
    tangent = unit(np.cross(d,n)+turn[...,None]*n)
    path = x+shift[...,None]*n
    normal = unit(np.cross(tangent,d))
    # Score the interleaved rays, at fixed physical widths and the same threshold.
    rays = (path[:,:,None,None]+np.arange(-1.5,2.)[None,None,:,None,None]*.8*tangent[:,:,None,None]
            +np.arange(-1,2)[None,None,None,:,None]*1.2*normal[:,:,None,None])
    samples = walls._sample(vol,rays)
    flank = np.maximum(samples[...,0],samples[...,2])
    gain = np.median(np.nan_to_num((samples[...,1]-flank)/np.maximum(flank,450.),nan=-.15),axis=2)
    keep = (np.arange(x.shape[1])%3==2)&(np.arange(x.shape[1])>=2)&(
            np.arange(x.shape[1])<=length[:,None]-2)
    rows = []
    for i in range(len(length)):
        last = path[i,length[i]]
        live = length[i]>=6
        held = gain[i,keep[i]]
        row = dict(length_um=length[i]*.75, live=live,
                   held=float(np.mean(held>.1)) if len(held) else np.nan,
                   contrast=float(np.clip(held,-.15,.6).mean()) if len(held) else np.nan)
        if edge_ids is not None:
            line = target['segments'][target['segment_edge']==np.asarray(edge_ids)[i]]
            vec = line[:,1]-line[:,0]
            u = last-line[:,0]
            dist = np.linalg.norm(u-vec*(dot(u,vec)/dot(vec,vec).clip(1.e-8)).clip(0,1)[:,None],axis=1)
            k = dist.argmin()
            angle = abs(unit(vec[k])@tangent[i,length[i]])
            row.update(gap_um=dist[k],alignment=angle,hit=bool(live and dist[k]<1.5 and angle>.70))
        rows.append(row)
    return pd.DataFrame(rows), dict(xyz=path,tangent=tangent,length=length,gain=gain,rise=rise)



def enter(start, tangent, inward, target, vol, field, grid, sign, max_entry=2.):
    """Retry only failed starts. Missing material before valid tissue is never imputed."""
    geometry = guide(start,tangent,target,vol,field,grid,sign)
    depth = np.zeros(len(start))
    bad = np.flatnonzero(geometry[-1]==0)
    for offset in np.arange(.5,max_entry+.01,.5):
        if not len(bad):
            break
        pos = start[bad]+offset*inward[bad]
        d = unit(lateral.sample(field,pos,vol,grid))
        ok = (lateral.tissue(vol,pos)&lateral.tissue(vol,pos+sign*.75*d)&
              (sign*dot(inward[bad],d)>.4))
        depth[bad[ok]] = offset
        bad = bad[~ok]
    if (depth>0).any():
        geometry = guide(start+depth[:,None]*inward,tangent,target,vol,field,grid,sign)
    return geometry, depth


def extend(geometry, route, target):
    """Continue past the one-micron stopping band to the nearest surface crossing."""
    x,d,n,length = geometry
    shift,turn,rise = route
    idx = np.arange(len(length)),length
    t = d[idx]
    sign = np.sign(dot(x[idx]-x[:,0],t))
    along = np.arange(0.,2.01,.25)
    end = x[idx]+shift[idx][:,None]*n[idx]
    options = end[:,None]+(sign[:,None]*along)[...,None]*t[:,None]
    dist = cKDTree(target).query(options)[0]
    best = dist.argmin(1)
    advanced = x.copy()
    advanced[idx] += (along[best]*sign)[:,None]*t
    return (advanced,d,n,length),along[best]


def edge_seeds(source, edge_ids):
    pos,axis = map(np.array,zip(*[midpoint(source['segments'][source['segment_edge']==e])
                                for e in edge_ids]))
    tree = cKDTree(source['sample_xyz'])
    # Both meshes are oriented out of their enclosed volumes. The caller
    # supplies the desired tissue-facing sign for the appropriate side.
    v = source['sample_xyz']
    faces = source['sample_faces']
    triangles = v[faces]
    normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    if dot(normals,triangles[:,0]).sum()<0:
        normals = -normals
    normal = np.zeros_like(v)
    for col in faces.T:
        np.add.at(normal,col,normals)
    return pos, axis, unit(normal[tree.query(pos)[1]])



def basal_guides(net, target, vol, field, grid, p, *, fractions=(.22,.50,.78), batch=128,
                 temperature=0., trim=0):
    """Continue each side's Bcat signal into the tissue before nucleus matching.

    The 6.5–8 µm evaluation band is omitted from the dynamic program. Store the
    predicted near-basal correction, through-wall shape and raw support history.
    """
    from ..segmentation.nucleus_assignment import _edge_sites
    keys = list(net.edges())
    source = np.vstack([_edge_sites(net,e,fractions) for e in keys])
    axes = unit(np.array([net.xyz[j]-net.xyz[i] for i,j in keys]))
    axes = np.repeat(axes,len(fractions),axis=0)
    normals = np.repeat(np.array([net.chart_for_edge(e).normal for e in keys]),len(fractions),axis=0)
    bundles = []
    for take in np.array_split(np.arange(len(source)),1+len(source)//batch):
        geometry,entry = enter(source[take],axes[take],-normals[take],target,vol,field,grid,1)
        x,d,n,length = geometry
        depth = entry[:,None]+.75*np.arange(x.shape[1])
        valid = np.arange(x.shape[1])<=length[:,None]
        excluded = (depth>=6.15)&(depth<=8.35)
        slab = sample(geometry,vol)
        if temperature:
            route,spread = posterior(slab,length,p,temperature=temperature,trim=trim,excluded=excluded)
            (x,d,n,length),extension = extend(geometry,route,target)
        else:
            route = follow(slab,length,p,excluded=excluded)
            spread = np.zeros_like(depth)
            extension = np.zeros(len(length))
        shift,angle,rise = route
        near = (depth>=2.5)&(depth<=5.25)&valid
        support = np.clip(rise/.45,0.,1.)*near*np.exp(-.6*spread**2)
        full = (depth>2)&(~excluded)&valid&(np.arange(x.shape[1])<=length[:,None]-2)
        sustained = ((rise>.1)&full).sum(1)/full.sum(1).clip(1)
        # Coordinate of the transported sheet along the basal cross-edge axis.
        offset = (support*shift).sum(1)/support.sum(1).clip(.01)
        confidence = support.sum(1)/near.sum(1).clip(1)*np.sqrt(sustained)
        pos = x+shift[...,None]*n
        end = pos[np.arange(len(length)),length]
        reached = (cKDTree(target).query(end)[0]<2.4)&(length>=6)
        confidence *= np.where(reached,1.,.35)
        pad = 48-x.shape[1]
        bundles.append(dict(entry=entry, offset=offset, confidence=confidence, length=length,
                            uncertainty=(spread*near).sum(1)/near.sum(1).clip(1),extension=extension,
                            reached=reached, normal=n[:,0], end=end,
                            xyz=np.pad(np.where(valid[...,None],pos,np.nan),
                                       ((0,0),(0,pad),(0,0)),constant_values=np.nan).astype('f'),
                            rise=np.pad(np.where(valid&~excluded,rise,np.nan),
                                        ((0,0),(0,pad)),constant_values=np.nan).astype('f')))
    return dict(edges=np.asarray(keys), t=np.asarray(fractions),
                **{k:np.concatenate([b[k] for b in bundles]) for k in bundles[0]})


def posterior(slab, length, p, *, temperature=.075, omit=False, excluded=None, trim=0):
    """Marginalize plausible transverse offsets and in-plane rotations.

    Return the conditional mean near the most probable displacement mode so that
    competing parallel walls cannot be averaged through a cell interior. The
    reported spread includes competing modes.
    """
    if temperature<=0:
        raise ValueError('Temperature must be positive')
    rise,u,a = response(slab,p)
    batch,steps = slab.shape[:2]
    score = np.clip(rise,-.15,.60).reshape(batch,steps,-1)
    if omit:
        score[:,2::3] = 0.
    if excluded is not None:
        score[excluded] = 0.
    if trim:
        score[np.arange(steps)>length[:,None]-trim] = 0.
    v = np.repeat(u,len(a))
    b = np.tile(a,len(u))
    du = v[:,None]-v
    da = b[:,None]-b
    penalty = p.tension*du**2+p.turn*da**2
    kernel = np.exp(-penalty/temperature)
    kernel[abs(du)>2] = 0.
    unary = np.exp((score-(p.spring*v**2+.03*b**2))/temperature)
    forward = np.zeros_like(unary)
    forward[:,0] = (v==0)&(b==0)
    def normalize(x):
        return x/x.sum(1,keepdims=True).clip(1.e-30)
    for k in range(1,steps):
        new = normalize((forward[:,k-1]@kernel)*unary[:,k])
        forward[:,k] = np.where((length>=k)[:,None],new,forward[:,k-1])
    prob = forward.copy()
    back = np.ones_like(unary[:,0])
    for k in range(steps-1,0,-1):
        new = normalize((back*unary[:,k])@kernel)
        back = np.where((length>=k)[:,None],new,back)
        prob[:,k-1] = normalize(forward[:,k-1]*back)
    spread = .4*np.sqrt(np.maximum(0.,prob@(v*v)-(prob@v)**2))
    peak = u[prob.reshape(batch,steps,len(u),len(a)).sum(-1).argmax(2)]
    local = prob*(np.abs(v-peak[...,None])<=2)
    local /= local.sum(-1,keepdims=True).clip(1.e-15)
    return (.4*(local@v),.5*(local@b),(local*rise.reshape(local.shape)).sum(-1)),spread


def reciprocal(geometry,route,source,vol,field,grid,sign,p):
    """Return along a newly measured route from the predicted end without identity hints."""
    x,d,n,length = geometry
    shift,turn,_ = route
    ix = np.arange(len(length)),length
    end = x[ix]+shift[ix][:,None]*n[ix]
    tangent = unit(np.cross(d[ix],n[ix])+turn[ix][:,None]*n[ix])
    rev,entry = enter(end,tangent,-sign*d[ix],source,vol,field,grid,-sign)
    back = follow(sample(rev,vol),rev[-1],p)
    rev,extra = extend(rev,back,source)
    y,_,m,cnt = rev
    path = y+back[0][...,None]*m
    jx = np.arange(len(cnt)),cnt
    delta = path[jx]-x[:,0]
    error = np.linalg.norm(delta,axis=1)
    projected = abs(dot(delta,n[:,0]))
    valid = (cnt>=6)&(length>=6)
    return dict(return_um=np.where(valid,error,np.nan),across_um=np.where(valid,projected,np.nan),
                reverse_steps=cnt,reverse_xyz=path)

