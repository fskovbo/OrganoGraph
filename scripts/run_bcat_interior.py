"""Notebook 45. Evidence about interior cell layers, independent of the assignment solver."""
import json
from time import perf_counter
import igl
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import inspect_cells as data
from run_bcat_two_surfaces import volume
from organograph.projection import interior_tracking as it, interior_membranes as im, lateral

ROOT = data.io.ROOT/'bcat_interior'
NAMES = data.NAMES
START = perf_counter()


def log(name,*args):
    print(name,round(perf_counter()-START,1),*args,flush=True)


def folder(name):
    p = ROOT/name
    p.mkdir(parents=True,exist_ok=True)
    return p


def mesh(name,side):
    with np.load(data.io.field_dir(name,side)/'level0.npz') as z:
        return z['xyz'].astype(float),z['faces'].astype(int)


def inputs(name):
    src = data.MATCH/name
    path = data.io.field_dir(name,'apical')/'routes_auto'
    audit = pd.read_csv(src/'basal/audit.csv',float_precision='round_trip').query('not artificial')
    with np.load(path/'routes.npz') as z:
        t = audit.set_index('cell_id').loc[z['cell_id']].reset_index()
        assert len(t)==len(audit) and t.cell_id.is_unique
        assert (z['guarded__reason']=='hit').all()
        route = z['guarded__path']
        end = z['guarded__xyz']
        t['neck'] = z['guarded__neck']
        t['apical_distance_um'] = z['guarded__length_um']
    x = t[['nucleus_'+k for k in 'xyz']].to_numpy()
    reg = json.loads((path/'registration.json').read_text())
    np.testing.assert_allclose(x,t[['measured_'+k for k in 'xyz']].to_numpy()+reg['offset_xyz_um'],atol=1.e-5)
    np.testing.assert_allclose(x,route[:,0],atol=1.e-5)
    b = t[['ref_'+k for k in 'xyz']].to_numpy()
    missing = ~np.isfinite(b).all(1)
    if missing.any():
        b[missing] = igl.point_mesh_squared_distance(x[missing],*mesh(name,'basal'))[2]
    t['basal_fallback'] = missing
    t[['bx','by','bz']] = b
    t[['ax','ay','az']] = end
    with np.load(src/'regular/caps.npz') as z:
        d,i,_ = igl.point_mesh_squared_distance(end,z['xyz'],z['faces'])
        assert d.max()<1.e-8
        t['apical_id'] = z['patch'][i]
    q = pd.read_csv(src/'match/apical.csv',index_col=0)
    q['projected'] = t.apical_id.value_counts().reindex(q.index,fill_value=0)
    q['active_projected'] = t.loc[t.active,'apical_id'].value_counts().reindex(q.index,fill_value=0)
    q['reliable'] = (q.reason.eq('fitted') & q.regularity.ge(.52) & q.coverage.ge(.7)
                     & q.support.ge(.4) & q.ridge_fraction.ge(.35) & q.relative_area.le(1.7))
    q['crowded'] = q.reason.eq('fitted') & q.projected.ge(2)
    q['priority'] = q.reliable & q.crowded
    out = folder(name)
    q.to_csv(out/'polygons.csv')
    for key in ['reason','projected','active_projected','reliable','crowded','priority','flexible_basal']:
        t[key] = t.apical_id.map(q[key])
    for key in ['reliable','crowded','priority']:
        t[key] = t[key].eq(True)
    t.to_csv(out/'nuclei.csv',index=False)
    (out/'registration.json').write_text(json.dumps(reg,indent=2))
    log(name,'crowded',q.crowded.sum(),'priority',q.priority.sum(),t.priority.sum())
    return t,x,b,route


def tracks(name):
    out = folder(name)
    t,x,b,route = inputs(name)
    vol = volume(name)
    np.savez(out/'volume.npz',spacing_zyx=vol['spacing_zyx'],origin_xyz=vol['origin_xyz'])
    z,ref,valid,extent = it.columns(x,b,route)
    axes,trials = it.track(vol,z,ref,valid,extent)
    log(name,'tracked',ref.shape)
    odd = (abs(np.arange(len(z))-np.argmin(abs(z)))%2)==1
    test = odd & (z>extent[:,0,None]+2.5) & (z<extent[:,1,None]-2.5) & (abs(z)>1.5)
    scores = []
    for key,path in dict(previous=ref,**trials).items():
        for group,mask in [('all',test),('priority',test&t.priority.to_numpy()[:,None])]:
            stats = it.evaluate(vol,path,axes,mask)
            dist = np.linalg.norm(path-ref,axis=2)[mask]
            scores.append(dict(name=name,method=key,group=group,shift=dist.mean(),
                               p95=np.percentile(dist,95),**stats))
    s = pd.DataFrame(scores)
    s.to_csv(out/'scores.csv',index=False)
    log(name,'metrics',s.round(3).to_string(index=False))
    np.savez(out/'paths.npz',z=z,ref=ref,valid=valid,extent=extent,axes=axes,**trials)
    r,p,v = it.perimeter(vol,trials['full'],axes,valid)
    np.savez(out/'walls.npz',radius=r.astype('f'),contrast=p.astype('f'),sections=v)
    log(name,'walls',r.shape)


def direction(name,vol):
    path = data.io.field_dir(name,'apical')
    meta = json.loads((path/'source.json').read_text())
    with np.load(meta['field']) as f:
        field = f['guide']
    p = lateral.Parameters()
    return lambda x: it.unit(lateral.sample(field,x,vol,p))


def proposals(name,t,vol,paths,guide):
    x = t[['nucleus_'+k for k in 'xyz']].to_numpy()
    z = paths['z']
    priority = t.priority.to_numpy()
    limits = paths['extent']
    mask = (z>=limits[:,0,None]+2.5)&(z<=limits[:,1,None]-2.5)&(abs(z)>1.65)
    a = paths['axes']
    rows = []
    # The wider search might detour around a real barrier. Keep the nominal
    # track and independently inspect the line connecting staggered nuclei.
    for key in ('full','wide','ref'):
        position = paths[key]
        active = mask.copy()
        if key=='ref':
            active &= priority[:,None]
        v = im.sample(vol,position)
        offsets = .62*it.rays(6)@a[:,:,:2]
        ring = im.sample(vol,position[:,:,None]+offsets)
        i,j = im.peaks(.28*v+.72*ring.mean(2),active)
        rows.append((key,i,np.full(len(i),-1),j,position[i,j]))
    # Search for a narrowing tip even if no transverse maximum was visible.
    with np.load(folder(name)/'walls.npz') as walls:
        taper = im.taper(walls['radius'],walls['contrast'],z,paths['valid'])
    np.savez(folder(name)/'taper.npz',**taper)
    for side,sign in [('basal',-1),('apical',1)]:
        room = (z>limits[:,0,None]+3.3) & (z<limits[:,1,None]-3.3)
        score = np.where(room & (sign*z>3.),taper['narrow']+.1*taper['drop'],0.)
        i = np.flatnonzero(score.max(1)>=3.)
        j = score[i].argmax(1)
        rows.append(('taper',i,np.full(len(i),-1),j,paths['full'][i,j]))
        # Inspect a sharp increase in the lowest achievable crossing cost.
        with np.load(folder(name)/(side+'_escape.npz')) as esc:
            peak,depth,path = esc['peak'],esc['depth'],esc['path']
            rise = np.diff(peak,axis=1,prepend=0.)
            interior = (depth>=2.) & (depth<depth[esc['valid'].sum(1).clip(1)-1,None]-1.45)
            gain = np.where(interior,rise,0.)
            i = np.flatnonzero(gain.max(1)>=np.where(priority,.085,.16))
            k = gain[i].argmax(1)
            j = abs(z-sign*depth[k,None]).argmin(1)
            rows.append(('blocked',i,np.full(len(i),-1),j,path[i,k]))
    direction = guide(x)
    i,j = cKDTree(x).query_pairs(16.,output_type='ndarray').T
    delta = x[j]-x[i]
    gap = im.dot(delta,it.unit(direction[i]+direction[j]))
    lateral_um = np.sqrt(np.maximum(0.,im.dot(delta,delta)-gap**2))
    ok = ((abs(gap)>3.4)&(lateral_um<6.)&(im.dot(direction[i],direction[j])>.54)
          & (abs(gap)>lateral_um*.82))
    i,j = (np.where(gap>0,v,w)[ok] for v,w in [(i,j),(j,i)])
    line = x[i,None]+np.linspace(0.,1.,33)[None,:,None]*(x[j]-x[i])[:,None]
    profile = im.sample(vol,line)
    k,h = im.peaks(profile,np.broadcast_to((np.abs(np.arange(33)-16)<=10),profile.shape))
    rows.append(('pair',i[k],j[k],np.full(len(k),-1),line[k,h]))
    records = []
    for key,i,j,k,p in rows:
        rec = pd.DataFrame(dict(method=key,i=i,j=j,section=k,priority=priority[i]|((j>=0)&priority[j])))
        rec[['x','y','z']] = p
        records.append(rec)
    return pd.concat(records,ignore_index=True)


def distances(name,points):
    out = {}
    for side,sign in [('basal',-1),('apical',1)]:
        v,f = mesh(name,side)
        s = igl.signed_distance(points,v,f,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        out[side+'_um'] = s*sign
    return out


def scan(name):
    out = folder(name)
    t = pd.read_csv(out/'nuclei.csv')
    p = dict(np.load(out/'paths.npz'))
    vol = volume(name)
    guide = direction(name,vol)
    d = proposals(name,t,vol,p,guide)
    points = d[list('xyz')].to_numpy()
    field = guide(points)
    ok = np.linalg.norm(field,axis=1)>.9
    d = d[ok].reset_index(drop=True)
    log(name,'interior proposals',d.method.value_counts().to_dict())
    s = im.planes(vol,points[ok],field[ok],d.priority.to_numpy())
    points = s.pop('point')
    d[list('xyz')] = points
    d[['nx','ny','nz']] = s.pop('normal')
    d[['gx','gy','gz']] = field[ok]
    for k,v in {**s,**distances(name,points)}.items():
        d[k] = v
    x = t[['nucleus_'+k for k in 'xyz']].to_numpy()
    d['nearest_um'] = cKDTree(x).query(points)[0]
    d['source_id'] = t.cell_id.to_numpy()[d.i]
    d['other_id'] = np.where(d.j>=0,t.cell_id.to_numpy()[d.j],'')
    d.to_csv(out/'candidates.csv',index=False)
    log(name,'sampled',len(d))

def escape(name):
    out = folder(name)
    t = pd.read_csv(out/'nuclei.csv')
    x = t[['nucleus_'+k for k in 'xyz']].to_numpy()
    vol = volume(name)
    for side in ('basal','apical'):
        end = t[[side[0]+k for k in 'xyz']].to_numpy()
        info = it.barrier(vol,x,end)
        np.savez(out/(side+'_escape.npz'),**info)
        log(name,side,'alternative routes')

def measure(name):
    out = folder(name)
    t = pd.read_csv(out/'nuclei.csv')
    d = pd.read_csv(out/'candidates.csv')
    paths = dict(np.load(out/'paths.npz'))
    taper = dict(np.load(out/'taper.npz'))
    x = t[['nucleus_'+k for k in 'xyz']].to_numpy()
    a = d[['gx','gy','gz']].to_numpy()
    u = d[['nx','ny','nz']].to_numpy()
    center = d[list('xyz')].to_numpy()
    pos = x[d.i]
    other = x[d.j]
    d['to_apical'] = im.dot(center-pos,a)>0
    d['along_um'] = im.dot(other-pos,a)
    d['offset_um'] = np.linalg.norm(other-pos-a*d.along_um.to_numpy()[:,None],axis=1)
    d['bracket'] = np.minimum(im.dot(center-pos,u),im.dot(other-center,u))
    d['basal_gap'] = t.depth_um.to_numpy()[d.j]-t.depth_um.to_numpy()[d.i]
    d['apical_gap'] = t.apical_distance_um.to_numpy()[d.i]-t.apical_distance_um.to_numpy()[d.j]
    d.loc[d.j<0,['along_um','offset_um','bracket','basal_gap','apical_gap']] = np.nan
    full = paths['full']
    for side in ('basal','apical'):
        esc = dict(np.load(out/(side+'_escape.npz')))
        idx = np.flatnonzero(d.to_apical.eq(side=='apical')|(d.j>=0))
        who = np.where((d.j>=0)&(side=='basal'),d.j,d.i)[idx]
        for k,v in im.crossing(esc,who,x[who],center[idx],u[idx]).items():
            d.loc[idx,side+'_'+k] = v
        dist = np.linalg.norm(full[who]-center[idx,None],axis=-1)
        dist[~paths['valid'][who]] = np.inf
        k = dist.argmin(1)
        d.loc[idx,side+'_miss'] = dist.min(1)
        d.loc[idx,side+'_section'] = k
        for key,arr in taper.items():
            d.loc[idx,side+'_'+key] = arr[who,k]
    d.to_csv(out/'measurements.csv',index=False)
    log(name,'measured',len(d))

def cloud(name,shift=.0):
    """Scan on a physical grid independent of any extension of the projected nuclei."""
    import tifffile
    from run_bcat_lateral import files
    vol = volume(name)
    src = files(name)
    vol['labels'] = tifffile.memmap(src['labels'],mode='r')
    vol['label_id'] = json.loads((src['apical'].parent/'result.json').read_text())['source']['label_id']
    guide = direction(name,vol)
    stop = vol['origin_xyz']+np.array(vol['image'].shape[::-1])*vol['spacing_zyx'][::-1]
    xx,yy,zz = [np.arange(a+.4+shift,b,.9) for a,b in zip(vol['origin_xyz'],stop)]
    parts = []
    for lo in range(0,len(zz),5):
        grid = np.stack(np.meshgrid(xx,yy,zz[lo:lo+5],indexing='ij'),axis=-1).reshape(-1,3)
        grid = grid[lateral.tissue(vol,grid)]
        direction_xyz = guide(grid)
        ids = im.sheet_seeds(vol,grid,direction_xyz)
        parts.append(grid[ids])
    points = np.vstack(parts)
    distances_to_caps = distances(name,points)
    points = points[np.minimum(*distances_to_caps.values())>2.9]
    g = guide(points)
    log(name,'independent grid',shift,len(points))
    s = im.planes(vol,points,g,np.zeros(len(points),bool))
    center = s.pop('point')
    normal = s.pop('normal')
    df = pd.DataFrame(s)
    df[['x','y','z']] = center
    df[['nx','ny','nz']] = normal
    df[['gx','gy','gz']] = g
    for side,v in distances(name,center).items():
        df[side] = v
    df.to_csv(folder(name)/('replicate.csv' if shift else 'grid.csv'),index=False)
    log(name,'grid done',shift)

def review(name):
    from organograph.segmentation import interior_evidence as ev
    out = folder(name)
    t = pd.read_csv(out/'nuclei.csv')
    d = pd.read_csv(out/'measurements.csv')
    g = ev.independent_sites(pd.read_csv(out/'grid.csv'),pd.read_csv(out/'replicate.csv'))
    g.to_csv(out/'sheet_samples.csv',index=False)
    results = []
    for mode,options in [('standard',{}),('strict',dict(angle=.76,contrast=.22,barrier=.25)),
                         ('permissive',dict(angle=.6,contrast=.12,barrier=.13))]:
        evidence = ev.classify(d,g,**options)
        flags = ev.flags(t,evidence)
        results.append(dict(name=name,mode=mode,layer_pairs=evidence.layer.sum(),
                            layer_nuclei=flags.layer.sum(),stronger_pairs=evidence.stronger.sum(),
                            end_only=flags.end_only.sum(),priority=(flags.priority&(flags.layer|flags.end_only)).sum()))
        if mode=='standard':
            evidence.index.name = 'event'
            evidence.to_csv(out/'events.csv')
            evidence.loc[evidence.layer].to_csv(out/'pairs.csv')
            contacts = []
            for r in evidence.loc[evidence.regional|evidence.layer].itertuples():
                if r.sheet_id<0:
                    continue
                ids = [(r.i,'basal'),(r.j,'apical')] if r.layer else [(r.i,'basal' if r.to_apical else 'apical')]
                for idx,side in ids:
                    contacts.append(dict(sheet_id=r.sheet_id,cell_id=t.cell_id.iloc[idx],side=side,
                                         paired=r.layer,event=r.Index))
            pd.DataFrame(contacts,columns=['sheet_id','cell_id','side','paired','event']).drop_duplicates(
                ['sheet_id','cell_id','side']).to_csv(out/'regions.csv',index=False)
            final = flags
        else:
            final[mode+'_layer'] = flags.layer
            final[mode+'_end'] = flags.end_only
    final.to_csv(out/'flags.csv',index=False)
    pd.DataFrame(results).to_csv(out/'sensitivity.csv',index=False)
    log(name,'review',final.flag.value_counts().to_dict())

def dividers(name):
    """Follow all crowded pairs and a reference set in adjacent single-hit polygons."""
    from itertools import combinations
    out = folder(name)
    src = data.MATCH/name
    t = pd.read_csv(out/'flags.csv')
    shared = [(i,j,'shared') for _,part in t[t.crowded].groupby('apical_id')
              for i,j in combinations(part.index,2)]
    singles = t[t.reliable & t.projected.eq(1)]
    idx = dict(zip(singles.apical_id,singles.index))
    e = pd.read_csv(src/'regular/edges.csv')
    reference = [(idx[u],idx[v],'adjacent') for u,v in e[['cell_a','cell_b']].to_numpy()
                 if u in idx and v in idx]
    d = pd.DataFrame(shared+reference,columns=['i','j','group'])
    i,j = d.i.to_numpy(),d.j.to_numpy()
    d['first_id'],d['second_id'] = t.cell_id.values[i],t.cell_id.values[j]
    d['priority'] = t.priority.values[i]&t.priority.values[j]
    d['apical_id'] = t.apical_id.values[i]
    d['both_active'] = t.active.values[i]&t.active.values[j]
    d['depth_gap_um'] = abs(t.depth_um.values[i]-t.depth_um.values[j])
    d['has_flag'] = (t.layer|t.end_only).to_numpy()[i] | (t.layer|t.end_only).to_numpy()[j]
    with np.load(out/'paths.npz') as paths:
        for key in ('ref','full'):
            result = it.divider(volume(name),paths[key],paths['valid'],i,j)
            for k,v in it.divider_stats(result['depth'],result['valid'],result['crest']).items():
                d[('previous_' if key=='ref' else '')+k] = v
    d['persistent'] = d.to_apex_um>=4.
    d['shared_limit'] = d.apical_evaluable_um<1.8
    d.to_csv(out/'dividers.csv',index=False)
    np.savez(out/'dividers.npz',**result)
    strong = d[d.persistent & d.group.eq('shared')]
    t['divider_to_apex'] = t.index.isin(pd.concat([strong.i,strong.j]))
    t.loc[t.divider_to_apex&t.flag.eq('crowding only'),'flag'] = 'divider near apex'
    t.to_csv(out/'flags.csv',index=False)
    q = pd.read_csv(out/'polygons.csv',index_col=0)
    for k in ('layer','stronger','regional','end_only','divider_to_apex','side_crossing'):
        q[k] = t.groupby('apical_id')[k].sum().reindex(q.index,fill_value=0)
    q.to_csv(out/'polygons.csv')
    log(name,'dividers',len(strong),len(shared),len(reference))

def run(name):
    tracks(name)
    escape(name)
    for shift in (0.,.45):
        cloud(name,shift)
    scan(name)
    measure(name)
    review(name)
    dividers(name)


def review_table(names):
    """Short review queue including previous exclusions and links into each event table."""
    tables = []
    for name in names:
        t = pd.read_csv(ROOT/name/'flags.csv')
        d = pd.read_csv(ROOT/name/'events.csv',index_col='event')
        selected = t.loc[t.layer|t.regional|t.end_only,[
            'organoid','cell_id','flag','layer_role','partners','active','assigned_patch',
            'apical_id','reason','projected','priority','depth_um','apical_distance_um',
            'strict_layer','strict_end','divider_to_apex','event']].copy()
        selected = selected.join(d[['sheet_id','method','tensor_cosine','coverage','increase',
                                    'grid_votes','contracted','x','y','z']],on='event',validate='m:1')
        tables.append(selected.rename(columns={'x':'event_x','y':'event_y','z':'event_z',
                                             'reason':'apical_quality'}))
    return pd.concat(tables,ignore_index=True).sort_values(['organoid','flag','cell_id'])


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',nargs='+',choices=NAMES)
    names = parser.parse_args().name
    for name in names:
        run(name)
    if set(names)==set(NAMES):
        review_table(NAMES).to_csv(ROOT/'flagged_nuclei.csv',index=False)
