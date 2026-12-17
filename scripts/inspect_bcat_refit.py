"""Inspect completed refits without importing the fitting pipeline or reading TIFFs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]/'exports'
OUT = ROOT/'bcat_refit'
NAMES = tuple('day4p5_A06_'+str(i) for i in (25,31,61))
OLD = ROOT/'bcat_curvature'


def read(file):
    return json.loads(file.read_text())


def trial(name,variant,mode='auto'):
    if variant=='previous':
        return OLD/name/'supported'/('assignment_'+mode)
    path = OUT/name/'basal'/variant/mode
    if variant.startswith('clean-responsive') and (OUT/name/'basal/clean_closed/partition.npz').exists():
        path = path.parent.parent/variant.replace('clean','clean_closed')/mode
    return path


def selected(name,mode='auto'):
    meta = read(OUT/name/('selection_'+mode+'.json'))
    return meta['basal'].replace('clean_closed','clean')+'+'+meta['apical']


def sources(name,variant='open',mode='auto'):
    path = trial(name,variant,mode)
    if variant=='supported':
        return {'balanced':(path/'balanced/review','')}
    start = trial(name,variant.split('+')[0],mode)
    info = read(start/'stages.json')
    stages = {str(k):(start,str(k)) for k in (14,'14b',15,16,17)}
    stages.update({'18':(Path(info['crowding_folder']),'18'),
                   '19':(Path(info['review_folder']),'19'),'20':(Path(info['review_folder']),'20')})
    if (path/'paired.json').exists():
        paired = read(path/'paired.json')
        stages.update({k:(Path(paired[k]),'') for k in ('prelocal','start','final')})
    home = path.parent if variant=='previous' else path
    for key in ('balanced','precise','dense','guarded','compressed'):
        dest = home/key/'review'
        if (dest/'source.json').exists():
            stages[key] = (dest,'')
    return stages


def basal(name,variant,stage,mode='auto'):
    path,stem = sources(name,variant,mode)[stage]
    key = stem+'_' if stem else ''
    result = {}
    for table in ('nuclei','patches','edges'):
        result[table] = pd.read_csv(path/(key+table+'.csv'))
    t,p = result['nuclei'],result['patches']
    if 'patch_id' not in p:
        p = p.rename(columns={'cell_id':'patch_id'})
    if stage in ('14','14b'):
        t['assigned_patch'] = -1
    counts = t.loc[t.valid,'containing_patch'].value_counts()
    p['occupancy'] = p.patch_id.map(counts).fillna(0).astype(int)
    p['vacant'] = p.occupancy.eq(0) if stage in ('14','14b') else ~p.patch_id.isin(t.assigned_patch)
    result['patches'] = p
    if (path/'pairs.csv').exists():
        result['pairs'] = pd.read_csv(path/'pairs.csv')
    with np.load(path/((stem or 'network')+'.npz')) as z:
        result.update({k:z[k] for k in ('segments','segment_faces','segment_edge')})
    return result


def apical(name,variant='open',stage='split',mode='auto'):
    root = OUT/name/'apical'
    track = root/('routes_'+mode)
    with np.load(track/'routes.npz') as z:
        t = pd.DataFrame(dict(cell_id=z['cell_id'],source_row=z['source_row'],
                              projection_um=z['guarded__distance_um'],valid=z['guarded__reason']=='hit'))
        t[list('xyz')] = z['guarded__xyz']
    if stage=='split':
        path = Path(read(trial(name,variant,mode)/'paired.json')['apical'])
    else:
        path = next(p/mode for key in ('clean_repaired','clean_closed','clean')
                    for p in [root/key] if (p/mode/'network.npz').exists())
    with np.load(path/'network.npz') as z:
        result = {k:z[k] for k in ('segments','segment_faces','segment_edge','face_patch')}
    p = pd.read_csv(path/'patches.csv')
    t['assigned_patch'] = t['containing_patch'] = pd.read_csv(path/'direct.csv').patch_id
    p['occupancy'] = p.patch_id.map(t.assigned_patch.value_counts()).fillna(0).astype(int)
    p['vacant'] = p.usable & p.occupancy.eq(0)
    result.update(nuclei=t,patches=p,edges=pd.read_csv(path/'edges.csv'))
    return result


def field_dir(name,side):
    return (ROOT/'bcat_signal' if side=='basal' else OUT)/name/side


def ridge_metric(name,side,tolerance=None):
    """Fixed pre-correction maxima on the twice-subdivided surface."""
    from organograph.segmentation.curvature_validation import dense
    folder = field_dir(name,side)
    with np.load(folder/'profiles.npz') as z,np.load(folder/'level2.npz') as top:
        mask = z['peak']
        sites = top['xyz'][mask]
        w = z['support'][mask]*(.25+.75*z['persist'][mask])
    tree = cKDTree(sites)
    tol = tolerance if tolerance is not None else (.75 if side=='basal' else .50)
    def score(segments):
        xyz,length,_ = dense(segments,step=.15)
        distance = tree.query(xyz)[0]
        offset = cKDTree(xyz).query(sites)[0]
        precision = np.average(distance<=tol,weights=length)
        recall = np.average(offset<=tol,weights=w)
        return dict(on_ridge=precision,coverage=recall,agreement=2*precision*recall/(precision+recall),
                    median_offset_um=np.median(offset),length_um=length.sum())
    return score


def stats(rec):
    t,p = rec['nuclei'],rec['patches']
    free = t.assigned_patch.lt(0)
    out = dict(nuclei=len(t),patches=len(p),assigned=(~free).sum(),vacant=p.vacant.sum(),
               multi=p.occupancy.gt(1).sum(),empty=p.occupancy.eq(0).sum(),
               degree_ok=p.sides.between(5,7).mean())
    if 'second_layer_flag' in t:
        counts = t.loc[t.valid&~t.second_layer_flag,'containing_patch'].value_counts()
        out.update(unmatched_ordinary=(t.valid&~t.second_layer_flag&free).sum(),
                   unprojected=(~t.valid).sum(),multi_ordinary=(counts>1).sum(),
                   deep_assigned=(~free&t.second_layer_flag).sum())
        if 'pairs' in rec:
            out['likely_pairs'] = rec['pairs'].likely.sum()
    return out


def evaluate(names=NAMES,variants=('previous','supported','open','clean-responsive','open+ridge','clean-responsive+ridge')):
    rows = []
    for name in names:
        for side in ('basal','apical'):
            measure = ridge_metric(name,side)
            for variant in variants:
                if variant=='supported':
                    if side=='apical' or not (trial(name,variant)/'balanced/review/source.json').exists():
                        continue
                elif not (trial(name,variant.split('+')[0])/'stages.json').exists():
                    continue
                if '+' in variant and not (trial(name,variant)/'paired.json').exists():
                    continue
                if side=='apical':
                    if variant=='previous' or not (trial(name,variant)/'paired.json').exists():
                        continue
                    steps = ('direct','split')
                else:
                    steps = sources(name,variant)
                for key in steps:
                    rec = (basal if side=='basal' else apical)(name,variant,key)
                    t = rec['nuclei']
                    assert t.cell_id.is_unique
                    if side=='basal':
                        sel = t.assigned_patch.ge(0)
                        assert t.assigned_patch[sel].is_unique
                        assert (t.assigned_patch[sel]==t.containing_patch[sel]).all()
                    rows.append(dict(organoid=name,side=side,variant=variant,stage=key,**stats(rec),
                                     **measure(rec['segments'])))
    return pd.DataFrame(rows)


def select(name,mode='auto'):
    """Rank the two basal trials before seeing the apical results."""
    metrics = ridge_metric(name,'basal')
    rows = []
    for key in ('open','clean-responsive'):
        rec = basal(name,key,'20',mode)
        rows.append(dict(organoid=name,variant=key,**stats(rec),**metrics(rec['segments'])))
    return pd.DataFrame(rows).sort_values(['unmatched_ordinary','agreement','vacant'],
                                         ascending=[True,False,True]).reset_index(drop=True)


def audit(name):
    """Check final geometry, measured identities and registration against source rows."""
    import igl
    variant = selected(name)
    assert variant.split('+')[0]==select(name).iloc[0].variant
    meta = read(OUT/name/'selection_auto.json')
    b = basal(name,variant,'balanced')
    a = apical(name,variant)
    t = b['nuclei']
    first = basal(name,variant,'14')['nuclei']
    before = basal(name,'previous','balanced')['nuclei']
    for orig in (before,first,a['nuclei']):
        np.testing.assert_array_equal(t[['cell_id','source_row']],orig[['cell_id','source_row']])
    np.testing.assert_array_equal(t.second_layer_flag[first.valid],first.second_layer_flag[first.valid])
    np.testing.assert_array_equal(t.loc[t.protected,'assigned_patch'],
                                  basal(name,variant,'20')['nuclei'].loc[t.protected,'assigned_patch'])
    registered = t[['image_'+j+'_um' for j in 'xyz']].values
    measured = t[['measured_'+j+'_um' for j in 'xyz']].values
    shift = meta['registration']['transform']['offset_xyz_um']
    np.testing.assert_allclose(measured+shift,registered,atol=1.e-6)
    movement = np.linalg.norm(t[list('xyz')].values-first[list('xyz')].values,axis=1)
    assert np.nanmax(movement)<=5.+1.e-6
    assert b['edges'].valid.all() and b['patches'].geometry_valid.all()
    assert b['edges'].cell_b.min()>=0
    assert b['patches'].patch_id.is_unique
    for side,data in [('apical',a),('basal',b)]:
        with np.load(field_dir(name,side)/'level0.npz') as mesh:
            v,f = mesh['xyz'].astype(float),mesh['faces'].astype(np.int64)
        points = data['nuclei'][list('xyz')].dropna().to_numpy(float)
        d = igl.point_mesh_squared_distance(points,v,f)[0]
        if d.max()>1.e-8:
            raise ValueError(f'{name} {side} nucleus off surface, max {np.sqrt(d.max())} µm')
        tri = v[f[data['segment_faces']]]
        for point in data['segments'].transpose(1,0,2):
            weights = igl.barycentric_coordinates(point,*(tri[:,i].copy() for i in range(3)))
            assert np.min(weights)>-1.e-4
            np.testing.assert_allclose(np.einsum('ij,ijk->ik',weights,tri),point,atol=1.e-5,rtol=0.)
    return dict(organoid=name,variant=variant,max_move_um=np.nanmax(movement),
                gained=int(((before.assigned_patch<0)&(t.assigned_patch>=0)).sum()),
                lost=int(((before.assigned_patch>=0)&(t.assigned_patch<0)).sum()),
                changed_layer_flags=int((before.second_layer_flag!=t.second_layer_flag).sum()),
                unlocated_apical=int((a['nuclei'].assigned_patch<0).sum()),
                unresolved_apical_faces=int((a['face_patch']<0).sum()))


def sensitivity(name):
    """Retest fixed fits in physical regions and at different distance tolerances."""
    from organograph.segmentation.curvature_validation import dense
    folder = field_dir(name,'basal')
    with np.load(folder/'profiles.npz') as z,np.load(folder/'level2.npz') as top:
        mask = z['peak']
        sites = top['xyz'][mask]
        w = z['support'][mask]*(.25+.75*z['persist'][mask])
    with np.load(folder/'level0.npz') as z, np.load(folder/'direction.npz') as m:
        tree = cKDTree(z['xyz'])
        confidence = m['confidence'][:len(z['xyz'])]
    with np.load(OLD/name/'frame_2.npz') as frame:
        saddle = frame['k'].prod(1)<-.001
    regions = dict(all=np.ones(len(saddle),bool),saddle=saddle,
                   directional=confidence>=.5,other=confidence<.5)
    rows = []
    ridge = cKDTree(sites)
    site_idx = tree.query(sites)[1]
    primary = selected(name).split('+')[0]
    for v,step in [('previous','balanced'),('supported','balanced'),('open','balanced'),('clean-responsive','balanced'),
                   (selected(name),'balanced'),(primary,'compressed'),(primary,'precise')]:
        if step not in sources(name,v) or not (sources(name,v)[step][0]/'network.npz').exists():
            continue
        samples,length,_ = dense(basal(name,v,step)['segments'],step=.15)
        section = tree.query(samples)[1]
        distance = ridge.query(samples)[0]
        offset = cKDTree(samples).query(sites)[0]
        for label,region in regions.items():
            a = length*region[section]
            b = w*region[site_idx]
            for tol in (.5,.75,.95):
                hit = np.average(distance<=tol,weights=a)
                recall = np.average(offset<=tol,weights=b)
                rows.append(dict(organoid=name,variant=v,stage=step,region=label,tolerance_um=tol,
                            length_um=a.sum(),agreement=2*hit*recall/(hit+recall)))
    return pd.DataFrame(rows)


def changes(name):
    """Use physical proximity only to choose notebook 36 cameras for the audit."""
    before = basal(name,'previous','balanced')['nuclei']
    after = basal(name,selected(name),'balanced')['nuclei']
    np.testing.assert_array_equal(before.cell_id,after.cell_id)
    was = before.assigned_patch.ge(0)
    now = after.assigned_patch.ge(0)
    keep = was!=now
    t = after.loc[keep,['cell_id','source_row','projection_um','second_layer_flag','method']].copy()
    t.insert(0,'organoid',name)
    t['change'] = np.where(now[keep],'gained','lost')
    t['old_patch'] = before.assigned_patch[keep]
    t['new_patch'] = after.assigned_patch[keep]
    t['containing_patch'] = after.containing_patch[keep]
    with np.load(field_dir(name,'basal')/'locations.npz') as z:
        t['location'] = z['ids'][cKDTree(z['center']).query(after.loc[keep,list('xyz')].values)[1]]
    return t


def old_apical(name):
    path = Path(read(trial(name,'previous')/'paired.json')['apical'])
    hits = pd.read_csv(path/'direct.csv').patch_id
    p = pd.read_csv(path/'patches.csv')
    occupied = hits[hits>=0].value_counts()
    return dict(organoid=name,stage='Previous',patches=len(p),assigned=(hits>=0).sum(),
                vacant=p.usable.sum()-len(occupied),multi=(occupied>1).sum())


if __name__=='__main__':
    pd.DataFrame([audit(n) for n in NAMES]).to_csv(OUT/'audit.csv',index=False)
    pd.concat([changes(n) for n in NAMES]).to_csv(OUT/'assignment_changes.csv',index=False)
    pd.concat([sensitivity(n) for n in NAMES]).to_csv(OUT/'sensitivity.csv',index=False)
    df = evaluate()
    df.to_csv(OUT/'comparison.csv',index=False)
    print(df.query("stage in ['20','final','balanced','precise','dense','split']").round(4).to_string(index=False))
