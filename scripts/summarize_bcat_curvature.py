"""Audit curvature study results without refitting. Use after run_bcat_curvature.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_bcat_curvature as study
from organograph.segmentation import curvature_validation as val


def files(name, variant):
    """Export a lightweight index for comparisons in the same measured frame."""
    base = study.directory(name)/variant
    if variant=='reference':
        fit = study.tissue.one(name,'auto')
        info = fit['final']['info']
        late = {k:str(fit[k]['basal']['folder']) for k in ('prelocal','start','final')}
        old = pd.read_csv(study.reference_folder(name)/'nuclei.csv')
        np.testing.assert_array_equal(fit['final']['basal']['nuclei'].assigned_patch,old.assigned_patch)
        late['final'] = str(study.reference_folder(name))
    else:
        folder = base/'assignment_auto'
        info = json.loads((folder/'stages.json').read_text())
        late = json.loads((folder/'paired.json').read_text())
    out = {}
    for key,steps in [('folder',('14','14b','15','16','17')),('crowding_folder',('18',)),
                      ('review_folder',('19','20'))]:
        for step in steps:
            out[step] = (info[key],step)
    out.update({k:(late[key],'') for k,key in [('29','prelocal'),('30','start'),('31','final')]})
    base.mkdir(exist_ok=True,parents=True)
    (base/'checkpoints.json').write_text(json.dumps(out,indent=2))
    return out


def checkpoint(folder,step):
    root = Path(folder)
    prefix = step+'_' if step else ''
    with np.load(root/((step or 'network')+'.npz')) as z:
        a = {k:z[k] for k in ('segments','segment_faces','segment_edge','corner_ids','corners')}
    for key in ('patches','nuclei','edges'):
        a[key] = pd.read_csv(root/(prefix+key+'.csv'))
    if step:
        a['patches'] = a['patches'].rename(columns={'cell_id':'patch_id','inside_count':'occupancy'})
    return a


def audit_rows(name,saved,ref):
    t,p,e = saved['nuclei'],saved['patches'],saved['edges']
    for k in ('cell_id','source_row'):
        np.testing.assert_array_equal(t[k],ref[k])
    # Deferred projections beyond 20 µm acquire a flag only when retraced at stage 29.
    early = 'deferred' not in t
    expected = ref.second_layer_flag & ~ref.deferred if early else ref.second_layer_flag
    np.testing.assert_array_equal(t.second_layer_flag,expected)
    np.testing.assert_array_equal(t.valid,~ref.deferred if early else ref.valid)
    for axis in 'xyz':
        pos = 'measured_'+axis
        col = pos+'_um'
        # Stage 29 adds the measurement columns in memory after disk caching.
        if pos in t or col in t:
            np.testing.assert_allclose(t[pos] if pos in t else t[col],ref[col])
    np.testing.assert_array_equal(e.edge_id,np.arange(len(e)))
    if ('geometry_valid' in p and not p.geometry_valid.all()) or not (p.tangent_area_um2>0).all() or not np.isfinite(saved['segments']).all():
        raise ValueError(f'Invalid geometry in {name}')
    if not t.loc[t.assigned_patch>=0,'assigned_patch'].is_unique:
        raise ValueError(f'Duplicate assigned owner in {name}')
    assigned = t.assigned_patch>=0
    np.testing.assert_array_equal(t.assigned_patch[assigned],t.containing_patch[assigned])
    pos = t.loc[t.valid,list('xyz')].values
    near = study.basal.paths.near_edges(pos,saved['segments'])
    return dict(patches=len(p),projected=int(t.valid.sum()),assigned=int(assigned.sum()),
                deep=int(t.second_layer_flag.sum()),unassigned=int((~assigned).sum()),
                multiple=int((p.occupancy>1).sum()),empty=int((p.occupancy==0).sum()),
                vacant=len(p)-assigned.sum(),degree=p.sides.between(5,7).mean(),near=int(near.sum()))


def evaluate(name,variant,metric):
    versions = files(name,variant)
    ref = pd.read_csv(study.reference_folder(name)/'nuclei.csv')
    frames = []
    for step,location in versions.items():
        data = checkpoint(*location)
        scores = audit_rows(name,data,ref)
        if step in ('14','14b'):
            scores.update(assigned=np.nan,vacant=np.nan,unassigned=np.nan)
        xyz,weight,_ = val.dense(data['segments'])
        table,_ = metric.evaluate(xyz,weight)
        frames.append(table.assign(organoid=name,variant=variant,stage=step,**scores))
        if step=='31':
            n = data['nuclei']
            for axis in 'xyz':
                np.testing.assert_allclose(n['offset_'+axis+'_um'],ref['offset_'+axis+'_um'])
            owners = n.assigned_patch>=0
            aligned = ref.assigned_patch>=0
            x = n[['cell_id','source_row','second_layer_flag','valid','partner_id','assigned_patch',
                   'containing_patch','layer_evidence','method']].copy()
            x['gained'] = owners&~aligned
            x['lost'] = ~owners&aligned
            x['partner_changed'] = n.partner_id.fillna('')!=ref.partner_id.fillna('')
            x['shift_um'] = np.linalg.norm(n[list('xyz')].values-ref[list('xyz')].values,axis=1)
            x.to_csv(study.directory(name)/variant/'identity.csv',index=False)
    out = pd.concat(frames,ignore_index=True)
    out.to_csv(study.directory(name)/variant/'pipeline.csv',index=False)
    return out


def aligned(name,source,metric):
    """Dense integration on the same baseline IDs for every membership-preserving fit."""
    root = study.directory(name)/source
    rows = []
    samples = [root/'start']
    for k in study.POLISH:
        samples.extend(sorted((root/k).glob('step*'))+[root/k/'arcs'])
    for dest in samples:
        if not (dest/'scores.csv').exists():
            continue
        stats = pd.read_csv(dest/'scores.csv').iloc[0]
        with np.load(dest/'segments.npz') as z:
            xyz,length,idx = val.dense(z['segments'])
            owners = z['owners']
        pairs,labels = np.unique(np.sort(owners,axis=1),axis=0,return_inverse=True)
        summary,by_side = metric.evaluate(xyz,length,labels.ravel()[idx])
        by_side[['left','right']] = pairs
        by_side['length'] = np.bincount(labels.ravel()[idx],weights=length)
        by_side.to_csv(dest/'dense_edges.csv',index=False)
        table = pd.concat([by_side.assign(patch=by_side[c]) for c in ('left','right')])
        table[['optimized','deep']] = table[['optimized','deep']].mul(table.length,axis=0)
        cells = table.groupby('patch')[['length','optimized','deep']].sum()
        cells[['optimized','deep']] = cells[['optimized','deep']].div(cells.length,axis=0)
        geometry = pd.read_csv(dest/'patches.csv').set_index('patch')
        for k in ['q','area','occupancy','assigned','sides','K']:
            cells[k] = geometry[k]
        cells.to_csv(dest/'dense_patches.csv')
        rows.append(summary.assign(stage=stats.stage,near=stats.near_edge,q90=stats.q90,
                                   organoid=name,variant=source))
    if rows:
        result = pd.concat(rows,ignore_index=True)
        result.to_csv(root/'dense.csv',index=False)
        return result


def spatial_check(name,source='reference',key='balanced',width=20.,rounds=2000):
    """Descriptive spatial block bootstrap, conditional on one organoid and its topology."""
    root = study.directory(name)/source
    a,b = [pd.read_csv(folder/'dense_patches.csv').set_index('patch') for folder in
           (root/'start',root/key/'arcs')]
    f = json.loads((root/'checkpoints.json').read_text())['31'][0]
    with np.load(Path(f)/'network.npz') as z:
        xyz = dict(zip(z['corner_ids'],z['corners']))
    cycles = json.loads((Path(f)/'cycles.json').read_text())
    centers = np.array([np.mean([xyz[k] for k in cycles[str(c)]],axis=0) for c in a.index])
    delta = a[['optimized','deep']]-b[['optimized','deep']]
    # Fixed world-space origin for the blocks. Resample whole tiles, not individual rows.
    block = np.unique(np.floor(centers/width),axis=0,return_inverse=True)[1].ravel()
    rng = np.random.default_rng(1284)
    rows = []
    for cohort,mask in [('every',a.K.notna()),('single',a.occupancy.eq(1)&a.assigned),
                        ('saddle',a.K<-.001),('saddle single',(a.K<-.001)&a.occupancy.eq(1)&a.assigned)]:
        sub = delta[mask]
        groups = sub.groupby(block[mask])
        sizes = groups.size().values
        sums = groups.sum().values
        take = rng.integers(len(sizes),size=(rounds,len(sizes)))
        estimates = sums[take].sum(1)/sizes[take].sum(1)[:,None]
        for j,k in enumerate(delta.columns):
            lo,hi = np.quantile(estimates[:,j],[.025,.975]) if len(sizes)>=5 else (np.nan,np.nan)
            rows.append(dict(organoid=name,cohort=cohort,layer=k,tiles=len(sizes),count=len(sub),
                            mean_um=sub[k].mean(),gain=(sub[k]>.01).sum(),loss=(sub[k]<-.01).sum(),
                            both_worse=(sub<-.03).all(axis=1).sum(),lo=lo,hi=hi))
    return pd.DataFrame(rows)


def neighborhoods(name,metric):
    """Compare unlike partitions without transferring patch labels.

    Each evaluation point belongs to the two patches sharing the nearest
    reference side. All methods use the same spatial regions. Regional
    scores are correlated because of this shared support.
    """
    from scipy.spatial import cKDTree
    root = study.directory(name)
    original = root/'reference/start'
    baseline = pd.read_csv(original/'dense_patches.csv').set_index('patch')
    with np.load(original/'segments.npz') as z:
        points,_,idx = val.dense(z['segments'])
        pairs = z['owners'][idx]
    tree = cKDTree(points)

    def owners(xyz):
        return pairs[tree.query(xyz)[1]]

    def regional(distance,weights,ids):
        def total(x):
            return sum(np.bincount(col,weights=x,minlength=baseline.index.max()+1)
                       for col in ids.T)[baseline.index]
        size = total(weights)
        return np.divide(total(weights*(distance<=.95)),size,
                         out=np.full_like(size,np.nan),where=size>0)

    sites = metric.weight.max(axis=1)>0
    xyz = metric.surface.v[sites]
    site_pair = owners(xyz)
    rows,scales = [],[]
    choices = {'start':original,**{v:root/v/'balanced/arcs' for v in
               ['reference','light','repaired','supported']}}
    for key in ('isotropic','extended','no_tracks','long'):
        choices[key] = root/'reference'/key/'arcs'
    for key,folder in choices.items():
        if not (folder/'segments.npz').exists():
            continue
        with np.load(folder/'segments.npz') as z:
            line,length,_ = val.dense(z['segments'])
        line_pair = owners(line)
        gap = cKDTree(line).query(xyz)[0]
        k = metric.K[metric.vertex.query(line)[1]]
        for j,layer in enumerate(('optimized','deep')):
            weights = metric.weight[sites,j]
            error = metric.trees[j].query(line)[0]
            supported = regional(error,length,line_pair)
            covered = regional(gap,weights,site_pair)
            score = 2*supported*covered/np.maximum(supported+covered,1.e-9)
            rows.append(baseline[['occupancy','assigned','K']].assign(
                layer=layer,variant=key,within=supported,covered=covered,harmonic=score))
            for saddle in (False,True):
                w = length*(k<-.001) if saddle else length
                ref = weights*(metric.K[sites]<-.001) if saddle else weights
                for tol in (.55,.75,.95,1.15,1.35):
                    hit = np.average(error<=tol,weights=w)
                    recall = np.average(gap<=tol,weights=ref)
                    scales.append(dict(variant=key,layer=layer,saddle=saddle,tolerance=tol,
                                       within=hit,covered=recall,harmonic=2*hit*recall/max(1.e-9,hit+recall)))
    pd.concat(rows).to_csv(root/'neighborhoods.csv')
    pd.DataFrame(scales).to_csv(root/'tolerances.csv',index=False)
    if all((root/v/'balanced/arcs/segments.npz').exists() for v in ('light','repaired','supported')):
        review_queue(root)


def review_queue(root):
    """Prioritize inspection by agreement of three correlated alternative fits.

    Both scores enter the ranking only after fitting. These comparisons
    cannot be used to claim a second validation on the deeper channel.
    """
    t = pd.read_csv(root/'neighborhoods.csv')
    keys = ['light','repaired','supported']
    queue = t.drop_duplicates('patch').set_index('patch')[['occupancy','assigned','K']].copy()
    for layer in ('optimized','deep'):
        panel = t[t.layer==layer].pivot(index='patch',columns='variant',values='harmonic')
        delta = panel[keys].sub(panel.reference,axis=0)
        queue[layer+'_min'] = delta.min(axis=1,skipna=False)
        queue[layer+'_max'] = delta.max(axis=1,skipna=False)
    queue['rebuild_gain'] = queue[['optimized_min','deep_min']].min(axis=1,skipna=False)
    queue['preserve_gain'] = -queue[['optimized_max','deep_max']].max(axis=1,skipna=False)
    queue['agreement'] = np.select(
        [queue.rebuild_gain>0,queue.preserve_gain>0,queue.isna().any(axis=1)],
        ['Rebuild','Preserve','Missing'],'Mixed')
    queue.to_csv(root/'review_queue.csv')
    return queue


def sensitivity(include_long=False):
    """Compare final choices selected on the other two organs, with and without deep signal."""
    df = pd.concat([pd.read_csv(study.directory(n)/'reference/dense.csv') for n in study.NAMES])
    methods = ['balanced_arcs','projected_arcs','crests_arcs','isotropic_arcs',
               'surface_arcs','braced_arcs','extended_arcs']
    if include_long:
        methods.extend(['no_tracks_arcs','long_arcs'])
    df = df[df.stage.isin(methods)]
    scores = df[df.group.isin(['all','K < -0.001'])].pivot(
        index=['organoid','stage'],columns=['group','layer'],values='harmonic')
    rows = []
    for w in [0.,.25,.5]:
        for saddle in [0.,.25,.5]:
            def combined(g):
                return (1-w)*scores[g,'optimized']+w*scores[g,'deep']
            utility = (1-saddle)*combined('all')+saddle*combined('K < -0.001')
            for name in study.NAMES:
                training = utility.drop(name,level='organoid').groupby('stage').mean()
                selected = training.idxmax()
                test = utility.loc[name]
                rows.append(dict(organoid=name,deep_weight=w,saddle_weight=saddle,selected=selected,
                                 selected_score=test[selected],best=test.idxmax(),
                                 gap=test.max()-test[selected],balanced_gap=test.max()-test['balanced_arcs'],
                                 extended_gap=test.max()-test['extended_arcs']))
    return pd.DataFrame(rows)


def results_table():
    """One row per materialized fit with assignment and geometry outcomes."""
    rows = []
    for n in study.NAMES:
        for branch in ['reference','light','repaired','supported']:
            folder = study.directory(n)/branch
            if not (folder/'dense.csv').exists() or not (folder/'pipeline.csv').exists():
                continue
            t = pd.read_csv(folder/'pipeline.csv')
            final = t[t.stage.astype(str)=='31'].iloc[0]
            ids = pd.read_csv(folder/'identity.csv')
            metrics = pd.read_csv(folder/'dense.csv')
            for st in ['start','balanced_arcs','extended_arcs','long_arcs']:
                sub = metrics[metrics.stage==st]
                if sub.empty:
                    continue
                path = (Path(json.loads((folder/'checkpoints.json').read_text())['31'][0])
                        if st=='start' else folder/st.removesuffix('_arcs')/'review')
                row = dict(organoid=n,branch=branch,stage=st,registration='auto',folder=str(path),
                           near=int(sub.near.iloc[0]),q90=sub.q90.iloc[0])
                for name in ['patches','assigned','unassigned','empty','vacant','multiple','deep']:
                    row[name] = int(final[name])
                for key in ['gained','lost','partner_changed']:
                    row[key] = int(ids[key].sum())
                for layer in ['optimized','deep']:
                    scores = sub[sub.layer==layer].set_index('group')
                    row[layer+'_all'] = scores.loc['all','harmonic']
                    row[layer+'_saddle'] = scores.loc['K < -0.001','harmonic']
                rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(study.OUT/'results.csv',index=False)
    return report


def checks():
    """Keep the original seven-way comparison separate from the follow-up controls."""
    results_table()
    for key in ('balanced','extended','long'):
        if all((study.directory(n)/'reference'/key/'arcs/dense_patches.csv').exists()
               for n in study.NAMES):
            name = 'blocks.csv' if key=='balanced' else f'blocks_{key}.csv'
            pd.concat([spatial_check(n,key=key) for n in study.NAMES],ignore_index=True).to_csv(
                study.OUT/name,index=False)
    sensitivity().to_csv(study.OUT/'sensitivity.csv',index=False)
    if (study.OUT/'blocks_long.csv').exists():
        sensitivity(include_long=True).to_csv(study.OUT/'sensitivity_long.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--names',nargs='+',choices=study.NAMES,default=study.NAMES)
    parser.add_argument('--variants',nargs='+',default=['reference','light','repaired','supported'])
    parser.add_argument('--fixed',action='store_true',help='Only score the late fixed-topology branch.')
    args = parser.parse_args()
    for name in args.names:
        m = study.measure(name,study.bcat.SurfaceGraph(study.fit.inputs(name)['mesh']))
        for key in args.variants:
            if not args.fixed:
                table = evaluate(name,key,m)
                study.log(name,key,'pipeline',table.query("stage=='31' and group=='all'").harmonic.values)
            aligned(name,key,m)
        if 'reference' in args.variants:
            neighborhoods(name,m)
    if 'reference' in args.variants and set(args.names)==set(study.NAMES):
        checks()
