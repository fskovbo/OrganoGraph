"""Curvature study for notebooks 33 onward. All experiment outputs are separate."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import run_bcat_joint_fit as fit
import run_bcat_tissue_review as tissue
import run_bcat_registered_basal as basal
from organograph.segmentation import (bcat, curvature_fit as curv, saddle_refinement as saddle)
from organograph.segmentation import membrane_alignment as ma, curvature_validation as val
from organograph.projection import wall_tracking as wt
from organograph.segmentation import curvature_topology as ct

OUT = fit.EXPORTS / 'bcat_curvature'
NAMES = tissue.NAMES
SCALES = (2., 3.5, 5.)
START = time.monotonic()


def log(*args):
    print(round(time.monotonic()-START, 1), *args, flush=True)


def directory(name):
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def original(name, stage='network'):
    info = basal.reference(name)
    data = fit.inputs(name)
    path = Path(info['initial']).with_name(stage + '.npz')
    return fit.restore(path, info['partition'], data['mesh'])


def frame(name, scale):
    with np.load(directory(name) / f'frame_{scale:g}.npz') as z:
        return dict(z)


def prepare(name):
    folder = directory(name)
    data = fit.inputs(name)
    net = original(name)
    source = basal.reference(name)
    fields = {}
    for scale in SCALES:
        path = folder / f'frame_{scale:g}.npz'
        if not path.exists():
            log(name, 'Estimating principal directions at', scale)
            field = curv.surface_frame(net.geometry.surface, data['normals'], scale)
            np.savez_compressed(path, **field)
        fields[scale] = frame(name, scale)
    table = curv.shape_samples(net, fields)
    table.to_csv(folder / 'shape.csv', index=False)
    meta = dict(partition=source['partition'], initial=source['initial'], model=data['model'],
                total_cells=len(net.cells), scales=SCALES)
    (folder / 'baseline.json').write_text(json.dumps(meta, indent=2))
    log(name, 'Baseline', meta['total_cells'], 'cells')
    path = folder / 'bands.npz'
    if not path.exists():
        vol, field, grid = tissue.source.previous.inputs(name)
        bands = saddle.sample_bands(dict(sample_xyz=data['mesh'].v, normals=data['normals']),
                                    vol, field, grid)
        np.savez_compressed(path, bands=bands)
        log(name, 'Depth bands', np.isfinite(bands).mean(0))


def calibrate():
    tables = []
    for name in NAMES:
        table = pd.read_csv(directory(name) / 'shape.csv')
        for scale, sub in table.groupby('scale'):
            table.loc[sub.index, ['dx','dy','dz']] = frame(name, scale)['direction'][sub.vertex]
        tables.append(table.assign(organoid=name))
    cv = curv.cross_validate(pd.concat(tables, ignore_index=True))
    cv.to_csv(OUT/'calibration.csv', index=False)
    return cv

INIT = {
    'original': curv.Initialization('round', 0., 0., 0., 0.),
    'spacing': curv.Initialization(spacing=1., smoothing=0., size=0., merge=0.),
    'diffusion': curv.Initialization(spacing=0., smoothing=1., size=0., merge=0.),
    'full': curv.Initialization(),
    'strong': curv.Initialization('tapered', 1.3, 1., .7, 1.),
    'moderate': curv.Initialization('tapered', .55, .7, .30, .65),
    'confirmed': curv.Initialization(verify_seeds=True),
    'selective': curv.Initialization('tapered', .85, .85, .45, .6, verify_seeds=True),
}


def calibration(name, model):
    table = pd.read_csv(OUT/'calibration.csv')
    return table.loc[(table.organoid==name) & (table.scale==2) & (table.model==model),'slope'].iloc[0]


def partition(name, variant):
    if variant=='original':
        return Path(basal.reference(name)['partition'])
    return directory(name)/variant/'partition.npz'


def watershed(name, choices=None):
    from dataclasses import asdict
    f = frame(name, 2)
    s = bcat.SurfaceGraph(fit.inputs(name)['mesh'])
    with np.load(partition(name,'original')) as z:
        data = dict(z)
    for variant in (choices or INIT):
        file = partition(name, variant)
        if file.exists():
            continue
        file.parent.mkdir(exist_ok=True, parents=True)
        p = INIT[variant]
        slope = calibration(name, p.model)
        ratio = curv.stretch(f['k'], p.model, slope)
        log(name, 'Starting', variant)
        init = curv.initialize(s, data, f, ratio, p)
        np.savez_compressed(file, **init)
        (file.parent/'config.json').write_text(json.dumps(dict(**asdict(p), slope=slope),indent=2))
        log(name, variant, 'basins', init['fitted'].max()+1)


def measure(name, s):
    from organograph.segmentation import curvature_validation as validation
    path = directory(name)/'sites.npz'
    if not path.exists():
        with np.load(partition(name,'original')) as z, np.load(directory(name)/'bands.npz') as bands:
            values = np.column_stack((z['normalized_excess'], bands['bands'][:,-1]))
        sites = validation.ridges(s, fit.inputs(name)['normals'], values)
        np.savez_compressed(path, sites=sites)
    return validation.Alignment(s, frame(name,2), np.load(path)['sites'])


def assess(name, choices=None):
    from organograph.segmentation import curvature_validation as validation
    s = bcat.SurfaceGraph(fit.inputs(name)['mesh'])
    metric = measure(name, s)
    stats = []
    for variant in (choices or INIT):
        with np.load(partition(name, variant)) as z:
            for stage in ('watershed','merged','fitted'):
                labels = z[stage]
                xyz, length = validation.boundary_samples(s, labels)
                frame_stats, _ = metric.evaluate(xyz, length)
                area = np.bincount(labels[labels>=0], weights=s.area[labels>=0])
                stats.append(frame_stats.assign(variant=variant, stage=stage, organoid=name,
                            seeds=len(z['seeds']), basins=len(area), tiny=(area<12.).sum()))
    result = pd.concat(stats,ignore_index=True)
    result.to_csv(directory(name)/'watershed.csv', index=False)
    return result


POLYGONS = {'geometry': 'original', 'guarded': 'confirmed', 'open': 'full'}


def set_metric(net, name, model='product', strength=1.):
    f = frame(name,2)
    ratio = curv.stretch(f['k'], model, calibration(name, model))
    prior = curv.ShapeMetric(net.geometry.surface, f, ratio, strength)
    # Evaluate anchors before optimizer trials can recycle temporary corner IDs.
    for c in net.cells:
        prior(net,c)
    net.shape_metric = prior


def polygons(name, variants=None):
    """Fit the same stage 14 topology engine with different initial labels and shape costs."""
    from organograph.segmentation import bcat_polygons as poly, joint_fit
    mesh = fit.inputs(name)['mesh']
    for variant in (variants or POLYGONS):
        path = directory(name)/variant
        path.mkdir(exist_ok=True,parents=True)
        if (path/'network.npz').exists():
            continue
        log(name, 'Begin',variant)
        source = POLYGONS[variant]
        file = partition(name, source)
        p = poly.PolygonParameters(geometry_weight=.45, side_penalty=5., proposals_to_refine=1)
        if not (path/'straight.npz').exists():
            with np.load(file) as z:
                init = dict(surface=bcat.SurfaceGraph(mesh), fitted=z['fitted'], evidence=dict(z))
            net,_ = poly.network_from_partition(init,p)
            net.set_area_targets()
            set_metric(net,name)
            fit.save_network(net,path/'seeds.npz')
            log(name, variant, 'initial', len(net.cells), 'omitted', net.omitted[:5])
            history = net.optimize()
            pd.DataFrame(history).to_csv(path/'optimization.csv', index=False)
            fit.save_network(net,path/'straight.npz')
        else:
            net = fit.restore(path/'straight.npz',file,mesh)
            set_metric(net,name)
        log(name, variant, 'straight')
        net, decisions = poly.improve_topology(net)
        decisions.to_csv(path/'proposals.csv',index=False)
        joint_fit.validate_geometry(net)
        joint_fit.validated_index(net)
        fit.save_network(net,path/'network.npz')
        log(name,variant, 'completed',len(net.cells))
        del net


def network(name,variant,stage='network'):
    if variant=='original':
        return original(name,stage)
    net = fit.restore(directory(name)/variant/(stage+'.npz'),partition(name,POLYGONS[variant]),
                      fit.inputs(name)['mesh'])
    set_metric(net,name)
    return net


def reference_folder(name):
    """Freeze the saved notebook 31 reference for comparisons."""
    manifest = tissue.OUT/'study_3465b9f40cb69e'/'manifest.json'
    if manifest.exists():
        folder = Path(json.loads(manifest.read_text())['folders'][name])
        if (folder/'nuclei.csv').exists():
            return folder
    return Path(tissue.one(name,'auto')['final']['basal']['folder'])


def audit(name, variants=None):
    from organograph.segmentation import curvature_validation as validation
    positions = pd.read_csv(reference_folder(name)/'nuclei.csv').query('valid')[list('xyz')].values
    metric = measure(name, bcat.SurfaceGraph(fit.inputs(name)['mesh']))
    frames = []
    for key in (variants or ['original',*POLYGONS]):
        path = directory(name)/key
        path.mkdir(exist_ok=True, parents=True)
        for stage in ('straight','network'):
            file = path/(stage+'_audit.csv')
            if not file.exists():
                net = network(name,key,stage)
                log(name,key,stage,len(net.cells))
                summary, edges, cells = validation.network_scores(net,metric,positions)
                edges.to_csv(path/(stage+'_edges.csv'), index=False)
                cells.to_csv(path/(stage+'_cells.csv'), index=False)
                summary.assign(stage=stage, variant=key, organoid=name).to_csv(file,index=False)
                del net
            frames.append(pd.read_csv(file))
    pd.concat(frames, ignore_index=True).to_csv(directory(name)/'polygons.csv', index=False)


ALIGNMENT = {
    # source, estimator, near-band share
    'independent': ('guarded', ma.Parameters(joint=False,adaptive=False), 0.),
    'joint': ('guarded', ma.Parameters(adaptive=False), 0.),
    'adaptive': ('guarded', ma.Parameters(), 0.),
    'mixed': ('guarded', ma.Parameters(), .35),
    'flexible': ('guarded', ma.Parameters(anchor=.065,coupling=.05,iterations=3), .25),
    'baseline_align': ('original', ma.Parameters(), .35),
    'open_align': ('open', ma.Parameters(), .35),
    'crests': ('guarded', ma.Parameters(crest_only=True), 0.),
}


def image(name, mix=0.):
    with np.load(partition(name,'original')) as z:
        field = z['normalized_excess']
    with np.load(directory(name)/'bands.npz') as z:
        near = z['bands'][:,:3]
    x = np.nansum(near,1)/np.isfinite(near).sum(1).clip(1)
    return np.where(np.isfinite(near).sum(1)>=2, (1-mix)*field+mix*x, field)


def align(name, variants=None):
    """Preserve each round, including transient deteriorations and all offset profiles."""
    from dataclasses import asdict
    path = directory(name)
    metric = measure(name, bcat.SurfaceGraph(fit.inputs(name)['mesh']))
    frames = []
    variant,net = None,None
    for key in (variants or ALIGNMENT):
        src,p,mix = ALIGNMENT[key]
        sub = path/key
        sub.mkdir(exist_ok=True,parents=True)
        if not (sub/'scores.csv').exists():
            if src!=variant:
                net = network(name,src)
                variant = src
            settings = dict(source=src, mix=mix, parameters=asdict(p))
            (sub/'config.json').write_text(json.dumps(settings, indent=2))
            scores = []
            for i,(current,profile) in enumerate(ma.fit(net,image(name,mix),p),1):
                prefix = sub/f'round{i}'
                fit.save_network(current,prefix.with_suffix('.npz'))
                np.savez_compressed(sub/f'profiles{i}.npz',**profile)
                df,edges = metric.evaluate(*val.curves(current))
                edges.to_csv(sub/f'edges{i}.csv',index=False)
                scores.append(df.assign(variant=key, stage=f'round{i}', organoid=name))
                log(name, key, i, *df[df.group=='all'].harmonic.round(4))
            pd.concat(scores,ignore_index=True).to_csv(sub/'scores.csv',index=False)
            del current
        frames.append(pd.read_csv(sub/'scores.csv'))
    pd.concat(frames,ignore_index=True).to_csv(path/'alignment.csv',index=False)


def aligned(name, key, iteration=None, *, reference=None):
    variant,p,_ = ALIGNMENT[key]
    file = directory(name)/key/f'round{iteration or p.iterations}.npz'
    if reference is not None:
        # Alignment keeps topology and triangle charts fixed. Reuse them to
        # avoid allocating thousands of identical triangulations per control.
        net = reference.clone()
        with np.load(file) as z:
            assert sorted(net.used_corners())==list(z['ids'])
            for k,xyz,uv in zip(z['ids'],z['xyz'],z['coordinates']):
                net.xyz[k],net.coordinates[k] = xyz,uv
        return net
    net = fit.restore(file,partition(name,POLYGONS.get(variant,variant)),fit.inputs(name)['mesh'])
    if variant!='original':
        set_metric(net,name)
    return net


def displaced(name, methods=None):
    """Compare methods against the identical damaged and undamaged mesh copies."""
    source = network(name,'guarded')
    metric = measure(name, source.geometry.surface)
    net, selected = val.displace(source,metric)
    path = directory(name)/'displaced'
    path.mkdir(exist_ok=True,parents=True)
    fit.save_network(net,path/'start.npz')
    start = val.displacement_errors(source,net,selected).rename(columns={'error_um':'initial_um'})
    start['group'] = curv.strata(start.K)
    records = []
    for key in (methods or ('independent','adaptive','mixed','flexible','crests')):
        file = path/(key+'.csv')
        if not file.exists():
            _,p,mix = ALIGNMENT[key]
            rows = []
            for i,(current,_) in enumerate(ma.fit(net,image(name,mix),p),1):
                clean = aligned(name,key,i,reference=source)
                frame = val.displacement_errors(source,current,selected)
                frame['clean_um'] = val.displacement_errors(source,clean,selected).error_um
                frame['residual_um'] = val.displacement_errors(clean,current,selected).error_um
                frame = frame.merge(start, on=['i','j','K']).assign(iteration=i,variant=key,organoid=name)
                rows.append(frame)
                fit.save_network(current,path/f'{key}_{i}.npz')
                log(name, key, i, *frame[['initial_um','error_um','clean_um','residual_um']].median().round(3))
                del clean
            pd.concat(rows,ignore_index=True).to_csv(file,index=False)
        records.append(pd.read_csv(file))
    pd.concat(records,ignore_index=True).to_csv(path/'summary.csv',index=False)


TRACKING = {
    'field': None,
    'fixed': wt.Tracking(),
    'wide': wt.Tracking(window=8, spring=.003),
    'tilt': wt.Tracking(window=8, spring=.003, turn=.06),
    'damped': wt.Tracking(window=7, spring=.005, tension=.12, turn=.08, gain=.35),
}


def tracking(name):
    old = tissue.one(name,'auto')['final']
    ref = pd.read_csv(reference_folder(name)/'nuclei.csv')
    np.testing.assert_array_equal(old['basal']['nuclei'].assigned_patch,ref.assigned_patch)
    np.testing.assert_allclose(old['basal']['nuclei'][list('xyz')],ref[list('xyz')])
    sample = wt.pairs(old,frame(name,2)['k'].prod(1))
    path = directory(name)/'tracking'
    path.mkdir(exist_ok=True,parents=True)
    sample.to_csv(path/'pairs.csv',index=False)
    vol,field,grid = tissue.source.previous.inputs(name)
    results = []
    for side,other,sign in [('basal','apical',1),('apical','basal',-1)]:
        source,target = old[side],old[other]
        pos,axis = map(np.array,zip(*[wt.midpoint(source['segments'][source['segment_edge']==e])
                                    for e in sample[side]]))
        geometry = wt.guide(pos,axis,target['sample_xyz'],vol,field,grid,sign)
        slab = wt.sample(geometry,vol)
        np.savez_compressed(path/(side+'_slab.npz'),slab=slab,**dict(zip(('xyz','d','n','length'),geometry)))
        for key,p in TRACKING.items():
            for omitted in (True,False):
                route = wt.follow(slab,geometry[-1],p,omit=omitted) if p else (np.zeros(slab.shape[:2]),)*3
                df, raw = wt.describe(geometry,route,target,sample[other],vol)
                results.append(pd.concat([sample,df],axis=1).assign(
                    source=side, variant=key, omitted=omitted, organoid=name))
                if not omitted:
                    np.savez_compressed(path/f'{side}_{key}.npz',**raw)
                    log(name, side, key, df.live.sum(),len(df),df.hit.sum(),round(df.gap_um.median(),3))
    pd.concat(results,ignore_index=True).to_csv(path/'summary.csv',index=False)


REENTRY = dict(TRACKING,
               fast_turn=wt.Tracking(window=9,spring=.0015,turn=.025,tension=.055),
               balanced=wt.Tracking(window=8,spring=.002,turn=.095,tension=.085,gain=.2))


def retrack(name):
    old = tissue.one(name,'auto')['final']
    path = directory(name)/'tracking'
    sample = pd.read_csv(path/'pairs.csv')
    vol,field,grid = tissue.source.previous.inputs(name)
    results = []
    for side,other,sign in [('basal','apical',1),('apical','basal',-1)]:
        source,target = old[side],old[other]
        pos,axis,normal = wt.edge_seeds(source,sample[side])
        geometry, depth = wt.enter(pos,axis,-sign*normal,target['sample_xyz'],vol,field,grid,sign)
        slab = wt.sample(geometry,vol)
        np.savez_compressed(path/(side+'_entered.npz'),slab=slab,entry=depth,
                            **dict(zip(('xyz','d','n','length'),geometry)))
        for key,p in REENTRY.items():
            for omitted in (True,False):
                route = wt.follow(slab,geometry[-1],p,omit=omitted) if p else (np.zeros(slab.shape[:2]),)*3
                for extended in ([True] if omitted else [False,True]):
                    geom, extra = wt.extend(geometry,route,target['sample_xyz']) if extended else (geometry,0.)
                    df, raw = wt.describe(geom,route,target,sample[other],vol)
                    results.append(pd.concat([sample,df],axis=1).assign(
                        source=side, variant=key, omitted=omitted, extended=extended, entry=depth,
                        extra=extra, organoid=name))
                    if not omitted and extended:
                        np.savez_compressed(path/f'{side}_{key}_entered.npz',**raw)
                        log(name, side, key, df.live.sum(),len(df),df.hit.sum(),round(df.gap_um.median(),3))
    pd.concat(results,ignore_index=True).to_csv(path/'entries.csv',index=False)


def guides(name, variant='guarded'):
    """Only unlabelled target geometry, the volume and direction field enter here."""
    import run_bcat_apical_polygons as apical
    file = directory(name)/variant/'guides.npz'
    if file.exists():
        return
    with np.load(apical.inputs(name)[1]) as z:
        target = z['sample_xyz']
    net = network(name,variant)
    log(name, 'Tracing lateral walls',len(net.edges()))
    data = wt.basal_guides(net,target,*tissue.source.previous.inputs(name),REENTRY['balanced'])
    np.savez_compressed(file,**data)
    log(name, 'Guides', len(data['length']),data['reached'].mean(),data['confidence'].mean())


def save_curves(net, file):
    """Preserve exact on-triangle curves in a compact companion to the original network."""
    contours = {k:net.edge_line(k) for k in net.saved_curves if k in net.edges()}
    if contours:
        np.savez_compressed(file, edges=np.asarray(list(contours)),
                            counts=[len(c[0]) for c in contours.values()],
                            segments=np.concatenate([c[0] for c in contours.values()]),
                            faces=np.concatenate([c[1] for c in contours.values()]))


def load_curves(net, file):
    if file.exists():
        with np.load(file) as z:
            stop = np.cumsum(z['counts'])[:-1]
            for key,curve,faces in zip(z['edges'],np.split(z['segments'],stop),np.split(z['faces'],stop)):
                net.saved_curves[tuple(key)] = curve,faces
    return net


FUSION = {'profile': 0., 'light': .45, 'tracked': 1.4}


def fusion(name):
    """A common optimizer for the volume contribution and two allowed bend limits."""
    from dataclasses import replace
    path = directory(name)
    source = network(name,'guarded')
    field = image(name,.20)
    metric = measure(name, source.geometry.surface)
    with np.load(path/'guarded'/'guides.npz') as z:
        tracks = dict(z)
    p = ma.Parameters(anchor=.082, coupling=.065, iterations=2)
    frames = []
    for key,weight in FUSION.items():
        dest = path/key
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'scores.csv').exists():
            records = []
            for i,(net,details) in enumerate(ma.fit(source,field,p,guides=tracks,influence=weight),1):
                fit.save_network(net,dest/f'round{i}.npz')
                np.savez_compressed(dest/f'profiles{i}.npz',**details)
            for bend in (0., .32, .62):
                candidate,changes = ma.bend(net,field,replace(p,bend=bend))
                tag = f'bend{bend:g}'
                if changes:
                    pd.DataFrame(changes).to_csv(dest/(tag+'.csv'),index=False)
                    save_curves(candidate,dest/(tag+'.npz'))
                df,edges = metric.evaluate(*val.curves(candidate))
                edges.to_csv(dest/(tag+'_edges.csv'),index=False)
                records.append(df.assign(variant=key, stage=tag, organoid=name, changes=len(changes)))
                log(name,key,bend,len(changes),*df[df.group=='all'].harmonic.round(4))
            pd.concat(records,ignore_index=True).to_csv(dest/'scores.csv',index=False)
        frames.append(pd.read_csv(dest/'scores.csv'))
    pd.concat(frames,ignore_index=True).to_csv(path/'fusion.csv',index=False)


def fused(name, variant, bend=0., reference=None):
    path = directory(name)/variant
    if reference is None:
        net = fit.restore(path/'round2.npz',partition(name,'confirmed'),fit.inputs(name)['mesh'])
        set_metric(net,name)
    else:
        net = reference.clone()
        with np.load(path/'round2.npz') as z:
            for k,xyz,uv in zip(z['ids'],z['xyz'],z['coordinates']):
                net.xyz[k],net.coordinates[k] = xyz,uv
    return load_curves(net,path/f'bend{bend:g}.npz')


def channels(name):
    with np.load(directory(name)/'bands.npz') as z:
        return np.column_stack((image(name),z['bands'][:,:3]))


def hidden(name):
    net = network(name,'guarded')
    table = ct.challenge(net, channels(name), frame(name,2)['k'].prod(1))
    table.to_csv(directory(name)/'hidden_extra.csv',index=False)
    table[table.method.isin(['shape','ordinary','directional','depth'])].to_csv(
        directory(name)/'hidden.csv',index=False)
    log(name,table.groupby('method').hit.sum().to_dict())


def assignment(name, mode='off', variant='light'):
    """Replay the existing registered nucleus cloud and basal stages 14–20."""
    from organograph.segmentation import joint_evidence, joint_fit, joint_splits
    ref = basal.reference(name)
    decision = tissue.source.register(name,mode,None)
    log(name,decision.registration.label)
    original_info = basal.run(name,decision.registration) if decision.registration.enabled else ref
    folder = directory(name)/variant/('assignment_'+mode)
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/'stages.json'
    if file.exists():
        return json.loads(file.read_text())
    source = Path(original_info['evidence'])
    info = dict(original_info, folder=str(folder), initial=str(folder/'initial.npz'),
                partition=str(partition(name,'confirmed')), registration=decision.registration.metadata())
    if not (folder/'summary.csv').exists():
        table = pd.read_csv(source.with_suffix('.csv'),float_precision='round_trip')
        with np.load(source) as z:
            ev = joint_evidence.Evidence(table,z['cloud'])
        net = fused(name,variant)
        if variant=='supported':
            options = pd.read_csv(directory(name)/variant/'dividers.csv')
            threshold = json.loads((directory(name)/'repaired/settings.json').read_text())['threshold']
            net,changes = ct.repair(net,channels(name),options,threshold,ev.ref[ev.valid])
            changes.to_csv(folder/'veto.csv',index=False)
            log(name,changes.accepted.sum(),'supported partitions')
        fit.save_network(net,folder/'initial.npz')
        joint_fit.validate_geometry(net)
        obs = fit.manifest('bcat_nucleus_motion')['records'][name]['observations']
        fit.optimize(name,net,ev,obs,folder,joint_fit.JointParameters(**ref['parameters']),
                     joint_splits.SplitParameters(**ref['split_parameters']),log)
        del net,ev
    out = basal.crowded.run_one(info,basal.crowded.crowding.CrowdingParameters(**ref['crowding_parameters']))
    out = basal.review.run_one(out)
    file.write_text(json.dumps(out,indent=2))
    return out


def paired(name, mode='off', variant='light'):
    """Rebuild layers, conditional apical splits and stages 28–31 from this basal result."""
    info = assignment(name,mode,variant)
    path = Path(info['folder'])/'paired.json'
    result = tissue.one(name,mode,basal_info=info)
    folders = {k:str(result[k]['basal']['folder']) for k in ('prelocal','start','final')}
    folders['apical'] = str(result['final']['apical']['folder'])
    path.write_text(json.dumps(folders,indent=2))
    log(name,variant,mode,'complete',folders['final'])
    return result



def inspect_dividers(name):
    """One proposal per existing patch, including plausible negative controls."""
    net = fused(name,'light')
    df = ct.survey(net,channels(name))
    df.to_csv(directory(name)/'dividers.csv',index=False)
    log(name,len(df),df.score.quantile([.50,.90,.97,.99]).to_dict())



TEMPERATURES = {'narrow': (.035,0), 'smooth': (.075,0), 'broad': (.15,0), 'interior': (.075,2)}


def closure(name):
    """Compare modes, local conditional means and a round trip, without target labels."""
    old = tissue.one(name,'auto')['final']
    path = directory(name)/'tracking'
    sample = pd.read_csv(path/'pairs.csv')
    vol,field,grid = tissue.source.previous.inputs(name)
    results = []
    p = REENTRY['balanced']
    for side,other,sign in [('basal','apical',1),('apical','basal',-1)]:
        source,target = old[side],old[other]
        with np.load(path/(side+'_entered.npz')) as z:
            geom = tuple(z[k] for k in ('xyz','d','n','length'))
            slab,depth = z['slab'],z['entry']
        for key,(temp,trim) in dict(balanced=(0.,0),**TEMPERATURES).items():
            for omitted in (True,False):
                if temp:
                    route,spread = wt.posterior(slab,geom[-1],p,temperature=temp,omit=omitted,trim=trim)
                else:
                    route = wt.follow(slab,geom[-1],p,omit=omitted)
                    spread = np.zeros_like(slab[:,:,0,0])+np.nan
                geometry, extra = wt.extend(geom,route,target['sample_xyz'])
                df, raw = wt.describe(geometry,route,target,sample[other],vol)
                if not omitted:
                    cycle = wt.reciprocal(geometry,route,source['sample_xyz'],vol,field,grid,sign,p)
                    for k in ('return_um','across_um','reverse_steps'):
                        df[k] = cycle[k]
                    df['spread'] = spread[np.arange(len(df)),geom[-1]]
                    np.savez_compressed(path/f'{side}_{key}_cycle.npz',**raw,spread=spread,**cycle)
                    log(name, side, key, df.hit.sum(),round(df.gap_um.median(),3),
                        round(df.return_um.median(),3))
                results.append(pd.concat([sample,df],axis=1).assign(
                    source=side, variant=key, omitted=omitted, entry=depth,
                    extra=extra, organoid=name))
    pd.concat(results,ignore_index=True).to_csv(path/'closure.csv',index=False)



# Explicitly separate route tuning from the unused sides in each organoid.
ROUTES = dict(interior=(.075,2), trim1=(.075,1), trim3=(.075,3), trim4=(.075,4),
              trim5=(.075,5), sharp=(.035,2), soft=(.12,2), soft3=(.12,3), warm=(.20,3))


def routes(name, reserved=False):
    """Reserve edge pairs absent from both source and target tuning sets."""
    old = tissue.one(name,'auto')['final']
    path = directory(name)/'tracking'
    used = pd.read_csv(path/'pairs.csv')
    vol,field,grid = tissue.source.previous.inputs(name)
    if reserved:
        sample = wt.pairs(old,frame(name,2)['k'].prod(1),count=100000)
        sample = sample[~(sample.basal.isin(used.basal)|sample.apical.isin(used.apical))]
        sample = sample.drop_duplicates('apical').reset_index(drop=True)
        sample.to_csv(path/'reserved_pairs.csv',index=False)
    else:
        sample = used
    results = []
    for side,other,sign in [('basal','apical',1),('apical','basal',-1)]:
        source,target = old[side],old[other]
        pos,axis,normal = wt.edge_seeds(source,sample[side])
        geometry, depth = wt.enter(pos,axis,-sign*normal,target['sample_xyz'],vol,field,grid,sign)
        slab = wt.sample(geometry,vol)
        choices = CONFIRM if reserved else ROUTES
        for key,(temp,trim) in choices.items():
            for omitted in (True,False):
                spread = np.full(slab.shape[:2],np.nan)
                if temp:
                    route,spread = wt.posterior(slab,geometry[-1],REENTRY['balanced'],
                                              temperature=temp,omit=omitted,trim=trim)
                else:
                    route = wt.follow(slab,geometry[-1],REENTRY[key],omit=omitted)
                geom, extra = wt.extend(geometry,route,target['sample_xyz'])
                df, raw = wt.describe(geom,route,target,sample[other],vol)
                if not omitted and reserved:
                    cycle = wt.reciprocal(geom,route,source['sample_xyz'],vol,field,grid,sign,REENTRY['balanced'])
                    df['return_um'] = cycle['return_um']
                    df['spread'] = spread[np.arange(len(df)),geom[-1]]
                    np.savez_compressed(path/f'{side}_{key}_reserved.npz',**raw,spread=spread,**cycle)
                if not omitted and not reserved:
                    np.savez_compressed(path/f'{side}_{key}_trial.npz',**raw,spread=spread)
                results.append(pd.concat([sample,df],axis=1).assign(
                    source=side, variant=key, omitted=omitted, entry=depth,
                    extra=extra, organoid=name))
                if not omitted:
                    log(name, side, key, len(df),df.hit.sum(),round(df.gap_um.median(),3))
    pd.concat(results,ignore_index=True).to_csv(path/('reserved.csv' if reserved else 'routes.csv'),index=False)



# Frozen before opening the unused pairs. Avoid per-organoid parameter changes.
CONFIRM = dict(fixed=(0.,0),balanced=(0.,0),interior=(.075,2))


def confirm(name):
    routes(name,reserved=True)


def repair(name):
    """Use support in the other two organoids to calibrate a conservative split gate."""
    from organograph.segmentation import joint_fit
    dest = directory(name)/'repaired'
    dest.mkdir(exist_ok=True,parents=True)
    table = pd.read_csv(directory(name)/'dividers.csv')
    quantiles = []
    for sample in NAMES:
        if sample!=name:
            controls = pd.read_csv(directory(sample)/'dividers.csv')
            quantiles.append(controls.loc[ct.controls(controls),'score'].quantile(.98))
    threshold = np.mean(quantiles)
    hidden = pd.read_csv(directory(name)/'hidden_extra.csv').query("method=='regular'")
    held = ct.accept(hidden,threshold)
    net = fused(name,'light')
    log(name,'split threshold',threshold)
    candidate, decisions = ct.repair(net,channels(name),table,threshold)
    decisions.to_csv(dest/'decisions.csv',index=False)
    joint_fit.validate_geometry(candidate)
    joint_fit.validated_index(candidate)
    fit.save_network(candidate,dest/'round2.npz')
    out = dict(threshold=threshold, accepted=int(decisions.accepted.sum()),
               negative=int(ct.controls(table).sum()),
               strong_score=int(((table.score>=threshold)&ct.controls(table)).sum()),
               hidden_proposed=int(held.sum()),hidden_hit=int(hidden.hit[held].sum()))
    log(name,out)
    (dest/'settings.json').write_text(json.dumps(out,indent=2))
    positions = pd.read_csv(reference_folder(name)/'nuclei.csv').query('valid')[list('xyz')].values
    metric = measure(name, net.geometry.surface)
    reports = []
    for tag,n in [('before',net),('after',candidate)]:
        summary,edges,cells = val.network_scores(n,metric,positions)
        reports.append(summary.assign(stage=tag))
        edges.to_csv(dest/(tag+'_edges.csv'),index=False)
        cells.to_csv(dest/(tag+'_patches.csv'),index=False)
    pd.concat(reports).to_csv(dest/'scores.csv',index=False)



def record(name,folder,variant=None):
    """Read an exported network with its actual original partition and measured table."""
    folder = Path(folder)
    data = tissue.source.previous.two.load(folder)
    baseline = basal.reference(name)
    info = json.loads((directory(name)/variant/'assignment_auto/stages.json').read_text()) if variant else baseline
    mesh = fit.inputs(name)['mesh']
    pairs = data.pop('pairs')
    data.update(folder=folder,mesh=mesh,sample_xyz=mesh.v,sample_faces=mesh.f,
                projected_xyz=data['nuclei'][list('xyz')].values,view_joint_filtered=image(name))
    return dict(info=info,basal=data,apical=dict(pairs=pairs))


def reference(name):
    """Reconstruct the physical notebook 31 reference without re-estimating positions."""
    return record(name,reference_folder(name))


def late_net(name,variant=None):
    folder = reference_folder(name)
    if variant:
        p = directory(name)/variant/'assignment_auto/paired.json'
        folder = Path(json.loads(p.read_text())['final'])
    result = record(name,folder,variant)
    net = tissue.local.restore(result)
    set_metric(net,name)
    for k in net.used_corners():
        net.node_charts[k] = net.geometry.chart(net.xyz[k],net.node_limits[k]+2.5)
    return net, result


def refine_tracks(name,source='guarded'):
    import run_bcat_apical_polygons as apical
    path = directory(name)/source
    path.mkdir(exist_ok=True,parents=True)
    file = path/'posterior.npz'
    if file.exists():
        return
    with np.load(apical.inputs(name)[1]) as z:
        target = z['sample_xyz']
    if source=='guarded':
        net = network(name,'guarded')
    else:
        net,_ = late_net(name,None if source=='reference' else source)
    temp,trim = CONFIRM['interior']
    log(name,source,'Tracing from',len(net.edges()),'sides')
    data = wt.basal_guides(net,target,*tissue.source.previous.inputs(name),REENTRY['balanced'],
                          temperature=temp,trim=trim)
    np.savez_compressed(file,**data)
    log(name,source,len(data['length']),data['reached'].mean(),data['confidence'].mean())



# All variants operate on exactly the same measured projections, without edits to topology.
POLISH = {
    # share of narrow bands, influence of trajectories, compactness
    'local': (0.,0.,0.),
    'gentle': (.12,.54,.35),
    'sheets': (.12,.90,0.),
    'rounder': (.12,.54,1.8),
    'braced': (.10,.40,1.),
    'surface': (.04,.15,.65),
    'projected': (.10,.40,1.),
    'balanced': (.10,.40,1.8),
    'crests': (.10,.40,1.8),
    'isotropic': (.10,.40,1.8),
    'extended': (.10,.40,1.8),
    'no_tracks': (.10,0.,1.8),
    'long': (.10,.40,1.8),
}

ITERATIONS = {'extended':4,'long':8}


def save_stage(net, folder, metric, samples, tag):
    """Archive each side, patch and surface sample separately from the input reference."""
    from organograph.plotting.curvature_review import traces
    folder.mkdir(exist_ok=True,parents=True)
    stats,edges,cells = val.network_scores(net,metric)
    counts = samples.containing_patch.value_counts()
    cells['occupancy'] = cells.patch.map(counts).fillna(0).astype(int)
    cells['q'] = [net.cell_shape(c)['shape_index'] for c in cells.patch]
    cells['assigned'] = cells.patch.isin(samples.assigned_patch)
    all_curves = traces(net)
    np.savez_compressed(folder/'segments.npz',**all_curves)
    near = basal.paths.near_edges(samples[list('xyz')].values,all_curves['segments'])
    stats = stats.assign(near_edge=int(near.sum()),q90=cells.q.quantile(.9),stage=tag)
    edges.to_csv(folder/'edges.csv',index=False)
    cells.to_csv(folder/'patches.csv',index=False)
    stats.to_csv(folder/'scores.csv',index=False)
    log(tag,'near',near.sum(),'q90',round(cells.q.quantile(.9),3),
        'all',*stats[stats.group=='all'].harmonic.round(4))
    return stats


def polish(name, source='reference', choices=None):
    """Refine the original or a rebuilt final fit with the same ownership constraints."""
    path = directory(name)/source
    net,result = late_net(name,None if source=='reference' else source)
    metric = measure(name,net.geometry.surface)
    samples = result['basal']['nuclei'].query('valid')
    with np.load(path/'posterior.npz') as z:
        guide = dict(z)
    stats = [save_stage(net,path/'start',metric,samples,'start')]
    for key in (choices or POLISH):
        dest = path/key
        if not (dest/'arcs/scores.csv').exists():
            log(name,source,'polish',key)
            mix,influence,penalty = POLISH[key]
            project = key in ('projected','balanced','crests','isotropic','extended','no_tracks','long')
            protect = project or key in ('braced','surface')
            if key=='isotropic':
                net.shape_metric = None
            elif net.shape_metric is None:
                set_metric(net,name)
            guard = ma.PreserveOwners(net,samples[list('xyz')].values,samples.containing_patch.values,
                                      min_edge=.80 if protect else 0.,project=project)
            p = ma.Parameters(anchor=.082,coupling=.065,iterations=ITERATIONS.get(key,2),compactness=penalty,
                              protect_peaks=True,bend=.32,brace=.55 if protect else 0.,
                              crest_only=key=='crests')
            field = image(name,mix)
            for i,(trial,details) in enumerate(ma.fit(net,field,p,guides=guide,influence=influence,
                                                     guard=guard),1):
                tag = dest/f'step{i}'
                guard.validate(trial)
                save_stage(trial,tag,metric,samples,key+str(i))
                fit.save_network(trial,tag/'network.npz')
                save_curves(trial,tag/'curves.npz')
                np.savez_compressed(tag/'profiles.npz',**details)
            bent,edits = ma.bend(trial,field,p)
            decisions = guard.check_bends(trial,bent,edits)
            tag = dest/'arcs'
            tag.mkdir(exist_ok=True,parents=True)
            pd.DataFrame(decisions).to_csv(tag/'bends.csv',index=False)
            save_curves(bent,tag/'curves.npz')
            save_stage(bent,tag,metric,samples,key+'_arcs')
    for key in POLISH:
        dest = path/key
        if (dest/'arcs/scores.csv').exists():
            steps = sorted(dest.glob('step*/scores.csv'))+[dest/'arcs/scores.csv']
            stats.extend(pd.read_csv(file) for file in steps)
    pd.concat(stats,ignore_index=True).to_csv(path/'polish.csv',index=False)



def unpaired(name):
    """Saddle-enriched check outside the paired correspondence study, including short sides."""
    from scipy.spatial import cKDTree
    import run_bcat_apical_polygons as apical
    path = directory(name)/'tracking'
    used = pd.concat([pd.read_csv(path/f) for f in ('pairs.csv','reserved_pairs.csv')])
    b = reference(name)['basal']
    edges = b['edges'].loc[lambda t:~t.edge_id.isin(used.basal)].copy()
    pos,axis,normal = wt.edge_seeds(b,edges.edge_id)
    k = frame(name,2)['k'].prod(1)[cKDTree(b['sample_xyz']).query(pos)[1]]
    # Use every withheld saddle plus an equal-sized random control without alignment labels.
    rnd = np.random.default_rng(515)
    out = np.flatnonzero(k>=-.001)
    subset = np.r_[np.flatnonzero(k<-.001),rnd.permutation(out)[:(k<-.001).sum()]]
    if not len(subset):
        raise ValueError('No unpaired saddle edges')
    rows = edges.assign(K=k).iloc[subset].reset_index(drop=True)
    with np.load(apical.inputs(name)[1]) as z:
        target = z['sample_xyz']
    vol,field,grid = tissue.source.previous.inputs(name)
    geom,depth = wt.enter(pos[subset],axis[subset],-normal[subset],target,vol,field,grid,1)
    slab = wt.sample(geom,vol)
    scores = []
    for key,(temp,trim) in CONFIRM.items():
        p = REENTRY['balanced' if temp else key]
        if temp:
            route,_ = wt.posterior(slab,geom[-1],p,temperature=temp,omit=True,trim=trim)
        else:
            route = wt.follow(slab,geom[-1],p,omit=True)
        geometry,extra = wt.extend(geom,route,target)
        df,data = wt.describe(geometry,route,None,None,vol)
        last = data['xyz'][np.arange(len(rows)),geom[-1]]
        contact = cKDTree(target).query(last)[0]<1.5
        scores.append(pd.concat([rows,df],axis=1).assign(
            contact=contact,variant=key,entry=depth,extra=extra,organoid=name))
        log(name,key,'unpaired',len(df),df.live.sum(),df.held.mean(),df.contrast.mean())
    pd.concat(scores,ignore_index=True).to_csv(path/'unpaired.csv',index=False)



def dim(name):
    """Repeat the geometric test after partial and strong local stripe attenuation."""
    net = network(name,'guarded')
    field,K = channels(name),frame(name,2)['k'].prod(1)
    reference = pd.read_csv(directory(name)/'hidden_extra.csv')
    rows = [reference.assign(strength=1.)]
    for strength in (.35,0.):
        result = ct.challenge(net,field,K,strength=strength)
        np.testing.assert_array_equal(result[['i','j']],reference[['i','j']])
        rows.append(result.assign(strength=strength))
        log(name,strength,result.groupby('method').hit.sum().to_dict())
    pd.concat(rows,ignore_index=True).to_csv(directory(name)/'dimmed.csv',index=False)



def junctions(name):
    """Stress-test short, centered dividers under the same known signal loss."""
    net = network(name,'guarded')
    field,K = channels(name),frame(name,2)['k'].prod(1)
    reference = pd.read_csv(directory(name)/'hidden_extra.csv').query("method=='regular'")
    rows = []
    for strength in (1.,.35,0.):
        result = ct.challenge(net,field,K,strength=strength,extra=True)
        for _,table in result.groupby('method'):
            np.testing.assert_array_equal(table[['i','j']],reference[['i','j']])
        rows.append(result.assign(strength=strength))
        log(name,strength,result.groupby('method').hit.sum().to_dict())
    pd.concat(rows,ignore_index=True).to_csv(directory(name)/'junctions.csv',index=False)



def supported(name):
    """Combine the refined paths, directional compactness and projected length bounds."""
    path = directory(name)/'supported'
    path.mkdir(exist_ok=True,parents=True)
    net = network(name,'guarded')
    with np.load(directory(name)/'guarded/posterior.npz') as z:
        guide = dict(z)
    p = ma.Parameters(anchor=.082,coupling=.065,iterations=2,compactness=1.,
                      protect_peaks=True,brace=.55)
    limit = ma.PreserveOwners(net,np.empty((0,3)),np.empty(0,int),min_edge=.80,project=True)
    for i,(trial,profiles) in enumerate(ma.fit(net,image(name,.1),p,guides=guide,influence=.4,
                                              guard=limit),1):
        fit.save_network(trial,path/f'round{i}.npz')
        np.savez_compressed(path/f'profiles{i}.npz',**profiles)
        log(name,'supported',i)
    # This survey is still blind to all nuclei.
    ct.survey(trial,channels(name)).to_csv(path/'dividers.csv',index=False)
    metric = measure(name,net.geometry.surface)
    stats,_ = metric.evaluate(*val.curves(trial))
    stats.to_csv(path/'before_veto.csv',index=False)



def export(name,source='reference',key='balanced',*,target=None,prior=None,iterations=None,mode='auto'):
    """Reload and re-audit a fixed-topology preview. Never update notebook 31."""
    from organograph.segmentation import joint_fit, bcat_polygons as poly
    two = tissue.source.previous.two
    path = directory(name)/source/key if target is None else target
    net,rec = late_net(name,None if source=='reference' else source) if prior is None else prior
    base = rec['basal']
    samples = base['nuclei']
    valid = samples[samples.valid]
    guard = ma.PreserveOwners(net,valid[list('xyz')].values,valid.containing_patch.values)
    with np.load(path/f'step{iterations or ITERATIONS.get(key,2)}'/'network.npz') as z:
        np.testing.assert_array_equal(z['ids'],net.used_corners())
        for k,pos,uv in zip(z['ids'],z['xyz'],z['coordinates']):
            net.xyz[k],net.coordinates[k] = pos,uv
    net.saved_curves.clear()
    load_curves(net,path/'arcs/curves.npz')
    joint_fit.validate_geometry(net)
    guard.validate(net)
    if guard.failures(net):
        raise ValueError('Reloaded output no longer satisfies length, shape or margin checks')
    # Comparisons of the exact segments guard against losing any bends on restoration.
    from organograph.plotting.curvature_review import traces
    with np.load(path/'arcs/segments.npz') as z:
        current = traces(net)
        np.testing.assert_allclose(z['segments'],current['segments'],atol=1.e-7)
        np.testing.assert_array_equal(z['segment_faces'],current['segment_faces'])
    data = poly.describe_network(net)
    p = data.pop('cells').rename(columns={'cell_id':'patch_id'})
    e = data['edges']
    old = base['edges'].set_index(['corner_a','corner_b'])
    prior = old.loc[pd.MultiIndex.from_frame(e[['corner_a','corner_b']])]
    np.testing.assert_array_equal(np.sort(e[['cell_a','cell_b']].values,axis=1),
                                  np.sort(prior[['cell_a','cell_b']].values,axis=1))
    e['weak'] = (e.support<.4)|(e.observed_fraction<.8)
    e['previous_length_um'] = prior.surface_length_um.to_numpy()
    bends = pd.read_csv(path/'arcs/bends.csv').set_index(['i','j']).bend_um
    e['bend_um'] = [bends.get((i,j),0.) for i,j in zip(e.corner_a,e.corner_b)]
    p['occupancy'] = p.patch_id.map(samples.containing_patch.value_counts()).fillna(0).astype(int)
    p['vacant'] = ~p.patch_id.isin(samples.assigned_patch)
    p['shape_index'] = [net.cell_shape(c)['shape_index'] for c in p.patch_id]
    p['surface_perimeter_um'] = p.patch_id.map(pd.concat(
        [e.groupby(col).surface_length_um.sum() for col in ('cell_a','cell_b')]).groupby(level=0).sum())
    np.testing.assert_allclose(p.surface_perimeter_um.sum(),2*e.surface_length_um.sum())
    if not (p.geometry_valid.all() and e.valid.all() and len(net.used_corners())-len(e)+len(p)==2):
        raise ValueError('Invalid or non-spherical final mesh')
    data.update(nuclei=samples,pairs=rec['apical']['pairs'],patches=p)
    dest = path/'review'
    two.save(dest,data,two.ARRAYS)
    export_meta = dict(source=str(base['folder']),partition=rec['info']['partition'],organoid=name,
                       variant=key,registration=mode,offset_xyz_um=samples[
                       ['offset_x_um','offset_y_um','offset_z_um']].iloc[0].to_list(),
                       area='Tangent-plane polygon through junctions',perimeter='On-mesh curve length',
                       support='Transverse strip on the junction chord')
    (dest/'source.json').write_text(json.dumps(export_meta,indent=2))
    log(name,source,key,len(p),len(e),sum(e.bend_um!=0),'curves checked')
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'export', 'supported', 'junctions', 'dim', 'unpaired', 'polish', 'refine_tracks', 'confirm', 'repair', 'routes', 'closure', 'inspect_dividers', 'paired', 'assignment', 'hidden', 'fusion', 'guides', 'retrack', 'tracking', 'displaced', 'align', 'audit', 'polygons', 'assess', 'watershed'])
    parser.add_argument('--names', nargs='+', default=NAMES, choices=NAMES)
    parser.add_argument('--mode', choices=['auto','off'], default='off')
    parser.add_argument('--variant', default='light', choices=['light','repaired','supported'])
    parser.add_argument('--source', choices=['reference','light','repaired','supported'],
                        help='Source of the late fit. Omit for initial guarded tracks or reference polygons.')
    args = parser.parse_args()
    for name in args.names:
        if args.stage in ('assignment','paired'):
            globals()[args.stage](name, args.mode, args.variant)
        elif args.stage=='polish':
            source = args.source or 'reference'
            polish(name,source,None if source=='reference' else ['balanced'])
        elif args.stage=='export' and args.source in ('reference',None):
            for key in ('balanced','extended','long'):
                export(name,key=key)
        elif args.stage in ('refine_tracks','export') and args.source:
            globals()[args.stage](name,args.source)
        else:
            globals()[args.stage](name)
    if args.stage=='prepare' and all((directory(n)/'shape.csv').exists() for n in NAMES):
        calibrate()
