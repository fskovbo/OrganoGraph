"""Refit the two measured surfaces with dense Bcat. All outputs have a new root."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import numpy as np
import pandas as pd

import run_bcat_signal as sig
import run_bcat_curvature as study
import run_bcat_apical_routes as routes
import run_bcat_refinement as refine
from organograph.segmentation import apical_polygons as ap, bcat, bcat_polygons as poly, joint_fit

OUT = sig.OUT.parent/'bcat_refit'
NAMES = sig.NAMES
log = sig.log


def folder(name, *keys):
    path = OUT/name
    for part in keys:
        path = path/part
    path.mkdir(parents=True,exist_ok=True)
    return path


def project(name):
    """Re-integrate the native 3D field starting at the smoothed lumen."""
    dest = folder(name,'apical')
    path = OUT.parent/'bcat_area'/name/'surfaces.npz'
    with np.load(path) as z:
        v,f,n = z['smooth'],z['faces'].astype('i'),z['normals']
    source,vol,files,_,grid = routes._read(name)
    np.testing.assert_array_equal(f,source['sample_faces'])
    mesh = bcat.SurfaceGraph(SimpleNamespace(v=v,f=f))
    mesh.n = n
    cfg = sig.ap.previous.manifest('bcat_refinement/default')['parameters']
    if not (dest/'tracks.npz').exists():
        log(name,'Sampling smoothed lumen')
        with np.load(files['field']) as z, np.load(files['wall']) as w:
            field = {k:z[k] for k in ('direction','local','apical_only','basal_support','apical_support')}
            field['sheet'],field['sheet_strength'] = refine.sheets.votes(vol,z,w,grid)
        field['basal'] = refine.basal_vote(name,field,vol,grid)
        raw,pts = refine.surf.columns(mesh,vol,field['direction'],grid)
        baseline = sig.ap.previous.manifest('bcat_lateral/default')['records'][name]
        with np.load(Path(baseline['surface'])/'surface.npz') as z:
            start,width = z['start'],z['width']
        fixed = refine.surf.integrate(raw,start,width,np.nan)[0]
        p = refine.refine.Parameters(**cfg)
        joint,xyz = refine.refine.joint_tracks(mesh,vol,raw,pts,fixed,p,
                           guidance=refine.guidance(pts,field,vol,grid))
        mean,ok = refine.surf.integrate(joint,start,width,np.nan)
        np.savez(dest/'tracks.npz',mean_joint=mean,start_joint=np.where(ok,start,np.nan),
                 width_joint=np.where(ok,width,np.nan),adjusted=xyz,joint=joint,points=pts)
        del field,raw,pts,joint,xyz
    with np.load(dest/'tracks.npz') as z:
        paths = sig.dense.Paths.apical(z['adjusted'],z)
        mean = z['mean_joint']
    meta = dict(organoid=name,side='apical',mesh=str(path),geometry='smooth',
                paths=str(dest/'tracks.npz'),field=str(files['field']),bands=cfg,
                spacing_zyx=vol['spacing_zyx'].tolist(),volume=str(files['bcat']))
    if not (dest/'sampling.csv').exists():
        sig.project(name,'apical',dest=dest,source=(v,f,n,mean,paths,vol,meta))
    del source,paths,mesh
    for fn,key in [(sig.profiles,'profiles.npz'),(sig.estimate,'direction.npz'),(sig.correct,'corrections.csv')]:
        if not (dest/key).exists():
            fn(name,'apical',dest=dest)
    log(name,'Smoothed projection complete')


def source_dir(name,side):
    return sig.folder(name,side) if side=='basal' else folder(name,side)


def metric(name,side,s):
    if side=='basal':
        return study.measure(name,s)
    # Half-size apical cells. Express distances in fitting units for the same test.
    path = source_dir(name,side)
    with np.load(path/'level0.npz') as z,np.load(path/'contrast.npz') as x:
        values = x['images'][:len(s.v),[0,2]]
        sites = study.val.ridges(s,z['normals'],values)
    return study.val.Alignment(s,dict(k=np.zeros((len(s.v),2))),sites)


def restricted(name,side):
    path = source_dir(name,side)
    base,top,edges = sig.levels(path)
    mass = sig.mass(top,path)
    def lump(x):
        a = mass*x
        for e in reversed(edges):
            n = len(a)-len(e)
            a = a[:n]+np.bincount(e.ravel(),weights=np.repeat(.5*a[n:],2),minlength=n)
        return a
    with np.load(path/'contrast.npz') as x, np.load(path/'corrected.npz') as y:
        for key,image in [('dense',x['images'][:,0]),('clean',y['images'])]:
            values = np.clip(image,0,2)
            a = lump(np.nan_to_num(values))
            w = lump(np.isfinite(values))
            # Retain sharp peaks but suppress isolated, unrepresentative samples.
            yield key,.55*values[:len(a)]+.45*a/np.maximum(w,1e-10)


def scan(name,side):
    base = sig.load(source_dir(name,side)/'level0.npz')
    mesh = SimpleNamespace(v=base['xyz'],f=base['faces'])
    s = bcat.SurfaceGraph(mesh)
    if side=='basal':
        with np.load(study.partition(name,'original')) as z:
            fields = dict(seeds=z['seeds'],quality=z['quality'])
        frame = study.frame(name,2)
        p = study.INIT['confirmed']
        ratio = study.curv.stretch(frame['k'],p.model,study.calibration(name,p.model))
        scaled = s
    else:
        scaled = bcat.SurfaceGraph(SimpleNamespace(v=mesh.v*ap.UNITS_PER_UM,f=mesh.f))
        fields = ap._fields(s,base['signal'][:,0])
    score = metric(name,side,scaled)
    rows = []
    for field,x in restricted(name,side):
        for mode in (['base'] if field=='dense' else ['base','fine','open','strict']):
            variant = field if mode=='base' else mode
            dest = folder(name,side,variant)
            file = dest/'partition.npz'
            if not file.exists():
                if side=='basal':
                    params = dict(base=p,fine=replace(p,prominence=.078),open=replace(p,verify_seeds=False),
                                  strict=replace(p,prominence=.12))[mode]
                    init = study.curv.initialize(s,dict(fields,normalized_excess=x),frame,ratio,params)
                else:
                    params = dict(base=ap.INITIAL,
                                  fine=replace(ap.INITIAL,seed_prominence=.042,seed_spacing_um=1.48),
                                  open=replace(ap.INITIAL,seed_prominence=.036,merge_below=.19,seed_spacing_um=1.42),
                                  strict=replace(ap.INITIAL,seed_prominence=.065,seed_spacing_um=1.72))[mode]
                    low = fields['local_low']
                    result = bcat.initialize_bcat_surface(mesh,dict(fields,equalized=low+x*(fields['local_high']-low)),params)
                    init = {k:result[k] for k in ('seeds','watershed','merged','fitted')}
                    init.update(result['evidence'])
                np.savez(file,**init)
            else:
                init = sig.load(file)
            labels = init['fitted']
            area = np.bincount(labels[labels>=0],weights=scaled.area[labels>=0])
            stats,_ = score.evaluate(*study.val.boundary_samples(scaled,labels))
            stats = stats[stats.group.eq('all')]
            rows.append(stats.assign(organoid=name,side=side,variant=variant,basins=len(area),
                                     tiny=sum(area<12),large=sum(area>170)))
            log(name,side,variant,len(area),sum(area<12),sum(area>170),stats.harmonic.round(4).tolist())
    pd.concat(rows).to_csv(folder(name,side)/'scan.csv',index=False)


def basins(name):
    scan(name,'basal')


def lumen(name):
    scan(name,'apical')


def field(name,side,variant,*,clip=False):
    from organograph.segmentation.refined_evidence import RefinedEvidence
    path = source_dir(name,side)
    with np.load(path/'level0.npz') as z,np.load(path/'level2.npz') as y:
        f,faces = z['faces'],y['faces']
    if variant.split('_')[0]=='dense':
        with np.load(path/'contrast.npz') as z:
            x = z['images'][:,0]
    else:
        with np.load(path/'corrected.npz') as z:
            x = z['images']
    return RefinedEvidence(f,faces,np.clip(x,0,1 if clip else 2))


def shape(name,side):
    base = sig.load(source_dir(name,side)/'level0.npz')
    return SimpleNamespace(v=base['xyz']*(ap.UNITS_PER_UM if side=='apical' else 1.),f=base['faces'])


def attach(net,name,side,variant):
    net.evidence = field(name,side,variant,clip=True)
    if side=='basal':
        study.set_metric(net,name)
    return net


def polygons(name,side,variant):
    path = folder(name,side,variant)
    mesh = shape(name,side)
    file = path/'partition.npz'
    if (path/'network.npz').exists():
        return
    if not (path/'straight.npz').exists():
        z = sig.load(file)
        init = dict(surface=bcat.SurfaceGraph(mesh),fitted=z['fitted'],evidence=z)
        p = ap.POLYGONS
        if variant.split('_')[0] in ('open','fine','strict'):
            p = replace(p,strip_half_width_um=.19,flank_offset_um=.85,flank_weight=.26,
                        edge_samples=17,corner_anchor_penalty=.12)
        net,_ = poly.network_from_partition(init,p)
        net.set_area_targets()
        attach(net,name,side,variant)
        log(name,side,variant,'initial',len(net.cells),len(net.omitted))
        study.fit.save_network(net,path/'seeds.npz')
        pd.DataFrame(net.optimize()).to_csv(path/'optimization.csv',index=False)
        study.fit.save_network(net,path/'straight.npz')
    else:
        net = attach(study.fit.restore(path/'straight.npz',file,mesh),name,side,variant)
    log(name,side,variant,'straight')
    net,decisions = poly.improve_topology(net)
    decisions.to_csv(path/'proposals.csv',index=False)
    if side=='basal':
        joint_fit.validate_geometry(net)
        joint_fit.validated_index(net)
    study.fit.save_network(net,path/'network.npz')
    log(name,side,variant,'completed',len(net.cells))


def basal(name,variant):
    polygons(name,'basal',variant)


def apical(name,variant):
    polygons(name,'apical',variant)


def track(name,variant,mode='off'):
    """Retrace from measured origins in this specimen's selected frame."""
    from organograph.projection import apical as lumen_projection, lateral_nuclei as lateral
    reg = study.tissue.source.register(name,mode,None).registration
    path = folder(name,'apical')
    dest = folder(name,'apical','routes_'+mode)
    log(name,reg.label)
    if (dest/'routes.npz').exists():
        assert json.loads((dest/'registration.json').read_text())['label']==reg.label
        return
    (dest/'registration.json').write_text(json.dumps(reg.metadata(),indent=2))
    rec,vol,files,_,grid = routes._read(name)
    base = sig.load(path/'level0.npz')
    mesh = sig.surface(base)
    mesh.n = base['normals']
    xyz = reg.apply(rec['nuclei_xyz'])
    rec.update(vertices=mesh.v,faces=mesh.f,sample_xyz=mesh.v,sample_faces=mesh.f,
               normals_xyz=mesh.n,nuclei_xyz=xyz,folder=Path(rec['source']['labels']).parent)
    rec.update(lumen_projection.project_nuclei(mesh,xyz))
    rec['provenance'] = routes.baseline.repaired._provenance(rec)
    with np.load(path/'corrected.npz') as z:
        clean = z['mean'][:len(mesh.v)]
        relative = z['images'][:len(mesh.v)]
    rec['tracking'] = dict(mean=clean)
    params = routes.baseline.manifest('bcat_apical_nuclei')[name]['parameters']
    rec['nucleus_paths'] = routes.original._track(rec,routes.original.tracker.Parameters(**params))
    cfg = routes.baseline.manifest('bcat_lateral/default')
    p = lateral.Parameters(**cfg['nuclei'])
    with np.load(Path(cfg['records'][name]['surface'])/'surface.npz') as z:
        np.testing.assert_array_equal(z['sample_faces'],mesh.f)
        dense = {k:z[k] for k in ('roundtrip_um','basal_fraction')}
    dense.update(sample_xyz=mesh.v,sample_faces=mesh.f,relative=relative,
                 previous_relative=routes.routes.normalize(mesh,base['signal'],rec['source']['target_contrast'])[:,0])
    with np.load(files['field']) as z:
        candidates = lateral.candidates(rec,vol,z,dense,p,grid.grid_um)
    prior = lateral.compare(rec,vol,dense,candidates,p)['selected']
    routes.original._check(rec,prior)
    log(name,'recomputed paths',len(xyz))
    np.savez(dest/'view.npz',mean_joint=clean,cell_id=rec['cell_id'],source_row=rec['source_row'],
             inside_lumen=rec['inside_lumen'],nuclei_xyz=xyz)
    files.update(projection=dest/'view.npz',tracks=path/'tracks.npz')
    params = routes.baseline.manifest('bcat_apical_routes/default')['parameters']
    routes._compute(rec,vol,files,prior,grid,routes.routes.Parameters(**params),dest,surface=mesh)
    log(name,'new routes validated')


def network(name,side,variant,step='network'):
    path = folder(name,side,variant)
    net = study.fit.restore(path/(step+'.npz'),path/'partition.npz',shape(name,side))
    return attach(net,name,side,variant)


def guides(name,net,path):
    file = path/'posterior.npz'
    if not file.exists():
        target = shape(name,'apical').v/ap.UNITS_PER_UM
        temp,trim = study.CONFIRM['interior']
        guide = study.wt.basal_guides(net,target,*study.tissue.source.previous.inputs(name),
                      study.REENTRY['balanced'],temperature=temp,trim=trim)
        np.savez_compressed(file,**guide)
        log(name,'wall paths',len(guide['length']),guide['reached'].mean())
    return sig.load(file)


def bands(name,variant):
    values = study.channels(name)
    with np.load(folder(name,'basal',variant)/'partition.npz') as z:
        values[:,0] = z['normalized_excess']
    return values


def align(name,variant):
    """Align junctions and offer Bcat-supported splits before assigning nuclei."""
    path = folder(name,'basal',variant)
    if (path/'dividers.csv').exists():
        return
    net = network(name,'basal',variant)
    score = metric(name,'basal',net.geometry.surface)
    results = []
    def report(net,stage):
        stats,_ = score.evaluate(*study.val.curves(net))
        results.append(stats.assign(organoid=name,variant=variant,stage=stage,cells=len(net.cells)))
        log(name,variant,stage,stats[stats.group=='all'].harmonic.round(5).tolist())
    report(net,'initial')
    guide = guides(name,net,path)
    p = study.ma.Parameters(anchor=.082,coupling=.065,iterations=2,compactness=1.,
                            protect_peaks=True,brace=.55,step=.14,samples=15)
    guard = study.ma.PreserveOwners(net,np.empty((0,3)),np.empty(0,int),min_edge=.80,project=True)
    for i,(trial,profiles) in enumerate(study.ma.fit(net,field(name,'basal',variant),p,guides=guide,
                                                  influence=.4,guard=guard),1):
        study.fit.save_network(trial,path/f'round{i}.npz')
        np.savez_compressed(path/f'profiles{i}.npz',**profiles)
        report(trial,'round'+str(i))
    pd.concat(results).to_csv(path/'scores.csv',index=False)
    study.ct.survey(trial,bands(name,variant)).to_csv(path/'dividers.csv',index=False)
    log(name,variant,'survey finished')


def observation(name,mode):
    if mode=='off':
        return study.basal.reference(name)
    return json.loads((study.directory(name)/'supported/assignment_auto/stages.json').read_text())


def cloud(name,mode,net,variant,dest):
    """Keep 3D paths as priors and re-evaluate motion and crossing costs."""
    lib = study.basal
    ref = lib.reference(name)
    previous = observation(name,mode)
    original = Path(previous['evidence'])
    out = dest/'evidence.npz'
    if not out.exists():
        ep = lib.je.EvidenceParameters(**ref['evidence_parameters'])
        if mode=='off':
            vol,nuclei,tracks,traces,p = lib.track(name,lib.reg.Registration(),dest)
        else:
            src = original.parent
            vol = lib.paths.study.inputs(name)
            nuclei = sig.load(src/'source.npz')
            tracks = pd.read_csv(src/'tracks.csv',float_precision='round_trip')
            traces = sig.load(src/'tracks.npz')
            p = lib.paths.paths.PathParameters(**study.fit.manifest('bcat_nucleus_paths')['records'][name]['parameters'])
        table,alt = lib.je.nucleus_table(net.geometry.surface,tracks,nuclei,ep)
        base = pd.read_csv(original.with_suffix('.csv'),float_precision='round_trip')
        np.testing.assert_array_equal(table.cell_id,base.cell_id)
        if mode!='off':
            for key in ('measured_x','measured_y','measured_z','original_valid','registration'):
                table[key] = base[key]
        for key in ('ref_x','ref_y','ref_z'):
            np.testing.assert_allclose(table[key],base[key],atol=1.e-5)
        proposals = lib.je.candidate_cloud(net,table,alt,traces,vol,p,ep)
        table.to_csv(out.with_suffix('.csv'),index=False)
        np.savez_compressed(out,cloud=proposals)
        log(name,variant,'trajectory candidates',len(proposals))
    return lib.je.Evidence(pd.read_csv(out.with_suffix('.csv'),float_precision='round_trip'),sig.load(out)['cloud'])


def assign(name,variant,mode='off'):
    from dataclasses import asdict
    from organograph.segmentation import joint_splits
    lib = study.basal
    kind = variant.split('-')[0]
    path = folder(name,'basal',kind)
    dest = folder(name,'basal',variant,mode)
    file = dest/'stages.json'
    if file.exists():
        return json.loads(file.read_text())
    reg = study.tissue.source.register(name,mode,None).registration
    log(name,variant,reg.label)
    original = observation(name,mode)
    if mode=='auto':
        assert original['registration']['label']==reg.label
    ref = lib.reference(name)
    p = joint_fit.JointParameters(**ref['parameters'])
    split = joint_splits.SplitParameters(**ref['split_parameters'])
    if variant.endswith('-responsive'):
        p = replace(p,margin_um=.82,margin_penalty=1.1,geometry_weight=1.,edit_penalty=.75)
        split = replace(split,min_area_ratio=1.18,dim_area_ratio=1.48,min_gain=.38)
    info = dict(original,folder=str(dest),initial=str(dest/'initial.npz'),partition=str(dest/'partition.npz'),
                parameters=asdict(p),split_parameters=asdict(split),evidence=str(dest/'evidence.npz'),
                registration=reg.metadata())
    if not (dest/'summary.csv').exists():
        net = network(name,'basal',kind,'round2')
        signal = field(name,'basal',kind)
        refined = path/'refined.npz'
        if not refined.exists():
            np.savez(refined,faces=signal.faces,values=signal.values)
        np.savez(dest/'partition.npz',**sig.load(path/'partition.npz'),refined_file=str(refined))
        ev = cloud(name,mode,net,variant,dest)
        options = pd.read_csv(path/'dividers.csv')
        threshold = json.loads((study.directory(name)/'repaired/settings.json').read_text())['threshold']
        net,changes = study.ct.repair(net,bands(name,kind),options,threshold,ev.ref[ev.valid])
        changes.to_csv(dest/'veto.csv',index=False)
        log(name,'accepted dividers',changes.get('accepted',pd.Series(dtype=bool)).sum())
        study.fit.save_network(net,dest/'initial.npz')
        joint_fit.validate_geometry(net)
        obs = study.fit.manifest('bcat_nucleus_motion')['records'][name]['observations']
        study.fit.optimize(name,net,ev,obs,dest,p,split,log)
        del net,ev
    out = lib.crowded.run_one(info,lib.crowded.crowding.CrowdingParameters(**ref['crowding_parameters']))
    out = lib.review.run_one(out)
    file.write_text(json.dumps(out,indent=2))
    log(name,variant,'finished basal assignment')
    return out


def close(name,variant):
    """Retry only incomplete initializations. Never fill intensity or confidence."""
    from scipy.sparse.csgraph import dijkstra
    for side in ('basal','apical'):
        src = folder(name,side,variant)
        if not (src/'network.npz').exists():
            continue
        with np.load(src/'network.npz') as z:
            issues = json.loads(str(z['meta']))['omitted']
        if not issues:
            continue
        new = variant+'_closed'
        init = sig.load(src/'partition.npz')
        s = bcat.SurfaceGraph(shape(name,side))
        labels = init['fitted']
        empty = labels<0
        if empty.any():
            d,_,near = dijkstra(s.graph,indices=np.flatnonzero(~empty),min_only=True,
                                 return_predecessors=True,directed=False)
            log(name,side,'empty',sum(empty),'furthest',d[empty].max())
            if not np.isfinite(d[empty]).all():
                raise ValueError('Unreachable surface component')
            labels[empty] = labels[near[empty]]
        for row in issues:
            c = row['cell']
            e = s.edges
            ab = labels[e]
            edge = (ab==c).sum(1)==1
            targets = np.where(ab[:,0]==c,ab[:,1],ab[:,0])
            others = np.unique(targets[edge])
            if len(others)>2:
                new = variant+'_repaired'
                # A non-disk can wrap the entire neck. Extend the surrounding
                # labels intrinsically, crossing bright walls only at high cost.
                region = labels==c
                graph = s.graph.copy()
                intensity = np.nan_to_num(init['evidence'],nan=0.)
                graph.data *= 1+2*intensity[graph.indices]
                _,_,seeds = dijkstra(graph,indices=np.flatnonzero(~region),min_only=True,
                                      return_predecessors=True)
                labels[region] = labels[seeds[region]]
                log(name,side,'non-disk',c,'repartitioned',region.sum())
            else:
                # A two-sided basin cannot yield a simple junction polygon.
                # Remove the less supported interface, then allow later splits.
                support = np.nan_to_num(init['evidence'][e],nan=0).mean(1)
                def cost(k):
                    mask = edge&(targets==k)
                    return np.average(support[mask],weights=s.dual_length[mask])
                neighbor = min(others,key=cost)
                labels[labels==c] = neighbor
                log(name,side,'two-sided',c,'into',neighbor)
        dest = folder(name,side,new)
        if (dest/'network.npz').exists():
            continue
        init.update(unmeasured=empty)
        np.savez(dest/'partition.npz',**init)
        polygons(name,side,new)


def complete(name,side,variant):
    src = folder(name,side,variant)
    with np.load(src/'network.npz') as z:
        if json.loads(str(z['meta']))['omitted']:
            if (src.parent/(variant+'_repaired')/'network.npz').exists():
                return variant+'_repaired'
            return variant+'_closed'
    return variant


two = study.tissue.source.previous.two


def apical_source(name,variant,mode):
    """Recover actual measured endpoints and the exact physical surface for each fit."""
    path = folder(name,'apical')
    base = sig.load(path/'level0.npz')
    track_dir = path/('routes_'+mode)
    rec = sig.load(track_dir/'view.npz')
    file = track_dir/'routes.npz'
    with np.load(file) as z:
        for k in ('cell_id','source_row'):
            np.testing.assert_array_equal(rec[k],z[k])
        np.testing.assert_allclose(z['guarded__path'][:,0],rec['nuclei_xyz'])
        rec.update({k:z['guarded__'+k] for k in ('face','distance_um','region','reason','review','confidence')})
        rec['projected_xyz'] = z['guarded__xyz']
    rec.update(vertices=base['xyz'],faces=base['faces'],sample_xyz=base['xyz'],sample_faces=base['faces'],
               view_joint=rec['mean_joint'],view_joint_filtered=rec['mean_joint'])
    return rec,file


def inside(name,variant,mode='off'):
    """Refine shared apical sides. Use nuclei only for subsequent containment and auditing."""
    variant = complete(name,'apical',variant)
    path = folder(name,'apical',variant)
    dest = folder(name,'apical',variant,mode)
    rec,file = apical_source(name,variant,mode)
    if not (dest/'network.npz').exists():
        net = network(name,'apical',variant)
        boundary = local_frames(net)
        score = metric(name,'apical',net.geometry.surface)
        s = bcat.SurfaceGraph(SimpleNamespace(v=rec['sample_xyz'],f=rec['sample_faces']))
        z = sig.load(path/'partition.npz')
        init = dict(surface=s,fitted=z['fitted'],evidence=z,seeds=z['seeds'])
        history = []
        def check(trial,key):
            stats,_ = score.evaluate(*study.val.curves(trial))
            stats = stats[stats.group.eq('all')]
            hits = ap.PatchIndex(trial).locate(rec['projected_xyz']*ap.UNITS_PER_UM)[0]
            cnt = pd.Series(hits[hits>=0]).value_counts()
            history.append(stats.assign(stage=key,patches=len(trial.cells),empty=len(trial.cells)-len(cnt),
                        multiple=sum(cnt>1),miss=sum(hits<0),organoid=name,variant=variant))
            log(name,variant,key,len(trial.cells),len(trial.cells)-len(cnt),sum(cnt>1),sum(hits<0),
                stats.harmonic.round(5).tolist())
        check(net,'start')
        p = study.ma.Parameters(anchor=.10,coupling=.08,iterations=2,compactness=1.25,protect_peaks=True,
                                brace=.55,step=.14,samples=15,max_shift=1.15)
        # Direct apical hits may be unresolved on folds. Geometry is checked independently.
        guard = None
        for i,(trial,profiles) in enumerate(study.ma.fit(net,field(name,'apical',variant),p,guard=guard,boundary=boundary),1):
            study.fit.save_network(trial,path/f'round{i}.npz')
            np.savez_compressed(path/f'profiles{i}.npz',**profiles)
            check(trial,'round'+str(i))
        pd.concat(history).to_csv(dest/'alignment.csv',index=False)
        joint_fit.validate_geometry(trial,boundary=boundary)
        data,index = ap.describe(trial,init,pd.read_csv(path/'proposals.csv'))
        data['direct'] = ap.direct_assignment(index,rec['projected_xyz'])
        two.save(dest,data,two.previous.ARRAYS)
    rec.update(two.load(dest),folder=dest,refined_evidence=field(name,'apical',variant,clip=True))
    return rec,file


def paired(name,variant,mode='off'):
    """Run the dual-surface, 3D arbitration, neighborhood and tissue checks."""
    key,_,inner = variant.partition('+')
    info = assign(name,key,mode)
    log(name,variant,info['registration']['label'])
    if inner not in ('','ridge'):
        raise ValueError(f'Unknown apical split policy {inner}')
    src = inside(name,'clean',mode)
    if inner=='ridge':
        from organograph.segmentation.refined_evidence import RefinedEvidence
        rec = src[0]
        with np.load(folder(name,'apical')/'contrast.npz') as z:
            halves = z['images'][:,1:3]
        rec['split_bands'] = tuple(RefinedEvidence(rec['faces'],rec['refined_evidence'].faces,
                                 x.clip(0,1.3)) for x in halves.T)
    result = study.tissue.one(name,mode,basal_info=info,apical_source=src)
    paths = {k:str(result[k]['basal']['folder']) for k in ('prelocal','start','final')}
    paths['apical'] = str(result['final']['apical']['folder'])
    dest = folder(name,'basal',variant,mode)
    (dest/'paired.json').write_text(json.dumps(paths,indent=2))
    t = result['final']['basal']['nuclei']
    log(name,variant,'assigned',(t.assigned_patch>=0).sum(),'of',len(t))
    return result['final']


def prior(name,variant,mode):
    if variant=='supported':
        if mode!='auto':
            raise ValueError('The notebook 35 comparator used auto registration')
        return study.late_net(name,'supported')
    path = folder(name,'basal',variant,mode)
    paths = json.loads((path/'paired.json').read_text())
    folder0 = Path(paths['final'])
    info = json.loads((folder(name,'basal',variant.split('+')[0],mode)/'stages.json').read_text())
    data = two.load(folder0)
    mesh = study.fit.inputs(name)['mesh']
    rec = dict(info=info,basal=dict(data,folder=folder0,mesh=mesh,sample_xyz=mesh.v,sample_faces=mesh.f),
               apical=dict(pairs=data['pairs']))
    net = study.tissue.local.restore(rec)
    study.set_metric(net,name)
    for k in net.used_corners():
        net.node_charts[k] = net.geometry.chart(net.xyz[k],net.node_limits[k]+2.5)
    return net,rec


def finish(name,variant,mode='off'):
    """Post-assignment, owner-preserving profile and shared arc refinement."""
    variant,_,key = variant.partition(':')
    key = key or 'balanced'
    path = folder(name,'basal',variant,mode)
    dest = path/key
    if (dest/'review/source.json').exists():
        return dest/'review'
    net,rec = prior(name,variant,mode)
    samples = rec['basal']['nuclei'].query('valid')
    score = metric(name,'basal',net.geometry.surface)
    if not (path/'start/scores.csv').exists():
        study.save_stage(net,path/'start',score,samples,'start')
    signal = field(name,'basal','dense' if key=='dense' else 'clean')
    guide = guides(name,net,path)
    guard = study.ma.PreserveOwners(net,samples[list('xyz')].values,samples.containing_patch.values,
                                    min_edge=.80,project=True)
    p = study.ma.Parameters(anchor=.082,coupling=.065,iterations=2,compactness=1.8,
                            protect_peaks=True,bend=.32,brace=.55,step=.14,samples=15)
    influence = .40
    if key=='compressed':
        p = replace(p,compressed_profiles=True)
    elif key=='precise':
        p = replace(p,iterations=3,anchor=.061,coupling=.055,compactness=1.1,step=.12,
                    samples=17,bend=.40,huber=.30,max_shift=1.2)
        influence = .22
    elif key=='guarded':
        p = replace(p,anchor=.12,compactness=2.,step=.16,crest_only=True)
        influence = .56
    elif key not in ('dense','balanced'):
        raise ValueError(key)
    for i,(trial,details) in enumerate(study.ma.fit(net,signal,p,guides=guide,influence=influence,
                                                   guard=guard),1):
        tag = dest/f'step{i}'
        guard.validate(trial)
        study.save_stage(trial,tag,score,samples,key+str(i))
        study.fit.save_network(trial,tag/'network.npz')
        study.save_curves(trial,tag/'curves.npz')
        np.savez_compressed(tag/'profiles.npz',**details)
    bent,edits = study.ma.bend(trial,signal,p)
    decisions = guard.check_bends(trial,bent,edits)
    tag = dest/'arcs'
    tag.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(decisions).to_csv(tag/'bends.csv',index=False)
    study.save_curves(bent,tag/'curves.npz')
    study.save_stage(bent,tag,score,samples,key+'_arcs')
    return study.export(name,variant,key,target=dest,prior=(net,rec),iterations=p.iterations,mode=mode)


def local_frames(net):
    """Retry folded apical views without changing any junction or adjacency."""
    for c,ring in net.cells.items():
        if net.cell_shape(c)['valid']:
            continue
        xyz = np.array([net.xyz[k] for k in ring])
        center = xyz.mean(0)
        x = xyz-center
        n = net.cell_normals[c]
        area = poly._unit(np.cross(x,np.roll(x,-1,axis=0)).sum(0))
        options = [net.geometry.normal(center),area,*[net.geometry.normal(v) for v in xyz]]
        for normal in sorted(options,key=lambda d:-d@n):
            if normal@n<.55:
                continue
            net.cell_normals[c] = normal
            if net.cell_shape(c)['valid']:
                log('updated cell frame',c,normal@n)
                break
        else:
            net.cell_normals[c] = n
            log('no alternative frame',c)
    for edge in net.edges():
        try:
            net.edge_line(edge)
            continue
        except poly.ChartError:
            pass
        a,b = (net.xyz[k] for k in edge)
        center = (a+b)/2
        n,m = net.geometry.normal(a),net.geometry.normal(b)
        options = [poly._unit(n+m),net.geometry.normal(center),poly._unit(2*n+m),poly._unit(2*m+n),n,m]
        for normal in options:
            for padding in (2.5,1.4,.85,3.8):
                try:
                    chart = net.geometry.chart(center,.65*np.linalg.norm(a-b)+padding,normal)
                    curve,_ = chart.line(a,b)
                    if max(np.linalg.norm(curve[0,0]-a),np.linalg.norm(curve[-1,1]-b))>1.e-6:
                        continue
                    net.edge_charts[edge] = chart
                    log('updated edge frame',edge,padding)
                    break
                except poly.ChartError:
                    pass
            else:
                continue
            break
        else:
            log('no chart',edge,np.linalg.norm(a-b),n@m)
    # A neck can turn through >90° inside a single apparent polygon.
    # Withhold those patches explicitly. Never infer an owner across a hole.
    directed = {(i,j) for ring in net.cells.values() for i,j in zip(ring,ring[1:]+ring[:1])}
    omit = {c for c in net.cells if not net.cell_shape(c)['valid']}
    for edge,cells in net.edges().items():
        if len(cells)!=2 or edge not in directed or edge[::-1] not in directed:
            omit.update(cells)
        try:
            net.edge_line(edge)
        except poly.ChartError:
            omit.update(cells)
    for c in sorted(omit):
        net.omitted.append(dict(cell=c,reason='folded or ambiguous apical perimeter'))
        del net.cells[c]
    boundary = frozenset(e for e,v in net.edges().items() if len(v)==1)
    log('unresolved folded patches',len(omit),'frozen boundary sides',len(boundary))
    joint_fit.validate_geometry(net,boundary=boundary)
    return boundary


def charts(name,variant):
    local_frames(network(name,'apical',complete(name,'apical',variant)))


def chosen(name,mode):
    from inspect_bcat_refit import select
    ranked = select(name,mode)
    ranked.to_csv(folder(name,'basal')/f'ranking_{mode}.csv',index=False)
    variant = ranked.iloc[0].variant
    if variant.startswith('clean-'):
        variant = complete(name,'basal','clean')+'-responsive'
    return variant


def release(name,variant,mode='off'):
    """Use the same stage-20 selection rule and the two-band apical checks."""
    key = chosen(name,mode)
    selected = key+'+ridge'
    dest = folder(name,'basal',selected,mode)
    if not (dest/'paired.json').exists():
        paired(name,selected,mode)
    # A new split decision can affect the basal patch network. Replay the
    # profile fit if any input to the motion or ownership guard has changed.
    start = folder(name,'basal',key,mode)
    def final(path):
        return Path(json.loads((path/'paired.json').read_text())['final'])
    original = two.load(final(start))
    current = two.load(final(dest))
    columns = ['cell_id','source_row','valid','x','y','z','containing_patch','assigned_patch']
    same = all(np.array_equal(original[k],current[k]) for k in two.ARRAYS)
    same &= original['nuclei'][columns].equals(current['nuclei'][columns])
    same &= original['edges'].equals(current['edges'])
    same &= (final(start)/'cycles.json').read_bytes()==(final(dest)/'cycles.json').read_bytes()
    target = dest/'balanced/review'
    if same and (start/'balanced/review/source.json').exists():
        data = two.load(start/'balanced/review')
        data.update(nuclei=current['nuclei'],pairs=current['pairs'],
                    cycles=json.loads((start/'balanced/review/cycles.json').read_text()))
        two.save(target,data,two.ARRAYS)
        source = json.loads((start/'balanced/review/source.json').read_text())
        source.update(source=str(final(dest)),identical_geometry=str(start/'balanced/review'))
        (target/'source.json').write_text(json.dumps(source,indent=2))
    else:
        finish(name,selected,mode)
    meta = dict(organoid=name,basal=key,apical='ridge',same_as_first_review=bool(same),
                review=str(target),registration=study.tissue.source.register(name,mode,None).metadata())
    (folder(name)/('selection_'+mode+'.json')).write_text(json.dumps(meta,indent=2))
    log(name,selected,'verified reuse',same,target)


def run(name,variant,mode='off'):
    """Reproduce the study using the upstream products from notebooks 25, 35–37."""
    import gc
    project(name)
    track(name,variant,mode)
    basins(name)
    lumen(name)
    for key in ('dense','open','clean'):
        basal(name,key)
        gc.collect()
    apical(name,'clean')
    close(name,'clean')
    inside(name,'clean',mode)
    for base in ('open',complete(name,'basal','clean')):
        align(name,base)
        key = base if base=='open' else base+'-responsive'
        assign(name,key,mode)
        if not (folder(name,'basal',key,mode)/'paired.json').exists():
            paired(name,key,mode)
        for polish in (['balanced','precise','dense'] if base=='open' else ['balanced','precise']):
            finish(name,key+':'+polish,mode)
            gc.collect()
    if mode=='auto':
        finish(name,'supported',mode)
    finish(name,chosen(name,mode)+':compressed',mode)
    release(name,variant,mode)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['project','run','release','charts','finish','inside','paired','close','assign','align','track','basal','apical','basins','lumen'])
    parser.add_argument('names',nargs='+',choices=NAMES)
    parser.add_argument('--variant', default='clean')
    parser.add_argument('--registration',choices=['auto','off'],default='off')
    args = parser.parse_args()
    for name in args.names:
        kwargs = {} if args.stage in ('project','basins','lumen') else {'variant':args.variant}
        if args.stage in ('track','assign','inside','paired','finish','run','release'):
            kwargs['mode'] = args.registration
        globals()[args.stage](name,**kwargs)
