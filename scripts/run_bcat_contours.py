"""Compare basal contour models on the same dense surface as notebook 38."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd

import run_bcat_refit as fit
from organograph.projection.directional_bcat import lift
from organograph.segmentation import basal_contours as contours, bcat, bcat_polygons as poly, joint_fit
from organograph.segmentation.refined_evidence import RefinedEvidence

study = fit.study
OUT = fit.OUT.parent/'bcat_contours'
NAMES = fit.NAMES


def folder(name, *keys):
    path = OUT.joinpath(name, *keys)
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare(name):
    """Apply local gain before both restriction to the native mesh and curve fitting."""
    s = bcat.SurfaceGraph(fit.shape(name, 'basal'))
    path = fit.source_dir(name, 'basal')
    _, top, edges = fit.sig.levels(path)
    with np.load(path/'contrast.npz') as z, np.load(study.partition(name,'original')) as part:
        info = contours.weak_signal(s, z['images'][:len(s.v),1:], part['quality'])
    with np.load(path/'corrected.npz') as z:
        image = np.clip(z['images']*lift(info['gain'][:,None], edges).ravel(), 0, 2).astype('f')
    mass = fit.sig.mass(top,path)
    def lump(x):
        a = mass*x
        for e in reversed(edges):
            n = len(a)-len(e)
            a = a[:n]+np.bincount(e.ravel(), weights=np.repeat(.5*a[n:],2), minlength=n)
        return a
    mean = lump(np.nan_to_num(image))/lump(np.isfinite(image)).clip(1.e-10)
    info.update(image=image, restricted=.55*image[:len(mean)]+.45*mean)
    np.savez(folder(name)/'signal.npz', **info)
    return s, info


# Smoothing, prominence, spacing, merge threshold, minimum area, local gain, seed test.
SEEDS = dict(gain=(.65,.10,3.,.30,18.,True,False),
             repeat=(.65,.10,3.,.30,18.,True,True),
             fine=(.54,.085,2.7,.28,16.,True,True),
             sharp=(.44,.075,2.5,.25,15.,True,True),
             soft=(.75,.10,3.,.30,18.,True,True))


def scan(name):
    s, info = prepare(name)
    frame = study.frame(name,2)
    p = replace(study.INIT['confirmed'], verify_seeds=False)
    ratio = study.curv.stretch(frame['k'],p.model,study.calibration(name,p.model))
    for variant,(width,prom,spacing,merge,area,gain,eligible) in SEEDS.items():
        dest = folder(name,variant)
        params = bcat.FitParameters(smoothing_um=width, seed_prominence=prom,
                    seed_spacing_um=spacing, merge_below=merge, min_area_um2=area, shape_index_penalty=.09)
        z = dict(normalized_excess=info['restricted'] if gain else dict(fit.restricted(name,'basal'))['clean'],
                 quality=info['seed_quality'] if eligible else info['original_quality'])
        part = study.curv.initialize(s,z,frame,ratio,p,fit_parameters=params)
        part['quality'] = info['original_quality']
        np.savez(dest/'partition.npz',**part)
        l = part['fitted']
        sizes = np.bincount(l[l>=0], weights=s.area[l>=0])
        fit.log(name, variant,len(part['seeds']),len(sizes),sum(sizes<12),sum(sizes>160),sizes.max())


def field(name, *, clip=False):
    path = fit.source_dir(name, 'basal')
    with np.load(path/'level0.npz') as z, np.load(path/'level2.npz') as top, np.load(folder(name)/'signal.npz') as info:
        return RefinedEvidence(z['faces'],top['faces'],info['image'].clip(0,1 if clip else 2))


def polygons(name, variant):
    dest = folder(name,variant)
    s = bcat.SurfaceGraph(fit.shape(name, 'basal'))
    part = fit.sig.load(dest/'partition.npz')
    labels = part['fitted'].copy()
    params = replace(fit.ap.POLYGONS, max_corner_shift_um=2.1, strip_half_width_um=.17,
                     flank_offset_um=.85, flank_weight=.29, corner_anchor_penalty=.09,
                     edge_samples=17, geometry_weight=.34, side_penalty=2.3,
                     min_context_quality=.05, merge_max_support=.42, min_improvement=.42)
    for _ in range(4):
        net, labels = poly.network_from_partition(dict(surface=s,fitted=labels,evidence=part),params)
        if not net.omitted:
            break
        fit.log(name, variant, 'repair', net.omitted)
        labels = contours.collapse_degenerate(s, labels, part['evidence'], net.omitted)
    if net.omitted:
        raise poly.ChartError(str(net.omitted))
    net.set_area_targets()
    study.set_metric(net,name)
    net.evidence = field(name,clip=True)
    study.fit.save_network(net,dest/'seeds.npz')
    pd.DataFrame(net.optimize()).to_csv(dest/'optimization.csv',index=False)
    study.fit.save_network(net,dest/'straight.npz')
    fit.log(name, variant, 'straight', len(net.cells),len(poly.crossing_edges(net)))
    net, decisions = poly.improve_topology(net)
    decisions.to_csv(dest/'proposals.csv',index=False)
    study.fit.save_network(net,dest/'network.npz')
    joint_fit.validate_geometry(net)
    joint_fit.validated_index(net)
    fit.log(name, variant, 'network', len(net.cells))


def restore(name, variant, step='network'):
    dest = folder(name,variant)
    net = study.fit.restore(dest/(step+'.npz'),dest/'partition.npz',fit.shape(name,'basal'))
    study.set_metric(net,name)
    net.evidence = field(name,clip=True)
    return study.load_curves(net,dest/(step+'_curves.npz'))


def record(name, variant, step, net):
    """Keep immutable geometry separate from projection audits."""
    path = folder(name,variant,step)
    joint_fit.validate_geometry(net)
    joint_fit.validated_index(net)
    study.fit.save_network(net,path/'model.npz')
    study.save_curves(net,path/'curves.npz')
    segments, faces, edge_id, rows = [],[],[],[]
    for i,(key,pair) in enumerate(sorted(net.edges().items())):
        line,f = net.edge_line(key)
        segments.append(line)
        faces.append(f)
        edge_id.extend([i]*len(f))
        rows.append((i,*key,*pair,key in net.saved_curves))
    np.savez(path/'network.npz',segments=np.concatenate(segments),segment_faces=np.concatenate(faces),
             segment_edge=np.array(edge_id))
    pd.DataFrame(rows,columns=['edge_id','corner_a','corner_b','cell_a','cell_b','curved']).to_csv(
        path/'edges.csv',index=False)
    cells = pd.DataFrame([dict(patch_id=c,**net.cell_shape(c)) for c in net.cells])
    cells.to_csv(path/'patches.csv',index=False)
    fit.log(name, variant, step, len(cells),len(net.saved_curves))


ARCS = dict(cubic=contours.Search(),
            gentle=contours.Search(bend=.62,slope=.6,min_gain=.032,asymmetric=False),
            flexible=contours.Search(bend=1.5,slope=1.22,min_gain=.009))


def trace(name, variant, net=None, *, search=contours.Search(), arcs=ARCS):
    if net is None:
        net = restore(name, variant)
    image = field(name)
    record(name,variant,'initial',net)
    for i,trial in enumerate(contours.align(net,image,search),1):
        record(name,variant,f'joint{i}',trial)
    data = contours.strips(trial,image,search)
    for label,p in arcs.items():
        result,changes = contours.bend(trial,data,p)
        record(name,variant,label,result)
        pd.DataFrame(changes).to_csv(folder(name,variant,label)/'arcs.csv',index=False)


def resume(name, variant, step):
    path = folder(name,variant,step)
    net = study.fit.restore(path/'model.npz',folder(name,variant)/'partition.npz',fit.shape(name,'basal'))
    study.set_metric(net,name)
    net.evidence = field(name,clip=True)
    return study.load_curves(net,path/'curves.npz')


def curves(name, variant, label, net, image, *, guarded=True):
    p = contours.Search(bend=1.30,slope=1.,min_gain=.016) if guarded else contours.Search()
    result,changes = contours.bend(net,contours.strips(net,image,p),p,minimum=46. if guarded else 0.)
    record(name,variant,label,result)
    pd.DataFrame(changes).to_csv(folder(name,variant,label)/'arcs.csv',index=False)


def recut(name, variant, *, step='joint3', label='revised', balanced=False, gain=.65):
    net = resume(name,variant,step)
    image = field(name)
    trial, edits = contours.repartition(net,image,balanced=balanced,gain=gain)
    fit.log(name, variant, label, 'changes', len(edits))
    pd.DataFrame(edits).to_csv(folder(name,variant,label)/'decisions.csv',index=False)
    record(name,variant,label,trial)
    curves(name,variant,label+'_arc',trial,image,guarded=balanced)


def revise(name, variant, *, passes=2):
    net = resume(name,variant,'joint3')
    image = field(name)
    for i in range(1,passes+1):
        net, edits = contours.repartition(net,image,gain=.47 if i==1 else .68,allow_merge=True)
        label = f'pair{i}'
        fit.log(name, variant, label, 'changes', len(edits))
        pd.DataFrame(edits).to_csv(folder(name,variant,label)/'decisions.csv',index=False)
        record(name,variant,label,net)
    curves(name,variant,'pair_arc',net,image,guarded=False)


def audit(name, stages, *, mode='auto'):
    """Replay the same one-to-one matcher on frozen curves. No geometry updates."""
    import inspect_bcat_refit as previous
    from organograph.segmentation.joint_evidence import Evidence
    variant = previous.selected(name) if mode=='auto' else 'open'
    root = previous.sources(name,variant,mode)['14'][0]
    info = previous.read(root/'stages.json')
    p = joint_fit.JointParameters(**info['parameters'])
    with np.load(root/'evidence.npz') as data:
        ev = Evidence(pd.read_csv(root/'evidence.csv',float_precision='round_trip'),data['cloud'])
    geom = poly.SurfaceGeometry(bcat.SurfaceGraph(fit.shape(name,'basal')))
    for variant,step in stages:
        path = folder(name,variant,step)
        net = poly.PolygonNetwork(geom,None,None,poly.PolygonParameters())
        if variant=='38':
            with np.load(root/'initial.npz') as z:
                normals = json.loads(str(z['meta']))['normals']
            with np.load(root/'14.npz') as z:
                cells = json.loads(str(z['cycles']))
                net.xyz = dict(zip(z['corner_ids'],z['corners']))
            filename = root/'14.npz'
            edges = pd.read_csv(root/'14_edges.csv')
        else:
            with np.load(path/'model.npz') as z:
                meta = json.loads(str(z['meta']))
                cells, normals = meta['cells'],meta['normals']
                net.xyz = dict(zip(z['ids'],z['xyz']))
            filename = path/'network.npz'
            edges = pd.read_csv(path/'edges.csv')
        net.cells = {int(k):tuple(v) for k,v in cells.items()}
        net.cell_normals = {int(k):np.asarray(v) for k,v in normals.items()}
        with np.load(filename) as z:
            seg,e,f = z['segments'],z['segment_edge'],z['segment_faces']
        for r in edges.itertuples():
            a,b = np.searchsorted(e,[r.edge_id,r.edge_id+1])
            net.saved_curves[r.corner_a,r.corner_b] = seg[a:b],f[a:b]
        joint_fit.validate_geometry(net)
        assignment,index = joint_fit.fixed_assignment(net,ev,p)
        joint_fit.validate_assignment(index,assignment,ev)
        t = ev.table.copy()
        t['assigned_patch'] = assignment.owner
        t['initial_patch'],hits = index.locate(ev.ref)
        t[list('xyz')] = assignment.positions(ev)
        t['containing_patch'],after = index.locate(t[list('xyz')].to_numpy())
        fit.log(name, variant, step, 'matched',sum(assignment.owner>=0),
                'unmatched ordinary',sum(ev.valid & ~ev.flag & (assignment.owner<0)),
                'ambiguous',sum(ev.valid & (hits!=1)),sum(ev.valid & (after!=1)))
        t.to_csv(path/('nuclei.csv' if mode=='auto' else 'nuclei_off.csv'),index=False)
    (folder(name)/('registration_'+mode+'.json')).write_text(json.dumps(info['registration'],indent=2))

def review_size(name, variant, label='size', min_support=.50):
    net = resume(name,variant,'pair2')
    image = field(name)
    result,edits = contours.resolve_size(net,image,min_support=min_support)
    fit.log(name, variant,label,'changes',len(edits))
    pd.DataFrame(edits).to_csv(folder(name,variant,label)/'decisions.csv',index=False)
    record(name,variant,label,result)


def finish(name, variant, step='size', *, label='final'):
    net = resume(name,variant,step)
    image = field(name)
    for i,trial in enumerate(contours.polish(net,image),1):
        record(name,variant,label+str(i),trial)
    curves(name,variant,label,trial,image)


def dim_review(name, stages):
    """Review-only check at a fixed camera with two different raw contrast levels."""
    from organograph.projection import directional_bcat as signal
    from organograph.projection.surface_profiles import Profiles
    from organograph.segmentation.curvature_validation import dense
    from scipy.spatial import cKDTree
    import inspect_bcat_contours as io

    path = fit.source_dir(name,'basal')
    base,top,_ = fit.sig.levels(path)
    center = io.cameras(name).set_index('location').loc['Gap near 398',list('xyz')].to_numpy(float)
    native = np.linalg.norm(base['xyz']-center,axis=1)<15
    probe = Profiles(base['faces'],top['xyz'],top['faces'],top['normals'])
    sites = np.flatnonzero(np.linalg.norm(top['xyz']-center,axis=1)<15)
    with np.load(path/'contrast.npz') as z:
        x = z['images']
    raw = {}
    for multiplier in [1.,2.,3.]:
        stats = signal.probes(probe,x*multiplier,sites)
        peak = stats['peak']
        raw[multiplier] = (top['xyz'][sites[peak]],stats['support'][peak]*(.25+.75*stats['persist'][peak]))
    results = []
    for variant,step in stages:
        r = io.result(name,variant,step)
        xyz,length,idx = dense(r['segments'],step=.15)
        nearby = np.linalg.norm(xyz-center,axis=1)<15
        tree = cKDTree(xyz)
        # One vote per junction, with the old and new IDs kept separate.
        seg = r['segments']
        e = r['edges']
        a,b = np.searchsorted(r['segment_edge'],[e.edge_id,e.edge_id+1])
        corner = dict(zip(np.r_[e.corner_a,e.corner_b],np.r_[seg[a,0],seg[b-1,1]]))
        patches = {}
        for edge in e.itertuples():
            for cell in [edge.cell_a,edge.cell_b]:
                patches.setdefault(cell,set()).update([edge.corner_a,edge.corner_b])
        count = sum(np.linalg.norm(np.mean([corner[v] for v in ring],0)-center)<15 for ring in patches.values())
        for gain,(sites,w) in raw.items():
            results.append(dict(variant=variant,step=step,centers=count,length=length[nearby].sum(),
                    multiplier=gain,peaks=len(sites),coverage=np.average(tree.query(sites)[0]<=.75,weights=w)))
    pd.DataFrame(results).to_csv(folder(name)/'dim.csv',index=False)
    initial = []
    for variant in ['open',*SEEDS]:
        dest = fit.folder(name,'basal','open') if variant=='open' else folder(name,variant)
        with np.load(dest/'partition.npz') as z:
            initial.append(dict(variant=variant,seeds=native[z['seeds']].sum(),
                                basins=len(set(z['fitted'][native]) - {-1})))
    pd.DataFrame(initial).to_csv(folder(name)/'dim_seeds.csv',index=False)


def alternate(name, variant):
    net = resume(name,variant,'final2')
    image = field(name)
    trial, edits = contours.exchange(net,image)
    path = folder(name,variant,'exchange')
    pd.DataFrame(edits).to_csv(path/'decisions.csv',index=False)
    fit.log(name, variant, 'exchanges', len(edits))
    record(name,variant,'exchange',trial)
    curves(name,variant,'exchange_arc',trial,image)

TRIALS = [('38','14'),('38','balanced')]
for variant in ('fine','sharp'):
    steps = ['initial','joint1','joint2','joint3','cubic','pair1','pair2','pair_arc',
             'size','final1','final2','final','exchange','exchange_arc','late','late_arc']
    if variant=='fine':
        steps += ['confirmed','confirmed_arc','recheck','recheck_arc','crest','unclipped','ends','ends_arc']
    if variant=='sharp':
        steps += ['gentle','flexible','revised','revised_arc']
    TRIALS.extend((variant,s) for s in steps)


def compare(name):
    """Compare every saved stage in common physical coordinates."""
    import inspect_bcat_contours as io
    summary = io.scores(name,TRIALS)
    summary.to_csv(folder(name)/'scores.csv',index=False)
    if 'Gap near 398' in set(summary.location):
        dim_review(name,[t for t in TRIALS if t[1] in ('14','balanced','final','exchange_arc','late_arc','confirmed_arc','recheck_arc','crest','unclipped','ends_arc')])


def revisit(name, variant, label='late', min_support=.42):
    """Retry interior ridges after the surrounding junctions have stabilized."""
    net = resume(name,variant,'exchange')
    image = field(name)
    trial, edits = contours.resolve_size(net,image,min_support=min_support,revisit=True)
    fit.log(name, variant, label, 'splits', len(edits))
    pd.DataFrame(edits).to_csv(folder(name,variant,label)/'decisions.csv',index=False)
    record(name,variant,label,trial)
    curves(name,variant,label+'_arc',trial,image)

def center_crests(name):
    """Check whether robust clipping leaves the curve on a bright shoulder."""
    net = resume(name,'fine','recheck')
    p = contours.Search(bend=1.30,slope=1.,min_gain=.016)
    data = contours.strips(net,field(name),p)
    for label,weight in [('crest',.35),('unclipped',1.)]:
        result,changes = contours.bend(net,data,replace(p,peak_weight=weight),minimum=46.)
        record(name,'fine',label,result)
        pd.DataFrame(changes).to_csv(folder(name,'fine',label)/'arcs.csv',index=False)


def ends(name):
    net = resume(name,'fine','recheck')
    image = field(name)
    trial, edits = contours.relax_dividers(net,image)
    path = folder(name,'fine','ends')
    pd.DataFrame(edits).to_csv(path/'decisions.csv',index=False)
    fit.log(name,'refitted dividers',len(edits))
    record(name,'fine','ends',trial)
    p = contours.Search(bend=1.30,slope=1.,min_gain=.016,peak_weight=1.)
    result,changes = contours.bend(trial,contours.strips(trial,image,p),p,minimum=46.)
    record(name,'fine','ends_arc',result)
    pd.DataFrame(changes).to_csv(folder(name,'fine','ends_arc')/'arcs.csv',index=False)


def experiment(name):
    """Reproduce the geometry comparisons without consulting nuclei or review IDs."""
    scan(name)
    for variant in ('repeat','fine','sharp'):
        polygons(name,variant)
        if variant=='repeat':
            continue
        trace(name,variant,arcs=ARCS if variant=='sharp' else {'cubic':ARCS['cubic']})
        if variant=='sharp':
            recut(name,variant)
        revise(name,variant)
        review_size(name,variant)
        finish(name,variant)
        alternate(name,variant)
        revisit(name,variant)
        if variant=='fine':
            revisit(name,variant,label='confirmed',min_support=.55)
            recut(name,variant,step='confirmed',label='recheck',gain=.90,balanced=True)
            center_crests(name)
            ends(name)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','audit','compare','all'])
    parser.add_argument('names',nargs='*',default=list(NAMES))
    args = parser.parse_args()
    for name in args.names:
        if name not in NAMES:
            parser.error(f'No input cache for {name}')
        if args.action in ('fit','all'):
            experiment(name)
        if args.action in ('audit','all'):
            fit.log(name,'Replaying notebook 38 nucleus registration ON, separately per specimen')
            audit(name,[t for t in TRIALS if t!=('38','balanced')])
        if args.action in ('compare','all'):
            import inspect_bcat_contours as io
            compare(name)
            io.summarize(name)
