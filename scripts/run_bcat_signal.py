"""Notebook 36. Separate, reproducible signal trials on both fixed meshes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tifffile

import run_bcat_apical_polygons as ap
import run_bcat_joint_fit as basal
import run_bcat_registration as registered
from organograph.projection import dense_bcat as dense
from organograph.projection.lateral import unit

OUT = basal.EXPORTS/'bcat_signal'
NAMES = tuple(ap.previous.manifest('bcat_apical_routes/default')['records'])
SIDES = ('basal','apical')
START = time.monotonic()


def log(*args):
    print(round(time.monotonic()-START,1), *args, flush=True)


def folder(name, side):
    dest = OUT/name/side
    dest.mkdir(exist_ok=True, parents=True)
    return dest


def inputs(name, side):
    files = ap.previous.files(name)
    volume = registered.two.volume(name)
    volume.update(labels=tifffile.memmap(files['labels'],mode='r'),label_id=int(name.split('_')[-1]))
    if side=='basal':
        d = basal.inputs(name)
        points, faces, normals = d['mesh'].v, d['mesh'].f, d['normals']
        source, tracks = Path(d['field']), files['basal']
        with np.load(source) as signal, np.load(tracks) as paths:
            bank = dense.Paths.basal(points,normals,signal,paths)
            mean = signal['mean']
    elif side=='apical':
        source = ap.inputs(name)[1]
        tracks = source.parent.parent/'original.npz'
        with np.load(source) as signal, np.load(tracks) as paths:
            points, faces = signal['sample_xyz'], signal['sample_faces']
            np.testing.assert_array_equal(points,paths['sample_xyz'])
            np.testing.assert_array_equal(faces,paths['sample_faces'])
            normals = paths['normals_xyz']
            bank = dense.Paths.apical(paths['adjusted'],signal)
            mean = signal['mean_joint']
    else:
        raise ValueError(side)
    meta = dict(organoid=name,side=side,paths=str(tracks),signal=str(source),
                volume=str(files['bcat']),mask=str(files['labels']),spacing_zyx=volume['spacing_zyx'].tolist())
    return points, faces.astype(np.int32), normals, mean, bank, volume, meta


def project(name, side, *, dest=None, source=None):
    dest = folder(name,side) if dest is None else dest
    xyz, faces, normals, original, paths, vol, meta = inputs(name,side) if source is None else source
    idx = np.arange(len(xyz))[:,None]
    signal = paths.sample(vol,idx,np.ones_like(idx))
    error = np.nanmax(abs(signal[:,0]-original))
    log(name,side,'vertex error',error,'finite',np.isfinite(signal[:,0]).mean())
    np.testing.assert_allclose(signal[:,0],original,atol=.01,rtol=0.)
    signal[:,0] = original
    meta['max_error'] = float(error)
    ref = faces
    source_xyz, source_normals = xyz, normals
    rng = np.random.default_rng(132)
    ids = np.arange(len(ref))
    weights = rng.dirichlet(np.ones(3),len(ids))
    # One independent interior location per original face, held fixed over levels.
    target = paths.sample(vol,ref,weights)[:,0]
    v = xyz[ref]
    area = np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)*.5
    results = []
    tests = []
    for level in range(3):
        file = dest/f'level{level}.npz'
        if level:
            faces, corners, weight, edge = dense.subdivide(faces,len(xyz),level-1,ref)
            extra = paths.sample(vol,corners,weight)
            xyz = np.vstack((xyz,np.einsum('ij,ijk->ik',weight,source_xyz[corners])))
            normals = np.vstack((normals,unit(np.einsum('ij,ijk->ik',weight,source_normals[corners]))))
            signal = np.vstack((signal,extra))
            ids,weights = dense.descend(ids,weights)
        else:
            edge = np.empty((0,2),np.int32)
        np.savez(file,xyz=xyz,faces=faces,normals=normals.astype('f'),signal=signal,edge=edge)
        tests.append(dense.interpolate(signal[:,0],faces[ids],weights))
        results.append(dict(organoid=name,side=side,level=level,sites=len(xyz),
                            finite=np.isfinite(signal[:,0]).mean(),triangles=len(faces)))
        log(name,side,'saved',level,len(xyz))
    np.savez(dest/'probes.npz',target=target,area=area,estimates=tests,face=ids,weights=weights)
    common = np.isfinite(np.vstack([target,*tests])).all(0)
    for result,approx in zip(results,tests):
        err = abs(target[common]-approx[common])
        result.update(mae=np.average(err,weights=area[common]),
                      rmse=np.sqrt(np.average(err**2,weights=area[common])),
                      common=area[common].sum()/area.sum(),count=common.sum())
        log(name,side,result['level'],result['mae'])
    pd.DataFrame(results).to_csv(dest/'sampling.csv',index=False)
    (dest/'source.json').write_text(json.dumps(meta,indent=2))


def load(file):
    with np.load(file) as z:
        return dict(z)


def surface(base):
    from types import SimpleNamespace
    from organograph.segmentation.bcat import SurfaceGraph
    return SurfaceGraph(SimpleNamespace(v=base['xyz'],f=base['faces']))


def levels(dest):
    base = load(dest/'level0.npz')
    top = load(dest/'level2.npz')
    with np.load(dest/'level1.npz') as z:
        edges = [z['edge'],top['edge']]
    return base,top,edges


def profiles(name,side,*,dest=None):
    from organograph.projection import directional_bcat as signal, lateral_quality
    from organograph.projection.surface_profiles import Profiles
    dest = folder(name,side) if dest is None else dest
    base, top, edges = levels(dest)
    lo, hi = lateral_quality.limits(surface(base),base['signal'])
    minimum = np.maximum(180.,.25*np.nanmedian(hi-lo,axis=0))
    scale = np.maximum(hi-lo,minimum)
    low = signal.lift(lo,edges)
    span = signal.lift(scale,edges)
    values = ((top['signal']-low)/span).astype('f')
    np.savez(dest/'contrast.npz',low=lo,span=scale,minimum=minimum,images=values)
    log(name,side,'range',np.nanmedian(hi-lo,0),minimum)
    probe = Profiles(base['faces'],top['xyz'],top['faces'],top['normals'])
    factor = 1. if side=='basal' else .80
    result = signal.scan(probe,values,scale=factor)
    log(name,side,'peaks/gaps/valid',result['peak'].sum(),result['gap'].sum(),result['valid'].mean(),
        'width',np.nanpercentile(result['width'][result['peak'],0],[10,50,90]))
    np.savez(dest/'profiles.npz',factor=factor,**result)


RADII = {'basal':(8.,12.,16.),'apical':(4.5,6.5,8.5)}


def estimate(name,side,*,dest=None):
    from organograph.projection import directional_bcat as signal
    dest = folder(name,side) if dest is None else dest
    base,top,edges = levels(dest)
    data = load(dest/'profiles.npz')
    mesh = surface(base)
    x = top['xyz']
    # Hold out whole spatial blocks, not scattered pixels on the same side.
    _, block = np.unique(np.floor(x/(4. if side=='basal' else 2.5)),axis=0,return_inverse=True)
    hide = np.random.default_rng(42).random(block.max()+1)[block.ravel()]<.25
    rows = []
    for radius in RADII[side]:
        model = signal.regions(mesh,base['normals'],x,top['normals'],edges,data,radius,exclude=hide)
        m = signal.direction(model,top['normals'],data['axis'],edges)
        for tag,group in [('all',hide),('confident',hide&(m['confidence']>.35))]:
            ok = group&data['peak']
            def error(pred):
                return np.mean(np.abs(np.log(pred[ok]/data['width'][ok,0])))
            stats = dict(organoid=name,side=side,radius=radius,group=tag,n=ok.sum(),
                         round_mae=error(m['isotropic']),directional_mae=error(m['expected']),
                         guarded_mae=error(m['isotropic']*(m['expected']/m['isotropic'])**m['confidence']))
            log(name,side,radius,tag,ok.sum(),*(round(stats[k+'_mae'],4) for k in ('round','directional','guarded')))
            rows.append(stats)
    pd.DataFrame(rows).to_csv(dest/'width_check.csv',index=False)
    model = signal.regions(mesh,base['normals'],x,top['normals'],edges,data,RADII[side][1])
    np.savez(dest/'width_model.npz',**model,excluded=hide)
    m = signal.direction(model,top['normals'],data['axis'],edges)
    log(name,side,'confidence',np.percentile(m['confidence'],[10,50,90]),'ratio',np.percentile(m['ratio'],[10,50,90]))
    np.savez(dest/'direction.npz',**m)



def variants(data,model):
    from organograph.projection.directional_bcat import Correction, correct
    main, bridge = correct(data,model)
    soft = correct(data,model,Correction(gain=.55,regularization=.60))[0]
    strong = correct(data,model,Correction(gain=1.3,regularization=.055,peak_limit=.40))[0]
    uniform = correct(data,model,isotropic=True)[0]
    return dict(dense=np.zeros_like(main),round=uniform,soft=soft,sharp=main,strong=strong,
                bridge=bridge,combined=main+bridge)


def mass(top,dest):
    with np.load(dest/'probes.npz') as z:
        return np.bincount(top['faces'].ravel(),weights=np.repeat(z['area']/48,48),
                           minlength=len(top['xyz']))


def extended(probe,images,data,m,details=None):
    from organograph.projection import directional_bcat as signal
    trials = variants(data,m)
    _,selected = signal.restore(probe,images,data,m)
    axis = selected['axis']
    along = signal.along_filter(probe,images,data)
    bridge = trials['bridge']
    trials['pointwise'] = np.where(bridge>0,np.maximum(bridge,selected['guarded']),selected['guarded'])
    revised = np.where(bridge>0,np.maximum(axis,bridge),axis+np.minimum(0.,along))
    ripple,tangent,coherence = signal.fringe_filter(probe,images,float(data['factor']))
    ripple[~data['valid']] = 0.
    if details is not None:
        details.update(tangent=tangent,coherence=coherence,residual=ripple)
    # Limit positive lobes without direct support. Allow the shoulder
    # reduction where a supported ridge lies close to the sample.
    guarded = selected['guarded']
    # No cumulative brightening of gaps by both continuity filters.
    addition = np.where(bridge>0,np.maximum(.80*ripple,bridge),.80*ripple)
    stable = np.where(bridge>0,np.maximum(guarded,addition),guarded+addition)
    stable = np.clip(stable,-.22,.27)
    stable = np.where(stable<0,np.maximum(stable,np.minimum(0.,.10-images[:,0])),stable)
    trials.update(along=along,revised=revised,fringe=ripple,stable=stable,**selected)
    return trials


def correct(name,side,*,dest=None):
    from organograph.projection import directional_bcat as signal
    from organograph.projection.surface_profiles import Profiles
    dest = folder(name,side) if dest is None else dest
    base,top,edges = levels(dest)
    data = load(dest/'profiles.npz')
    m = load(dest/'direction.npz')
    fields = load(dest/'contrast.npz')
    x = fields['images'][:,0]
    area = mass(top,dest)
    probe = Profiles(base['faces'],top['xyz'],top['faces'],top['normals'])
    details = {}
    trial = extended(probe,fields['images'],data,m,details)
    delta = trial['selected']
    np.savez(dest/'fringes.npz',**details)
    new = top['signal'][:,0]+signal.lift(fields['span'][:,0],edges)*delta
    assert np.isfinite(delta).all() and not np.any(delta[~data['valid']])
    np.testing.assert_array_equal(np.isfinite(new),np.isfinite(x))
    np.savez(dest/'corrected.npz',mean=new.astype('f'),images=x+delta,**trial)
    idx = np.flatnonzero(data['peak'])
    z = np.column_stack([x+d for d in trial.values()])
    step = .25*float(data['factor'])
    s = probe.sample(idx,data['axis'][idx,None],step*np.arange(1,9),z)[:,0]
    y = np.concatenate((s[:,0,::-1],z[idx,None],s[:,1]),axis=1)
    w,prom = signal.widths(y,step)
    np.testing.assert_allclose(w[:,0],data['width'][idx,0],atol=2.e-4)
    align = np.abs((data['axis']*m['axis']).sum(1))
    conf = m['confidence']>.35
    np.savez(dest/'measured.npz',ids=idx,methods=list(trial),width=w,prominence=prom)
    np.savez(dest/'curves.npz',distance=step*np.arange(-8,9),**{
        key:np.nanmean(y[mask[idx]][:,:,[0,list(trial).index('selected')]],axis=0)
        for key,mask in [('broad',conf&(align>.866)),('narrow',conf&(align<.5))]})
    g = data['gap']
    tangent = np.cross(top['normals'][idx],data['axis'][idx])
    arms = probe.sample(idx,tangent[:,None],step*np.array([1.,2.]),z)[:,0]
    rough = abs(arms.mean(1)-z[idx,None])
    result = []
    for j,(key,d) in enumerate(trial.items()):
        for label,check in [('all',np.ones(len(idx),bool)),('broad',(conf&(align>.866))[idx]),
                            ('narrow',(conf&(align<.5))[idx]),('uncertain',(~conf)[idx])]:
            result.append(dict(organoid=name,side=side,method=key,group=label,n=check.sum(),
                  area_changed=np.average(abs(d)>.02,weights=area),
                  decreased=np.average(d<-.02,weights=area),
                  below_floor=np.sum((d<0)&(x+d<.10)),
                  bright_spike=np.sum((d>.10)&(data['support']<.1)),
                  p99_change=np.percentile(abs(d),99),avg_change=np.average(abs(d),weights=area),
                  width=np.nanmedian(w[check,j]),mean_width=np.nanmean(w[check,j]),
                  ripple=np.nanmean(rough[check,0,j]),longer=np.nanmean(rough[check,1,j]),
                  prominence=np.mean(prom[check,j]),lost=np.sum(~np.isfinite(w[check,j])),
                  shift=np.mean(abs(np.argmax(y[check,6:11,j],1)-np.argmax(y[check,6:11,0],1))>=2),
                  dark_new=np.sum((x<.20)&(x+d>.46)),gaps=g.sum(),lifted=((d>.02)&g).sum(),
                  crossed=((x+d>=.46)&g).sum(),persistence=data['persist'][idx[check]].mean()))
    pd.DataFrame(result).to_csv(dest/'corrections.csv',index=False)
    log(name,side,'broad',[(row['method'],round(float(row['width']),3),round(float(row['area_changed']),4))
                           for row in result if row['group']=='broad'])



def challenge(name,side):
    """Known perturbations of real membrane profiles. No training on patch IDs."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    from organograph.projection import directional_bcat as signal
    from organograph.projection.surface_profiles import Profiles
    dest = folder(name,side)
    base,top,edges = levels(dest)
    data = load(dest/'profiles.npz')
    x = load(dest/'contrast.npz')['images']
    scale = float(data['factor'])
    rng = np.random.default_rng(413)
    good = data['peak']&(data['persist']>.8)&(data['support']>.7)
    candidates = np.flatnonzero(good&(data['width'][:,0]<1.35*scale))
    ids = rng.choice(candidates,min(len(candidates),8000),replace=False)
    truth = data['cross'][ids]
    rows = []
    def report(test,amount,method,a,b,c,**kwargs):
        error = abs(b-c)
        rows.append(dict(organoid=name,side=side,test=test,amount=amount,method=method,n=len(a),
                         initial=abs(a-c).mean(),mae=error.mean(),gain=1-error.mean()/abs(a-c).mean(),
                         worse=(error>abs(a-c)+.02).mean(),delta=(abs(b-a)>.02).mean(),**kwargs))
    # Isolate inverse-filter sensitivity. Supply the blur scale to the filter,
    # then perturb it. The detector is scored separately on held-out regions.
    for sigma in [.20,.35,.50]:
        y = gaussian_filter1d(truth,sigma/.25,axis=1,mode='nearest')
        noise = rng.normal(0,.035,size=y.shape).astype('f')
        for ratio in [.60,1.,1.4]:
            d = dict(cross=y+noise,factor=scale,valid=np.ones(len(y),bool),
                     support=np.ones(len(y)),persist=np.ones(len(y)),flank=data['flank'][ids],
                     fill=np.zeros(len(y)),arm=data['arm'][ids])
            m0 = dict(narrow=np.zeros(len(y)),expected=np.full(len(y),2.355*scale*sigma*ratio),
                      confidence=np.ones(len(y)),isotropic=np.full(len(y),2.355*scale*sigma*ratio))
            for key,add in variants(d,m0).items():
                if key in ('soft','sharp','strong'):
                    a = d['cross'][:,8]
                    report('smear',sigma*scale,key,a,a+add,truth[:,8],ratio=ratio)
    # Spatially separated peaks. Attenuate a small region, leaving both arms.
    # Run orientation, support and gap detection afresh on the altered signal.
    probe = Profiles(base['faces'],top['xyz'],top['faces'],top['normals'])
    xyz = top['xyz']
    viable = good & (data['rise'][:,1:].min(1)>.25) & (data['arm']>.6)
    idx = np.flatnonzero(viable)
    tree = cKDTree(xyz[idx])
    active = np.ones(len(idx),bool)
    ids = []
    for i in rng.permutation(len(idx)):
        if active[i]:
            ids.append(idx[i])
            active[tree.query_ball_point(xyz[idx[i]],2.6*scale)] = False
    ids = np.asarray(ids)
    dist,owner = cKDTree(xyz[ids]).query(xyz,distance_upper_bound=.55*scale)
    original = x[ids,0]
    for width in [.22,.45]:
        selected = np.flatnonzero(dist<=width*scale)
        for tag in ('first','last','both'):
            altered = x.copy()
            fraction = np.array([.50,1,0] if tag=='first' else [.50,0,1] if tag=='last' else [1,1,1])
            floor = x[ids]-data['rise'][ids]
            altered[selected] -= np.maximum(0.,x[selected]-floor[owner[selected]])*fraction
            d = signal.probes(probe,altered,ids,scale)
            d['factor'] = scale
            delta = signal.continuity(altered[ids],d)
            a = altered[ids,0]
            full = .75*d['fill']
            dark = full*(1-signal.ramp(a,.46,.75))
            for method,change in [('untapered',full),('brightness only',dark)]:
                report(method,width*scale,tag,a,a+change,original,changed=int((change>.001).sum()))
            report('interruption',width*scale,tag,a,a+delta,original,
                   changed=int((delta>.001).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(dest/'challenge.csv',index=False)
    log(name,side,len(ids),'interruption',result[result.test=='interruption'].gain.round(3).tolist())



def inspect(name,side):
    """Regional quality maps and fixed reference locations for inspection only."""
    from organograph.projection.adaptive import AdaptiveParameters, _neighborhoods
    from organograph.projection.membrane_tracking import _basis
    from scipy.spatial import cKDTree
    dest = folder(name,side)
    base,top,edges = levels(dest)
    mesh = surface(base)
    x = top['xyz']
    data = load(dest/'profiles.npz')
    radius = RADII[side][1]
    balls, spread = _neighborhoods(mesh,AdaptiveParameters(radius_um=radius,site_spacing_um=.36*radius))
    area = mass(top,dest)
    m = load(dest/'direction.npz')
    d = load(dest/'corrected.npz')
    v = data['valid']
    h = data['peak']
    g = data['gap']
    near = v & (data['support']>.30) & (data['arm']>.49)
    def average(values):
        # Conservative restriction to the original graph, for metrics only.
        a = area*values
        for e in reversed(edges):
            n = len(a)-len(e)
            a = a[:n]+np.bincount(e.ravel(),weights=np.repeat(.5*a[n:],2),minlength=n)
        return spread@(balls@(a/mesh.area))
    def ratio(a,b):
        return (average(a)/np.maximum(average(b),1.e-10)).astype('f')
    local = dict(interruptions=ratio(g,near),depth=ratio(near*data['persist'],near),
                 width=ratio(np.where(h,data['width'][:,0],0.),h),
                 change=ratio(abs(d['selected']),v),recovery=ratio(d['bridge'],v),
                 ripples=ratio(abs(d['fringe']),v))
    np.savez(dest/'local.npz',**local)
    nz = top['normals'][:,2]
    confident = m['confidence']>.35
    use = confident & (abs(nz)<.85)
    cosine = abs(m['axis'][:,2])/np.sqrt(np.clip(1.-nz*nz,1.e-6,1.))
    angle = np.degrees(np.arccos(np.clip(cosine,0,1.)))
    p = load(dest/'width_model.npz')
    # Frozen width model, fitted with the spatial holdout excluded (middle radius).
    from organograph.projection import directional_bcat as signal
    held = signal.regions(mesh,base['normals'],x,top['normals'],edges,data,radius,exclude=p['excluded'])
    pred = signal.direction(held,top['normals'],data['axis'],edges)
    observed = np.log(data['width'][:,0]/pred['isotropic'])
    # Compare against a model that assumes the largest width follows projected Z.
    u = 2*data['axis'][:,2]**2-(1.-nz**2)
    train = h & ~p['excluded']
    alpha = np.sum(u[train]*np.clip(observed[train],-.6,.6))/np.sum(u[train]**2)
    test = h & p['excluded']
    local_pred = np.log(pred['expected']/pred['isotropic'])
    def error(a):
        return np.mean(abs((observed-a)[test]))
    stats = dict(organoid=name,side=side,confident_area=np.average(confident,weights=area),
                 angle_z=np.median(angle[use]),aligned_area=np.average(angle[use]<30,weights=area[use]),
                 z_slope=alpha,no_direction=error(0.),projected_z=error(u*alpha),
                 local=error(local_pred),half_each=error(.5*(local_pred+u*alpha)),
                 profiles=int(h.sum()),gaps=int(g.sum()),valid_area=np.average(v,weights=area))
    pd.DataFrame([stats]).to_csv(dest/'orientation.csv',index=False)
    log(name,side,'Z vs local',stats['projected_z'],stats['local'],stats['half_each'])
    # Use pre-existing patch numbers strictly as bookmarks. No refitting.
    if side=='basal':
        import inspect_bcat_curvature as views
        viewer = views.comparison(name,[])
        net = viewer.base
        np.testing.assert_array_equal(mesh.f,net.geometry.surface.f)
        np.testing.assert_allclose(mesh.v,net.geometry.surface.v)
        cells, corners = net.cells,net.xyz
    else:
        source = basal.EXPORTS/'bcat_apical_polygons/default/manifest.json'
        path = Path(json.loads(source.read_text())['records'][name]['folder'])
        with np.load(path/'polygons.npz') as z:
            corners = dict(zip(z['corner_ids'],z['corners']))
        cells = {int(k):v for k,v in json.loads((path/'cycles.json').read_text()).items()}
    keys = sorted(cells)
    vertices = [np.array([corners[j] for j in cells[i]]) for i in keys]
    center = np.stack([t.mean(0) for t in vertices])
    owner = cKDTree(mesh.v).query(center)[1]
    normal = base['normals'][owner].astype(float)
    if side=='basal':
        normal = np.stack([net.cell_normals[k] for k in keys])
        d = viewer.field['direction'][owner]
        vertical = unit(d-normal*(normal*d).sum(1)[:,None])
        basis = np.stack([np.cross(vertical,normal),vertical],2)
    else:
        basis = _basis(normal).transpose(0,2,1)
    r = np.maximum(6. if side=='basal' else 4.5,
                   [np.max(abs((t-c)@b))+(3. if side=='basal' else 2.) for t,c,b in zip(vertices,center,basis)])
    np.savez(dest/'locations.npz',ids=keys,center=center,basis=basis,radius=r,owner=owner)



def stress(name,side):
    """Add blur along projected X and repeat detection blind to its direction."""
    from organograph.projection import directional_bcat as signal
    from organograph.projection.surface_profiles import Profiles
    dest = folder(name,side)
    base,top,edges = levels(dest)
    n = top['normals']
    x = load(dest/'contrast.npz')['images']
    probe = Profiles(base['faces'],top['xyz'],top['faces'],n)
    scale = 1. if side=='basal' else .80
    axis = np.array([1.,0.,0.])-n[:,:1]*n
    length = np.linalg.norm(axis,axis=1)
    axis = unit(axis)
    out = x.copy()
    distances = .20*scale*np.arange(1,8)
    for begin in range(0,len(x),32768):
        ids = np.arange(begin,min(begin+32768,len(x)))
        y = probe.sample(ids,axis[ids,None],distances,x)[:,0]
        ok = np.isfinite(y).all((1,2,3))
        i = ids[ok]
        w = np.exp(-.5*(distances/(.40*scale*length[i,None].clip(.01)))**2)
        out[i] = (x[i]+np.einsum('ij,ijk->ik',w,y[ok].sum(1)))/(1+2*w.sum(1,keepdims=True))
    data = signal.scan(probe,out,scale)
    data['factor'] = scale
    model = signal.regions(surface(base),base['normals'],top['xyz'],n,edges,data,RADII[side][1])
    m = signal.direction(model,n,data['axis'],edges)
    log(name,side,'redetected',data['peak'].sum())
    np.savez(dest/'stress.npz',image=out,**{'model_'+k:v for k,v in m.items()},
             **{k:data[k] for k in ('axis','support','persist','fill','valid','peak','arm','flank','cross','factor')})
    evaluate_stress(name,side)


def evaluate_stress(name,side):
    """Re-evaluate filters on the stored synthetic detection."""
    from organograph.projection import directional_bcat as signal
    from organograph.projection.surface_profiles import Profiles
    dest = folder(name,side)
    base,top,edges = levels(dest)
    area = mass(top,dest)
    n = top['normals']
    x = load(dest/'contrast.npz')['images'][:,0]
    probe = Profiles(base['faces'],top['xyz'],top['faces'],n)
    original = load(dest/'direction.npz')
    trial = load(dest/'stress.npz')
    m = {k:trial.pop('model_'+k) for k in original}
    data = trial
    out = data.pop('image')
    variants = extended(probe,out,data,m)
    y = out[:,0]
    diffuse = original['ratio']<1.17
    eligible = (abs(n[:,0])<.6)&data['valid']&np.isfinite(x)
    rows = []
    for group,mask in [('whole',np.isfinite(x)),('transverse',eligible),('initially weak',eligible&diffuse),
                       ('confident',eligible&(m['confidence']>.35))]:
        a = area[mask]
        def avg(value):
            return np.average(value[mask],weights=a)
        loss = abs(x-y)
        before = avg(loss)
        for key,d in variants.items():
            error = abs(x-(y+d))
            rows.append(dict(organoid=name,side=side,method=key,group=group,n=mask.sum(),
                   weight=a.sum()/area.sum(),initial=before,mae=avg(error),gain=1-avg(error)/before,
                   worse=avg(error>loss+.02),better=avg(error<loss-.02),
                   aligned_before=avg(abs(original['axis'][:,0])>.866*np.sqrt(np.maximum(0.,1-n[:,0]**2))),
                   aligned_after=avg(abs(m['axis'][:,0])>.866*np.sqrt(np.maximum(0.,1-n[:,0]**2)))))
    scores = pd.DataFrame(rows)
    scores.to_csv(dest/'stress.csv',index=False)
    log(name,side,'recovery',scores[scores.group=='whole'].gain.round(4).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['project','stress','evaluate_stress','inspect','challenge','correct','estimate','profiles'])
    parser.add_argument('--names',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    args = parser.parse_args()
    for name in args.names:
        for side in args.sides:
            globals()[args.stage](name,side)
