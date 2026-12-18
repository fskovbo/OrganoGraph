"""Build the common sheet map and recover 3D cells from a basal network."""
import argparse
from dataclasses import replace
import json
from time import perf_counter
import numpy as np
import pandas as pd

from run_cell_apical import folder,io,NAMES,OUT
from organograph.segmentation import shell_map as sm,cell_caps as cc
from organograph.segmentation.apical_registration import Warp,Registration
from run_cell_apical import Ridges


def mesh(name,side,coarse=False):
    with np.load(io.field_dir(name,side)/'level0.npz') as z:
        v,f = z['xyz'],z['faces']
    if coarse:
        f = sm.parent(f)
        if side=='apical':
            f = sm.parent(f)
        v = v[:f.max()+1]
    return v,f


def sheets(name,run='flow'):
    b,f = mesh(name,'basal')
    a,g = mesh(name,'apical')
    with np.load(OUT/name/'map'/(run+'.npz')) as z:
        s = sm.prolong(z['basal'],f)
        u = z['apical']
    if len(u)!=len(a):
        if len(u)!=sm.parent(g).max()+1:
            u = sm.prolong(u,sm.parent(g))
        u = sm.prolong(u,g)
    return sm.Sheet(b,f,s),sm.Sheet(a,g,u)


def calibrate(name,*,compare=False):
    start = perf_counter()
    root = folder(name,'map')
    b,f = mesh(name,'basal',True)
    a,g = mesh(name,'apical',True)
    s = sm.sphere(b,f)
    outer = sm.Sheet(b,f,s)
    src = io.field_dir(name,'apical')
    info = io.read(src/'source.json')
    with np.load(info['field']) as z,np.load(src/'tracks.npz') as t:
        y = sm.guide(a,b,f,t['points'][:len(a),10],z['direction'],np.zeros(3))
    rows = []
    trace = []
    trials = dict(flow=(.72,1.))
    if compare:
        trials.update(unscaled=(0.,1.),soft=(.72,.5),strong=(.72,1.85))
    for run,(exponent,strength) in trials.items():
        begin = perf_counter()
        u,log = sm.correspondence(outer,a,g,y,compensate=exponent,strength=strength)
        trace.extend(dict(run=run,**row) for row in log)
        inner = sm.Sheet(a,g,u)
        d = np.linalg.norm(outer.lift(u)-y,axis=1)
        _,h,c = sm.layer_test(outer,inner)
        row = dict(name=name,run=run,power=exponent,strength=strength,median=np.median(d),
                   p90=np.percentile(d,90),height=np.median(h),maxheight=h.max(),mid=(c[2]<=0).mean(),
                   outer=(c[0]<=0).mean(),inner=(c[-1]<=0).mean(),seconds=perf_counter()-begin,
                   cumulative=perf_counter()-start)
        print(row)
        rows.append(row)
        np.savez(root/(run+'.npz'),basal=s,apical=u,guide=y)
        pd.DataFrame(rows).to_csv(root/'calibration.csv',index=False)
        pd.DataFrame(trace).to_csv(root/'continuation.csv',index=False)


def basal_data(name):
    root = OUT/name/'final'
    with np.load(root/'network.npz') as z,np.load(root/'model.npz') as m:
        cycles = json.loads(str(m['meta']))['cells']
        edges = pd.read_csv(root/'edges.csv')
        owners = cc.sides(cycles,edges[['corner_a','corner_b']].to_numpy())
        return z['segments'],z['segment_faces'],z['segment_edge'],owners


def markers(name,outer):
    final = pd.read_csv(OUT/name/'final/nuclei.csv')
    apex = io.apical(name,stage='direct')['nuclei'].set_index('cell_id')
    a = apex.reindex(final.cell_id)
    use = (~final.artificial & ~final.second_layer_flag).to_numpy() & a.valid.eq(True).values
    use &= np.isfinite(a[list('xyz')].to_numpy()).all(1)
    target = a.loc[use,list('xyz')].to_numpy()
    confidence = final.loc[use,'surface_score'].to_numpy()
    return outer.directions(final.loc[use,list('xyz')].to_numpy()),target,confidence


def cuts(sheet,seams,side):
    return cc.partition(sheet,getattr(seams,side),seams.edges,getattr(seams,side+'_face'),seams.owners)


def measure(name,run,outer,inner,field,network,landmarks,root):
    seam = cc.trace(outer,inner,*network)
    cap = cuts(inner,seam,'apical')
    ids = np.unique(seam.owners)
    area = cap.areas()[ids]
    r = field.score(seam.apical[seam.edges])
    ray,goal,weight = landmarks
    miss = np.linalg.norm(inner.lift(ray)-goal,axis=1)
    b = sm.layer_test(outer,inner)
    h,c = b[1:]
    peri = sum(np.bincount(c,np.linalg.norm(np.diff(seam.apical[seam.edges],axis=1)[:,0],axis=1))
               for c in seam.owners.T)[ids]
    table = pd.DataFrame(dict(patch_id=ids,area=area,shape=peri/np.sqrt(area)))
    table.to_csv(root/(run+'_area.csv'),index=False)
    return dict(name=name,run=run,**r,q90=table['shape'].quantile(.9),median=np.median(area),minimum=area.min(),maximum=area.max(),
                tiny=int((area<2.).sum()),large=int((area>60.).sum()),
                marker=np.median(miss),marker90=np.percentile(miss,90),
                height=np.median(h),mid=(c[2]<=0).mean(),outer=(c[0]<=0).mean(),inner=(c[-1]<=0).mean())


VARIANTS = dict(ridge=Warp(),pressure=Warp(pressure=.5,ridge=0.),
                mixed=Warp(pressure=.24),markers=Warp(nuclei=1.5,pressure=.24))


class Independent:
    """Independent apical shared contours as soft oriented features."""
    def __init__(self,name,policy):
        from scipy.spatial import cKDTree
        import igl
        v,f = mesh(name,'apical')
        with np.load(OUT/name/'apical'/policy/'joint/network.npz') as z:
            x,i = z['segments'],z['segment_faces']
        normal = igl.per_face_normals(v,f,np.zeros(3))[i]
        self.x = x.mean(1)
        self.axis = sm.unit(np.cross(x[:,1]-x[:,0],normal))
        self.w = np.ones(len(x))
        self.tree = cKDTree(self.x)


MORE = dict(free=Warp(anchor=.044,radius=1.28,smooth=.70),
            tissue=Warp(anchor=.06,radius=1.15,smooth=.78,nuclei=.22,pressure=.035),
            contours=Warp(anchor=.06,radius=1.15,smooth=.78,independent=1.),
            combined=Warp(anchor=.06,radius=1.15,smooth=.78,nuclei=.22,pressure=.035,independent=.45))


FINE = dict(local=Warp(anchor=.055,radius=1.15,smooth=.92,nuclei=.12,pressure=.05,independent=.22),
            gentle=Warp(anchor=.079,radius=1.02,smooth=1.0,nuclei=.10,pressure=.13,independent=.16),
            close=Warp(anchor=.035,radius=1.25,smooth=.64,nuclei=.09,pressure=.035,independent=.12))


def independent_index(name):
    """Reuse the independently segmented apical reference, including its open charts."""
    from run_cell_apical import fit, joint_fit
    root = OUT/name/'apical/flexible/joint'
    path = fit.folder(name,'apical',fit.complete(name,'apical','clean'))
    net = fit.study.fit.restore(root/'model.npz',path/'partition.npz',fit.shape(name,'apical'))
    net = fit.study.load_curves(net,root/'curves.npz')
    return joint_fit.PatchIndex(net)


def overlap(cap,index,*,subdivide=False):
    """Approximate intersection over union on one shared mesh in square microns.

    Sample each exact cap triangle at its centroid, or the centroids of four
    equal subtriangles. Gaps and ambiguous chart hits receive no overlap.
    """
    from run_cell_apical import SCALE
    weights = sm.face_area(cap.xyz,cap.faces)
    xyz = cap.xyz[cap.faces]
    center = xyz.mean(axis=1)
    samples = [center]
    if subdivide:
        samples.extend((center+vertex)*.5 for vertex in xyz.transpose(1,0,2))
    n = max(index.regions)+1
    count = max(cap.patch)+1
    shared = np.zeros((count,n))
    for sample in samples:
        owners,hits = index.locate(sample*SCALE)
        use = hits==1
        np.add.at(shared,(cap.patch[use],owners[use]),weights[use]/len(samples))
    ids = np.unique(cap.patch)
    area = cap.areas()[ids]
    other = shared.sum(0)
    common = shared[ids]
    score = common/(area[:,None]+other[None]-common)
    best = score.argmax(1)
    i = np.arange(len(ids))
    valid = score[i,best]>0
    return pd.DataFrame(dict(patch_id=ids,independent_id=np.where(valid,best,-1),
            independent_area_um2=np.where(valid,other[best],np.nan),
            independent_iou=score[i,best],independent_coverage=common.sum(1)/area,
            mutual_match=valid & (score.argmax(0)[best]==i)))


def matched_edges(name,outer,inner,network):
    """Offer landmarks only when two reciprocal overlaps share a real apical edge."""
    from scipy.interpolate import interp1d
    path = OUT/name/'apical/flexible/joint'
    seam = cc.trace(outer,inner,*network)
    shared = overlap(cuts(inner,seam,'apical'),independent_index(name))
    shared.to_csv(OUT/name/'map/landmark_reference.csv',index=False)
    keep = shared.mutual_match & (shared.independent_iou>.28)
    lookup = {r.patch_id:(r.independent_id,r.independent_iou) for r in shared[keep].itertuples()}
    with np.load(path/'network.npz') as z:
        seg,edge = z['segments'],z['segment_edge']
    edges = pd.read_csv(path/'edges.csv')
    groups = {tuple(sorted([a,b])):i for i,a,b in zip(edges.edge_id,edges.cell_a,edges.cell_b)}
    # Match the two arclength parameterizations. The two fits can number
    # their endpoints in opposite order, so choose the lower-residual order.
    def arc(x):
        length = np.r_[0.,np.linalg.norm(np.diff(x,axis=0),axis=1).cumsum()]
        return interp1d(length/length[-1],x,axis=0)(np.linspace(.08,.92,6)),length[-1]
    ref,target,mass = [],[],[]
    for k,(a,b) in enumerate(network[-1]):
        if a not in lookup or b not in lookup:
            continue
        i,c = lookup[a]
        j,d = lookup[b]
        h = groups.get(tuple(sorted([i,j])))
        if h is None:
            continue
        piece = seg[edge==h]
        ids = seam.edges[seam.edge_id==k]
        route = np.r_[ids[:,0],ids[-1,1]]
        x,l = arc(seam.apical[route])
        y,m = arc(np.vstack((piece[:,0],piece[-1,1])))
        if l<.2 or m<.2:
            continue
        if np.sum((y-x)**2)>np.sum((y[::-1]-x)**2):
            y = y[::-1]
        delta = np.linalg.norm(y-x,axis=1)
        if np.median(delta)>1.65:
            continue
        ref.append(x)
        target.append(y)
        mass.append(min(l,m)/6*np.clip((min(c,d)-.25)/.30,0.,1.)/(1.+(delta/1.1)**2))
    if not ref:
        raise ValueError('No shared sides with reciprocal apical overlap')
    print(name,len(ref),'matched sides of',len(network[-1]))
    return inner.directions(np.concatenate(ref)),np.concatenate(target),np.concatenate(mass)


def align(name,variants=VARIANTS,*,resolution=1,calibration='flow',steps=(3,7),guides=False):
    from dataclasses import asdict
    start = perf_counter()
    root = folder(name,'map')
    outer,inner = sheets(name,calibration)
    data = basal_data(name)
    landmarks = markers(name,outer)
    field = Ridges(name,'apical')
    s = np.load(root/(calibration+'.npz'))['basal']
    def evaluate(key,**values):
        o,i = sheets(name,key)
        row = measure(name,key,o,i,field,data,landmarks,root)
        row.update(**values,seconds=perf_counter()-start)
        print(name,key,*[f'{k}={row[k]:.4g}' for k in ('aligned','tiny','large','marker','q90','inner','seconds')])
        return row
    if variants is VARIANTS or guides:
        records = [evaluate(k) for k in ['flow','soft','strong','unscaled'] if (root/(k+'.npz')).exists()]
        pd.DataFrame(records).to_csv(root/'guide_scores.csv',index=False)
    if resolution==1:
        g = sm.parent(inner.faces)
        inner = sm.Sheet(inner.xyz[:g.max()+1],g,inner.rays[:g.max()+1])
    independent = Independent(name,'flexible') if any(p.independent for p in variants.values()) else None
    volume = None
    if any(p.lateral for p in variants.values()):
        from run_bcat_signal import registered
        volume = registered.two.volume(name)
    targets = matched_edges(name,outer,inner,data) if any(p.paired for p in variants.values()) else None
    fit = Registration(outer,inner,*data[:2],field,landmarks=landmarks,
                       independent=independent,volume=volume,network=data,targets=targets)
    for variant,settings in variants.items():
        trace,scores = [],[]
        begin = perf_counter()
        for u,log in fit.run(settings,max(steps)):
            trace.append(log)
            if log['step'] not in steps:
                continue
            key = variant+str(log['step'])
            sec = perf_counter()-begin
            np.savez(root/(key+'.npz'),basal=s,apical=u)
            scores.append(evaluate(key,**asdict(settings),**log,fit_seconds=sec,
                                   resolution=resolution,calibration=calibration))
            begin = perf_counter()-sec
            pd.DataFrame(trace).to_csv(root/(variant+'_trace.csv'),index=False)
            pd.DataFrame(scores).to_csv(root/(variant+'_scores.csv'),index=False)


ELASTIC = Warp(anchor=.057,radius=1.28,smooth=.81,nuclei=.26,pressure=.052,independent=.22)


SELECT = replace(FINE['close'],lateral=.20,pressure=.052,nuclei=.16,tension=.45,onset=4.8)
LINK = replace(SELECT,tension=.38,onset=4.75)

PHYSICAL = dict(elastic=(.85,.85,1.),density=(2.8,.85,1.),
                rounder=(1.8,1.,.53),bonded=(1.55,1.,1.48))


def calibrate_physical(name,variants=PHYSICAL):
    start = perf_counter()
    root = folder(name,'map')
    b,f = mesh(name,'basal',True)
    a,g = mesh(name,'apical',True)
    with np.load(root/'flow.npz') as z:
        outer = sm.Sheet(b,f,z['basal'])
        inner = sm.Sheet(a,g,z['apical'])
        targets = z['guide']
    data = basal_data(name)
    field = Ridges(name,'apical')
    landmarks = markers(name,sheets(name)[0])
    records = []
    for run,(pressure,conformal,anchor) in variants.items():
        u,log = sm.physical(outer,inner,targets,pressure=pressure,conformal=conformal,anchor=anchor)
        np.savez(root/(run+'.npz'),basal=outer.rays,apical=u,guide=targets)
        pd.DataFrame(log).to_csv(root/(run+'_solve.csv'),index=False)
        row = measure(name,run,*sheets(name,run),field,data,landmarks,root)
        row.update(pressure=pressure,conformal=conformal,anchor=anchor,seconds=perf_counter()-start)
        print(name,run,*[f'{k}={row[k]:.4g}' for k in ('aligned','tiny','large','minimum','maximum','marker','mid','outer','inner','seconds')])
        records.append(row)
        pd.DataFrame(records).to_csv(root/'physical_scores.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['map','calibrate','align','more','fine','soft','physical','adjust','lateral','hybrid','shape','select','linked'])
    parser.add_argument('name',choices=NAMES)
    args = parser.parse_args()
    if args.stage=='linked':
        p = LINK
        align(args.name,dict(resume=p,linked=replace(p,paired=1.),pinned=replace(p,paired=4.)),
              calibration='strong_fit12',resolution=2,steps=(5,10))
    elif args.stage=='select':
        variants = dict(select=SELECT,compact=replace(SELECT,tension=.26,onset=4.05))
        align(args.name,variants,calibration='strong',resolution=2,steps=(8,14,20))
    elif args.stage=='shape':
        variants = dict(roundmild=replace(ELASTIC,tension=.18,lateral=.18),
                        roundfirm=replace(ELASTIC,tension=.72,lateral=.18),
                        roundfree=replace(FINE['close'],tension=.38,lateral=.18,pressure=.085))
        align(args.name,variants,calibration='strong',steps=(6,12,18))
    elif args.stage=='hybrid':
        variants = dict(hybrid=replace(FINE['close'],lateral=.38,pressure=.052,nuclei=.16),
                        passive=replace(FINE['close'],lateral=.14,pressure=.026,nuclei=.14))
        align(args.name,variants,calibration='strong',resolution=2,steps=(8,14))
    elif args.stage=='lateral':
        variants = dict(side_soft=replace(ELASTIC,lateral=.42),
                        side_joint=replace(ELASTIC,lateral=1.5),
                        side_main=replace(ELASTIC,lateral=4.,pressure=.14))
        align(args.name,variants,calibration='strong',steps=(6,12))
    elif args.stage=='adjust':
        for key in ('density','bonded','strong','flow'):
            align(args.name,{key+'_fit':ELASTIC},calibration=key,steps=(6,12))
    elif args.stage=='physical':
        calibrate_physical(args.name)
    elif args.stage=='fine':
        align(args.name,FINE,resolution=2,steps=(5,10,16))
    elif args.stage=='soft':
        align(args.name,{'softmix':FINE['local'],'softgentle':FINE['gentle']},
              calibration='soft',steps=(6,12))
    elif args.stage=='more':
        align(args.name,MORE,steps=(4,9,16))
    elif args.stage=='align':
        align(args.name)
    else:
        calibrate(args.name,compare=args.stage=='calibrate')
