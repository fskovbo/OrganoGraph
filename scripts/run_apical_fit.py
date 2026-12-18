"""Independent apical fits using the basal contour and repair stages."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import pandas as pd

import run_cell_apical as ap
from run_bcat_contours import (bcat, poly, contours, joint_fit, study, fit, lift, RefinedEvidence)
from organograph.segmentation import membrane_repair as mr
from organograph.segmentation.membrane_splines import Splines

ROOT = ap.io.ROOT/'bcat_apical_match'
S = ap.SCALE
START = perf_counter()


def log(name,*args):
    print(name,round(perf_counter()-START,1),*args,flush=True)


def folder(name, *args):
    path = ROOT.joinpath(name,*args)
    path.mkdir(exist_ok=True,parents=True)
    return path


def prepare(name):
    """Treat near and far depth as replicates and enhance coherent lines across their width."""
    path = fit.source_dir(name,'apical')
    base,top,edges = fit.sig.levels(path)
    s = bcat.SurfaceGraph(fit.shape(name,'apical'))
    n = len(s.v)
    with np.load(path/'contrast.npz') as z, np.load(path/'clean/partition.npz') as p:
        images = z['images']
        info = contours.weak_signal(s,images[:n,1:],p['quality'],cap=1.75)
    with np.load(path/'corrected.npz') as z:
        old = z['images']
    with np.load(path/'profiles.npz') as z:
        cross = z['cross']
        valid = z['valid']
        persist = z['persist']
        support = z['support']
        peak = z['peak']
        arm = z['arm']
        rise = z['rise']
    # Preserve the measured mask. The flanks lie on the connected sheet even
    # at crypts where a Euclidean neighborhood would cross the lumen.
    flank = .5*(cross[:,4:7].mean(1)+cross[:,10:13].mean(1))
    conf = np.sqrt(persist*support)
    gate = np.where(valid,conf,0.)
    consensus = np.clip(np.minimum(rise[:,1],rise[:,2])/.22,0,1)
    delta = np.where(valid,gate*(.55*(images[:,0]-flank)*(.25+.75*consensus)
                               +.35*consensus*np.maximum(0.,arm-old)),0.)
    gain = lift(info['gain'][:,None],edges).ravel()
    clean = old+np.maximum(0.,old-.12)*(gain-1)
    # Separate local gain from sharpening to check their individual effects.
    variants = dict(previous=old,gain=clean,focused=clean+delta.clip(-.13,.22),
                    stronger=clean+(1.65*delta).clip(-.18,.32))
    from organograph.projection.surface_profiles import Profiles
    from organograph.projection.directional_bcat import widths
    probe = Profiles(base['faces'],top['xyz'],top['faces'],top['normals'])
    ids = np.where(peak)[0]
    with np.load(path/'profiles.npz') as z:
        axes = z['axis'][ids]
    values = np.column_stack(list(variants.values()))
    strips = probe.sample(ids,axes[:,None],.2*np.arange(1,9),values)[:,0]
    series = np.concatenate((strips[:,0,::-1],values[ids,None],strips[:,1]),axis=1)
    records = []
    for k,(key,x) in enumerate(variants.items()):
        np.testing.assert_array_equal(np.isfinite(old),np.isfinite(x))
        w,p = widths(series[:,:,k],.2)
        records.append(dict(name=name,method=key,peaks=len(ids),width_um=np.nanmedian(w),
                      prominence=np.nanmedian(p),background=np.nanmedian(x[old<.12]-old[old<.12]),
                      spike_fraction=np.nanmean(x>1.5),changed=np.mean(abs(x-old)>.05),
                      lost=np.mean(~np.isfinite(w)),off_center=np.mean(series[:,7:10,k].argmax(1)!=1)))
    out = folder(name)
    pd.DataFrame(records).to_csv(out/'signal_scores.csv',index=False)
    mass = fit.sig.mass(top,path)
    def lump(x):
        a = mass*x
        for e in reversed(edges):
            m = len(a)-len(e)
            a = a[:m]+np.bincount(e.ravel(),weights=np.repeat(.5*a[m:],2),minlength=m)
        return a
    x = variants['focused'].clip(0,2)
    mean = lump(np.nan_to_num(x))/lump(np.isfinite(x)).clip(1.e-10)
    np.savez(out/'signal.npz',**info,**{k:v.astype('f') for k,v in variants.items() if k!='gain'},
             gained=clean.astype('f'),restricted=.55*x[:n]+.45*mean)
    log(name,'signal',pd.DataFrame(records)[['method','width_um','prominence']].round(3).values)
    frame = study.curv.surface_frame(s,base['normals'],2.)
    ratio = study.curv.stretch(frame['k'],'product',study.calibration(name,'product')).clip(1,1.55)
    np.savez(out/'frame.npz',**frame,ratio=ratio)
    p = bcat.FitParameters(smoothing_um=.54,seed_prominence=.085,seed_spacing_um=2.7,
                            merge_below=.28,min_area_um2=16.,shape_index_penalty=.09)
    with np.load(out/'signal.npz') as z:
        signal = dict(normalized_excess=z['restricted'],quality=z['seed_quality'])
    part = study.curv.initialize(s,signal,frame,ratio,study.curv.Initialization(),fit_parameters=p)
    part['quality'] = info['original_quality']
    np.savez(out/'partition.npz',**part)
    log(name,'basins',len(np.unique(part['fitted'])))


def field(name,key='focused',clip=False):
    path = fit.source_dir(name,'apical')
    with np.load(path/'level0.npz') as base,np.load(path/'level2.npz') as top,np.load(ROOT/name/'signal.npz') as z:
        return RefinedEvidence(base['faces'],top['faces'],z[key].clip(0.,1. if clip else 2.))


def attach(name,net):
    with np.load(ROOT/name/'frame.npz') as z:
        prior = study.curv.ShapeMetric(net.geometry.surface,dict(z),z['ratio'])
    for c in net.cells:
        prior(net,c)
    net.shape_metric = prior
    net.evidence = field(name,clip=True)
    return net


def polygons(name):
    out = folder(name)
    if not (out/'partition.npz').exists():
        prepare(name)
    s = bcat.SurfaceGraph(fit.shape(name,'apical'))
    part = fit.sig.load(out/'partition.npz')
    labels = part['fitted'].copy()
    params = replace(fit.ap.POLYGONS,max_corner_shift_um=2.1,strip_half_width_um=.17,
                     flank_offset_um=.85,flank_weight=.29,corner_anchor_penalty=.09,
                     edge_samples=17,geometry_weight=.34,side_penalty=2.3,
                     min_context_quality=.05,merge_max_support=.42,min_improvement=.42)
    for _ in range(5):
        net,labels = poly.network_from_partition(dict(surface=s,fitted=labels,evidence=part),params)
        if not net.omitted:
            break
        log(name,'omitted',net.omitted[:5])
        try:
            labels = contours.collapse_degenerate(s,labels,part['evidence'],net.omitted)
        except ValueError:
            break
    net.set_area_targets()
    attach(name,net)
    study.fit.save_network(net,out/'seeds.npz')
    log(name,'optimizing',len(net.cells))
    pd.DataFrame(net.optimize()).to_csv(out/'optimization.csv',index=False)
    study.fit.save_network(net,out/'straight.npz')
    log(name,'straight',len(net.cells),len(poly.crossing_edges(net)))
    net,decisions = poly.improve_topology(net)
    decisions.to_csv(out/'proposals.csv',index=False)
    study.fit.save_network(net,out/'network.npz')
    log(name,'network',len(net.cells),len(joint_fit.PatchIndex(net).errors))



def restore(name,key='network'):
    root = ROOT/name
    path = root/key/'model.npz'
    if key in ['network','straight','seeds']:
        path = root/(key+'.npz')
    net = study.fit.restore(path,root/'partition.npz',fit.shape(name,'apical'))
    return attach(name,study.load_curves(net,root/key/'curves.npz'))



def trim(net):
    """Leave holes at folds and invalid charts and anchor exposed sides."""
    bad = dict(joint_fit.PatchIndex(net).errors)
    directed = {(i,j):c for c,r in net.cells.items() for i,j in zip(r,r[1:]+r[:1])}
    for c in net.cells:
        if not net.cell_shape(c)['valid']:
            bad[c] = 'invalid cycle'
    for (i,j),cells in net.edges().items():
        if len(cells)!=2 or (i,j) not in directed or (j,i) not in directed:
            for c in cells:
                bad[c] = 'folded orientation'
    for e in poly.crossing_edges(net):
        for c in net.edges()[e]:
            bad[c] = 'crossing'
    for c in bad:
        for d in (net.cells,net.cell_normals,net.source_cells,net.area_targets):
            d.pop(c,None)
    return bad


def rim(net):
    return frozenset(e for e,v in net.edges().items() if len(v)==1)


def save(name,key,net,edits=None):
    dst = folder(name,key)
    seg = ap.network(dst,net,scale=S,boundary=rim(net))
    joint_fit.validated_index(net)
    if edits is not None and len(edits):
        pd.DataFrame(edits).to_csv(dst/'edits.csv',index=False)
    score = ap.Ridges(name,'apical').score(seg)
    row = dict(name=name,step=key,cells=len(net.cells),boundary=len(rim(net)),**score)
    pd.DataFrame([row]).to_csv(dst/'score.csv',index=False)
    log(name,key,len(net.cells),len(rim(net)),round(score['aligned'],4))


def trace(name):
    """Basal contour passes, with the rim around excluded charts held fixed."""
    stages = ['initial','aligned','pair1','pair2','size','polish','exchange','retry','recheck','ends','arcs']
    done = [k for k in stages if (ROOT/name/k/'score.csv').exists()]
    if done:
        net = restore(name,done[-1])
    else:
        net = restore(name)
        bad = trim(net)
        pd.DataFrame(list(bad.items()),columns=['patch_id','reason']).to_csv(ROOT/name/'omitted.csv',index=False)
        log(name,'removed',bad)
        save(name,'initial',net)
    x = field(name)
    boundary = rim(net)
    for k in stages[1:]:
        if k in done:
            continue
        edits = []
        if k=='aligned':
            for trial in contours.align(net,x,boundary=boundary):
                net = trial
        elif k in ('pair1','pair2','recheck'):
            g = dict(pair1=.47,pair2=.68,recheck=.90)[k]
            net,edits = contours.repartition(net,x,gain=g,allow_merge=k!='recheck',boundary=boundary)
        elif k in ('size','retry'):
            net,edits = contours.resolve_size(net,x,min_support=.50 if k=='size' else .55,
                                              revisit=k=='retry',boundary=boundary)
        elif k=='polish':
            for trial in contours.polish(net,x,boundary=boundary):
                net = trial
        elif k=='exchange':
            net,edits = contours.exchange(net,x,boundary=boundary)
        elif k=='ends':
            net,edits = contours.relax_dividers(net,x,boundary=boundary)
        else:
            p = contours.Search(bend=1.30,slope=1.,min_gain=.016,peak_weight=1.)
            net,edits = contours.bend(net,contours.strips(net,x,p),p,minimum=46.,boundary=boundary)
        if rim(net)!=boundary:
            raise ValueError(f'Exposed boundary changed in {k}')
        save(name,k,net,edits)


def repair(name):
    """Two rounds of assisted split and merge, with joint spline fitting after each."""
    table = ap.io.apical(name,stage='direct')['nuclei']
    with np.load(fit.source_dir(name,'apical')/'routes_auto/routes.npz') as z:
        confidence = np.nan_to_num(z['guarded__confidence'],nan=.15).clip(0,1)
    pos = table[list('xyz')].to_numpy()*S
    good = np.isfinite(pos).all(1)&table.valid.to_numpy()
    points = np.column_stack((pos,.3+.7*confidence))[good]
    net = restore(name,'arcs')
    boundary = rim(net)
    for tag,intermediate,steps,stiffness,anchor in [('regular','guard',55,.33,.052),('checked','sensitive',72,.36,.071)]:
        if (ROOT/name/tag/'score.csv').exists():
            net = restore(name,tag)
            continue
        if (ROOT/name/intermediate/'score.csv').exists():
            net = restore(name,intermediate)
        else:
            x = field(name)
            late = tag=='checked'
            if late:
                x.values = x.values.clip(0.,1.5)**.64
            policy = (mr.Policy(spacing=.30,gain=.076,split=.421,merge=.19,expanded=True,guarded=True,late=True)
                      if late else mr.Policy(spacing=.40,gain=.093,split=.429,merge=.222,expanded=True,guarded=True))
            model = mr.Review(net,x,points,policy=policy,protected={i for e in boundary for i in e})
            if late:
                net = model.interiors(model.pairs(net,level=2),depth=2)
            else:
                net = model.pairs(model.interiors(net),level=1)
            save(name,intermediate,net,model.log)
        spline = Splines(net,field(name))
        opt = spline.solve(stiffness=stiffness,anchor=anchor,steps=steps)
        net,frozen = spline.lift(opt.x,boundary=boundary)
        save(name,tag,net)


def fit_all(name):
    if not (ROOT/name/'network.npz').exists():
        polygons(name)
    trace(name)
    repair(name)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = dict(prepare=prepare,polygons=polygons,trace=trace,repair=repair,all=fit_all)
    parser.add_argument('stage',choices=modes)
    parser.add_argument('name',choices=ap.NAMES)
    args = parser.parse_args()
    modes[args.stage](args.name)

