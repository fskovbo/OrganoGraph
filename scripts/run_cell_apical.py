"""Independent apical fits and physical curve checkpoints for cell reconstruction."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import run_bcat_refit as fit
import inspect_bcat_refit as io
import run_bcat_contours as contours
from organograph.segmentation import membrane_repair as mr, joint_fit
from organograph.segmentation.membrane_splines import Splines
from organograph.segmentation.curvature_validation import dense

OUT = Path(os.environ.get('ORGANOGRAPH_CELL_OUTPUT',io.ROOT/'bcat_cells'))
NAMES = io.NAMES
SCALE = fit.ap.UNITS_PER_UM


def folder(name,*path):
    root = OUT.joinpath(name,*path)
    root.mkdir(exist_ok=True,parents=True)
    return root


def network(folder,net,*,scale=1.,boundary=frozenset()):
    """Write viewer files in µm and resumable data in the fit's internal units."""
    joint_fit.validate_geometry(net,boundary=boundary)
    fit.study.fit.save_network(net,folder/'model.npz')
    fit.study.save_curves(net,folder/'curves.npz')
    edges,lines,faces,ids = [],[],[],[]
    for i,((a,b),pair) in enumerate(sorted(net.edges().items())):
        line,f = net.edge_line((a,b))
        lines.append(line)
        ids.append(np.full(len(f),i))
        faces.append(f)
        edges.append((i,a,b,*pair,-1)[:5])
    pd.DataFrame(edges,columns=['edge_id','corner_a','corner_b','cell_a','cell_b']).to_csv(
        folder/'edges.csv',index=False)
    seg = np.concatenate(lines)/scale
    np.savez(folder/'network.npz',segments=seg,segment_faces=np.concatenate(faces),
             segment_edge=np.concatenate(ids),units_per_um=scale)
    return seg


class Ridges:
    def __init__(self,name,side):
        from scipy.spatial import cKDTree
        base = io.field_dir(name,side)
        with np.load(base/'profiles.npz') as data,np.load(base/'level2.npz') as mesh:
            mask = data['peak']
            self.x = mesh['xyz'][mask]
            self.axis = data['axis'][mask]
            self.w = data['support'][mask]*(.25+.75*data['persist'][mask])
        self.tree = cKDTree(self.x)
        self.tol = .35 if side=='apical' else .50

    def _matches(self,segments):
        x,w,k = dense(segments,step=.13)
        u = segments[:,1]-segments[:,0]
        u = (u/np.linalg.norm(u,axis=1,keepdims=True).clip(1.e-10))[k]
        d,i = self.tree.query(x)
        angle = abs(np.einsum('ij,ij->i',u,self.axis[i]))
        return np.average((d<=self.tol)&(angle<.5),weights=w),x,w,u,d,angle

    def alignment(self,segments):
        """Fraction of perimeter length supported by a nearby parallel ridge."""
        return self._matches(segments)[0]

    def score(self,segments):
        from scipy.spatial import cKDTree
        a,x,w,u,d,angle = self._matches(segments)
        s,j = cKDTree(x).query(self.x)
        parallel = abs(np.einsum('ij,ij->i',u[j],self.axis))<.5
        b = np.average((s<=self.tol)&parallel,weights=self.w)
        return dict(aligned=2*a*b/max(a+b,1.e-10),precision=a,coverage=b,
                    offset=np.average((d>self.tol)&(d<=3*self.tol)&(angle<.5),weights=w),
                    transverse=np.average((d<=self.tol)&(angle>.866),weights=w),
                    length_um=w.sum())


def inputs(name):
    v = fit.complete(name,'apical','clean')
    root = fit.folder(name,'apical',v)
    net = fit.study.fit.restore(root/'round2.npz',root/'partition.npz',fit.shape(name,'apical'))
    field = fit.field(name,'apical',v)
    net.evidence = field
    table = io.apical(name,stage='direct')['nuclei']
    with np.load(root.parent/'routes_auto/routes.npz') as z:
        table['confidence'] = np.nan_to_num(z['guarded__confidence'],nan=.15).clip(0,1)
    return net,field,table


def trial(name,policy):
    start = perf_counter()
    net,field,t = inputs(name)
    root = folder(name,'apical',policy)
    score = Ridges(name,'apical')
    positions = t[list('xyz')].to_numpy()*SCALE
    index = joint_fit.PatchIndex(net)
    omit = frozenset(index.errors)
    boundary = frozenset(e for e,v in net.edges().items() if len(v)==1)
    protected = {k for e in boundary for k in e} | {k for c in omit for k in net.cells[c]}
    log = []
    def save(key,trial,decisions=(),**kwargs):
        dest = folder(name,'apical',policy,key)
        seg = network(dest,trial,scale=SCALE,boundary=boundary)
        index = joint_fit.PatchIndex(trial)
        if index.errors.keys()-omit:
            raise ValueError(index.errors)
        ids,hits = index.locate(positions)
        if hits.max()>1:
            raise ValueError('Overlapping apical patches')
        if key=='initial':
            np.testing.assert_equal(ids,t.containing_patch.values)
        t.assign(containing_patch=ids,assigned_patch=ids).to_csv(dest/'nuclei.csv',index=False)
        patches = pd.DataFrame([dict(patch_id=c,sides=len(ring),usable=c in index.regions,
            tangent_area_um2=trial.cell_shape(c)['area']/SCALE**2) for c,ring in trial.cells.items()])
        patches['occupancy'] = patches.patch_id.map(pd.Series(ids).value_counts()).fillna(0).astype(int)
        patches['vacant'] = patches.usable & patches.occupancy.eq(0)
        patches.to_csv(dest/'patches.csv',index=False)
        if decisions:
            pd.DataFrame(decisions).to_csv(dest/'decisions.csv',index=False)
        stats = dict(organoid=name,policy=policy,step=key,patches=len(patches),vacant=patches.vacant.sum(),
                     multi=patches.occupancy.gt(1).sum(),located=int((ids>=0).sum()),
                     single=patches.occupancy.eq(1).sum(),degree_ok=patches.sides.between(5,7).mean(),
                     **score.score(seg),**kwargs)
        stats['seconds'] = perf_counter()-start
        print(name,policy,key,*[f'{k}={v:.4g}' for k,v in list(stats.items())[3:]],flush=True)
        log.append(stats)
        pd.DataFrame(log).to_csv(root/'scores.csv',index=False)

    def smooth(net,key,stiffness,anchor,steps=50):
        model = Splines(net,field)
        opt = model.solve(steps=steps,stiffness=stiffness,anchor=anchor)
        result,frozen = model.lift(opt.x,boundary=boundary,unlocated=omit)
        save(key,result,frozen=len(frozen),steps=opt.nit)
        return result

    save('initial',net)
    good = np.isfinite(positions).all(1)&t.valid.to_numpy()
    confidence = .3+.7*t.confidence.to_numpy()
    points = np.column_stack((positions,confidence))[good]
    if policy=='signal':
        points = None
    if policy=='spline':
        smooth(net,'joint',.33,.052)
        return
    p = mr.Policy(spacing=.40,gain=.093,split=.429,merge=.222,expanded=True,guarded=True)
    if policy=='selective':
        p = mr.Policy(spacing=.40,gain=.16,split=.52,merge=.14,prior=.6,expanded=True,guarded=True)
    if policy in ('strict','flexible','firm'):
        p = mr.Policy(spacing=.40,gain=.135,split=.475,merge=.175,prior=.72,expanded=True,guarded=True)
    model = mr.Review(net,field,points,policy=p,protected=protected)
    net = model.interiors(net)
    save('splits',net,model.log)
    model.log.clear()
    net = model.pairs(net,level=1)
    save('pairs',net,model.log)
    penalty = {'flexible':(.16,.026),'firm':(.65,.09)}.get(policy,(.33,.052))
    net = smooth(net,'joint',*penalty)
    if policy not in ('guard','repeat'):
        return
    alt = fit.field(name,'apical','clean')
    alt.values = np.clip(alt.values,0.,1.5)**.64
    policy2 = mr.Policy(spacing=.30,gain=.076,split=.421,merge=.19,expanded=True,guarded=True,late=True)
    model = mr.Review(net,alt,points,policy=policy2,protected=protected)
    net = model.interiors(model.pairs(net,level=2),depth=2)
    save('faint',net,model.log)
    smooth(net,'checked',.36,.071,72)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy',choices=['signal','spline','guard','strict','repeat','selective','flexible','firm'])
    parser.add_argument('name',choices=NAMES)
    args = parser.parse_args()
    trial(args.name,args.policy)
