"""Read the fixed-location basal contour experiment without running a fit."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import inspect_bcat_refit as previous

NAMES = previous.NAMES
OUT = previous.ROOT/'bcat_contours'
# Manual observations locate comparisons only. Duplicate views share one camera.
VIEWS = {
    "31": "652,351/829,495/669,738/688,641/948,688,430,455/708,888/779/982,583/776/748,957/602,785,338/633/595,599/759,474/364,650/763,517,805/19,552/113,252,593/173,368/860,727/802,835/862,238/382,752,641/948/617,351/829/691,555,410,974/969,403/975,972/973,517,853/761,650/764,480/887/775,631,572,794/939,935/319,854,420/228/795,278/841,252,555/816/135,339/936/829,893/663,744/956,783/902,835/862,398",
    "61": "760/427/911,72,646/753,702/199,810,581/344/879,706/506/537,805,259/85,334,274/565,668/825/838,819/900,484/295/581,856,905/875,899,721/895/897,877/548/475,821,872,633,576,782/818/503,578/887,517,788,869,717/833/448,633/339,736/422/727,150,872,595/843,311,506/706,369,621/344/879"
}


def reference(name, stage='balanced'):
    return previous.basal(name,previous.selected(name),stage)


def result(name, variant, step):
    path = OUT/name/variant/step
    if variant=='38':
        rec = reference(name,step)
        if step=='balanced':
            return rec
        p = rec['patches']
    else:
        with np.load(path/'network.npz') as z:
            rec = dict(z)
        p = pd.read_csv(path/'patches.csv')
        rec['edges'] = pd.read_csv(path/'edges.csv')
    t = pd.read_csv(path/'nuclei.csv')
    p['occupancy'] = p.patch_id.map(t.containing_patch.value_counts()).fillna(0).astype(int)
    p['vacant'] = ~p.patch_id.isin(t.assigned_patch)
    return dict(rec,patches=p,nuclei=t)


def cameras(name):
    """Anchor a pair/triple at its old interface(s), isolated IDs at the patch."""
    r = reference(name)
    e = r['edges']
    seg = r['segments']
    weights = np.linalg.norm(seg[:,0]-seg[:,1],axis=1)
    center = seg.mean(1)
    pair = e[['cell_a','cell_b']].to_numpy()
    base = previous.field_dir(name,'basal')
    with np.load(base/'level0.npz') as z:
        x = z['xyz']
    records = []
    requested = list(dict.fromkeys(VIEWS.get(name[-2:],'169,72,255').split(',')))
    for label in requested:
        ids = list(map(int,label.split('/')))
        mask = np.isin(pair,ids)
        boundary = mask.all(1)
        linked = set(pair[boundary].ravel())
        isolated = [k for k in ids if k not in linked]
        links = ', '.join(f'{a}/{b}' for a,b in pair[boundary])
        targets = [(links, boundary)] if linked else []
        targets.extend((str(k),(pair==k).any(1)) for k in isolated)
        for key,edges in targets:
            valid = np.isin(r['segment_edge'],e.edge_id[edges])
            if not valid.any():
                raise ValueError(f'No location for {name} {label}')
            xyz = np.average(center[valid],weights=weights[valid],axis=0)
            # Never average unrelated patches across an organoid.
            complete = len(targets)==1
            view = label if complete else f'{label} · {key}'
            records.append(dict(location=view,links=links,complete=complete,**dict(zip('xyz',xyz))))
    if name[-2:]=='31':
        # Negative control for nucleus dependence. This point never enters the fit.
        gap = cKDTree(r['nuclei'][list('xyz')].dropna()).query(x)[0]
        records.append(dict(location='Gap near 398',links='',complete=True,**dict(zip('xyz',x[gap.argmax()]))))
    return pd.DataFrame(records)


class RidgeCheck:
    """Distances and orientation errors against the same pre-sharpening peaks."""
    def __init__(self,name):
        folder = previous.field_dir(name,'basal')
        with np.load(folder/'profiles.npz') as z,np.load(folder/'level2.npz') as top:
            mask = z['peak']
            self.x = top['xyz'][mask]
            self.axis = z['axis'][mask]
            self.w = z['support'][mask]*(.25+.75*z['persist'][mask])
        self.tree = cKDTree(self.x)
        self.name = name
        self.camera = cameras(name)

    def evaluate(self,segments,*,local=True):
        from organograph.segmentation.curvature_validation import dense
        xyz,length,idx = dense(segments,step=.15)
        tangent = segments[:,1]-segments[:,0]
        tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-10)
        d,i = self.tree.query(xyz)
        direction = abs(np.einsum('ij,ij->i',tangent[idx],self.axis[i]))
        tree = cKDTree(xyz)
        offset,j = tree.query(self.x)
        error = abs(np.einsum('ij,ij->i',tangent[idx[j]],self.axis))
        def measure(a,b):
            def avg(hit,w):
                return np.average(hit,weights=w) if len(w) and w.sum()>0 else np.nan
            line = lambda hit: avg(hit[a],length[a])
            peak = lambda hit: avg(hit[b],self.w[b])
            def harmonic(p,r):
                return 2*p*r/max(p+r,1.e-9)
            near = line(d<=.75)
            coverage = peak(offset<=.75)
            parallel = (d<=.5)&(direction<.5)
            captured = (offset<=.5)&(error<.5)
            return dict(on_ridge=near,coverage=coverage,agreement=harmonic(near,coverage),
                        strict=harmonic(line(d<=.5),peak(offset<=.5)),
                        aligned=harmonic(line(parallel),peak(captured)),
                        transverse=line((d<=.5)&(direction>.866)),
                        offset=line((d>.50)&(d<=1.5)&(direction<.5)),
                        far=line(d>1.5),length_um=length[a].sum(),sites=len(b),
                        median_um=np.median(offset[b]) if len(b) else np.nan)
        rows = [dict(location='All',**measure(np.arange(len(xyz)),np.arange(len(self.x))))]
        if local:
            named = np.zeros(len(xyz),bool)
            target = np.zeros(len(self.x),bool)
            for view in self.camera.itertuples():
                point = [view.x,view.y,view.z]
                radius = getattr(view,'radius',15 if view.location=='Gap near 398' else 5 if '/' in view.location else 8)
                a,b = tree.query_ball_point(point,radius),self.tree.query_ball_point(point,radius)
                rows.append(dict(location=view.location,**measure(a,b)))
                if view.complete and view.location!='Gap near 398':
                    named[a],target[b] = True,True
            for key,sel,ref in [('Views',named,target),('Elsewhere',~named,~target)]:
                rows.append(dict(location=key,**measure(np.where(sel)[0],np.where(ref)[0])))
        return pd.DataFrame(rows)


def scores(name,stages):
    check = RidgeCheck(name)
    rows = []
    for variant,step in stages:
        r = result(name,variant,step)
        p = r['patches']
        rows.append(check.evaluate(r['segments']).assign(variant=variant,step=step,organoid=name,
                    cells=len(p),degree_ok=p.sides.between(5,7).mean()))
    return pd.concat(rows,ignore_index=True)

PREFERRED = ('fine','ends_arc')
VARIANTS = {
    '39 · Recommended':PREFERRED,
    '38 · Final':('38','balanced'),
    '38 · Initial':('38','14'),
    '39 · Straight polygons':('fine','initial'),
    '39 · Shared junctions':('fine','joint3'),
    '39 · Curves alone':('fine','cubic'),
    '39 · Replace dividers':('fine','pair_arc'),
    '39 · Fragment and ridge review':('fine','size'),
    '39 · Angle check and curves':('fine','final'),
    '39 · Neighbor exchanges':('fine','exchange_arc'),
    '39 · Stricter dividers':('fine','confirmed_arc'),
    '39 · Before endpoint adjustment':('fine','unclipped'),
    '39 · Final connectivity, straight':('fine','ends'),
    '39 · Robust curve score':('fine','recheck_arc'),
    '39 · Mixed curve score':('fine','crest'),
    '39 · Relaxed divider test':('fine','late_arc'),
    '39 · More seeds':('sharp','late_arc'),
    '39 · More seeds, gentle curves':('sharp','gentle'),
    '39 · More seeds, flexible curves':('sharp','flexible'),
}


def compare_locations(name):
    x = pd.read_csv(OUT/name/'scores.csv')
    cameras_ = cameras(name).set_index('location')
    def at(variant,step):
        return x[(x.variant==variant)&(x.step==step)].set_index('location')
    before,after = at('38','balanced'),at(*PREFERRED)
    view = cameras_.join(before[['sites','aligned']].rename(columns={'aligned':'before'}))
    view['after'] = after.aligned
    view['change_pp'] = 100*(view.after-view.before)
    view['scored'] = view.complete & (view.index!='Gap near 398') & (view.sites>=20) & view.change_pp.notna()
    return view.reset_index()


def acute(record):
    """Count triple junctions with a pair of outgoing tangents less than 40° apart."""
    e = record['edges']
    seg = record['segments']
    i,j = np.searchsorted(record['segment_edge'],[e.edge_id,e.edge_id+1])
    d = np.r_[seg[i,1]-seg[i,0],seg[j-1,0]-seg[j-1,1]]
    d /= np.linalg.norm(d,axis=1,keepdims=True).clip(1.e-10)
    ids = np.r_[e.corner_a,e.corner_b]
    _,first,count = np.unique(np.sort(ids),return_index=True,return_counts=True)
    dirs = d[np.argsort(ids)][first[count==3,None]+np.arange(3)]
    cos = np.sum(dirs*np.roll(dirs,1,1),2)
    return int(np.sum(np.max(cos,axis=1)>np.cos(np.deg2rad(40))))


def summarize(name):
    frame = pd.read_csv(OUT/name/'scores.csv')
    rows = []
    first = reference(name,'14')['nuclei']
    for r in frame[frame.location=='All'].itertuples():
        rec = result(name,r.variant,r.step)
        t = rec['nuclei']
        np.testing.assert_array_equal(t[['cell_id','source_row']],first[['cell_id','source_row']])
        keep = t.assigned_patch>=0
        if not t.assigned_patch[keep].is_unique or not t.containing_patch[keep].equals(t.assigned_patch[keep]):
            raise ValueError(f'Inconsistent assignments for {name} {r.variant} {r.step}')
        if not (rec['edges'].cell_b>=0).all():
            raise ValueError('Open surface network')
        row = dict(previous.stats(rec),acute=acute(rec))
        row.update(r._asdict())
        rows.append(row)
    result_ = pd.DataFrame(rows).drop(columns=['Index'])
    result_.to_csv(OUT/name/'summary.csv',index=False)
    compare_locations(name).to_csv(OUT/name/'locations.csv',index=False)
    return result_


def geometry_check(name, *, folder=None):
    """Check curve continuity and the physical location of each clipped endpoint."""
    import igl
    with np.load(previous.field_dir(name,'basal')/'level0.npz') as mesh:
        v,f = mesh['xyz'].astype(float),mesh['faces'].astype(np.int64)
    rows = []
    folder = OUT/name if folder is None else folder
    for record in pd.read_csv(folder/'summary.csv').itertuples():
        r = result(name,record.variant,record.step)
        xyz = r['nuclei'][list('xyz')].dropna().to_numpy(float)
        distance = np.sqrt(igl.point_mesh_squared_distance(xyz,v,f)[0].max())
        tri = v[f[r['segment_faces']]]
        error = 0.
        for point in r['segments'].transpose(1,0,2):
            weights = igl.barycentric_coordinates(point,*(tri[:,i].copy() for i in range(3)))
            if np.min(weights)<-1.e-4:
                raise ValueError('Segment left its recorded mesh triangle')
            error = max(error,np.abs(np.einsum('ij,ijk->ik',weights,tri)-point).max())
        same = np.diff(r['segment_edge'])==0
        gap = np.linalg.norm(r['segments'][:-1,1]-r['segments'][1:,0],axis=1)[same].max()
        if not np.isfinite(error+distance+gap) or max(error,distance,gap)>1.e-5:
            raise ValueError(f'{name} {record.step} failed the surface check')
        rows.append(dict(variant=record.variant,step=record.step,segments=len(tri),
                         error=error,gap=gap,nucleus_gap=distance))
    pd.DataFrame(rows).to_csv(folder/'geometry_check.csv',index=False)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-geometry',action='store_true',help='Also check all segments using libigl')
    args = parser.parse_args()
    pd.concat([summarize(n) for n in NAMES]).to_csv(OUT/'summary.csv',index=False)
    if args.check_geometry:
        for name in NAMES:
            geometry_check(name)
