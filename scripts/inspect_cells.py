"""Lightweight readers for the reconstruction notebooks. No refitting or TIFFs."""
import numpy as np
import pandas as pd
import inspect_bcat_refit as io
import inspect_bcat_contours as ref

OUT = io.ROOT/'bcat_cells'
CLUSTER = io.ROOT/'bcat_cells_clustered'
NAMES = io.NAMES


def load(folder):
    with np.load(folder/'network.npz') as z:
        rec = dict(z)
    rec['edges'] = e = pd.read_csv(folder/'edges.csv')
    rec['nuclei'] = t = pd.read_csv(folder/'nuclei.csv')
    if (folder/'patches.csv').exists():
        rec['patches'] = pd.read_csv(folder/'patches.csv')
    else:
        ids = np.unique(e[['cell_a','cell_b']])
        p = pd.DataFrame(dict(patch_id=ids[ids>=0]))
        p['vacant'] = ~p.patch_id.isin(t.assigned_patch)
        p['occupancy'] = p.patch_id.map(t.containing_patch.value_counts()).fillna(0).astype(int)
        rec['patches'] = p
    return rec


def basal(name,trial='sensitive',step='merged'):
    if step=='reference':
        return ref.result(name,'40','checked')
    return load(OUT/name/'assignment'/trial/step)


def apical(name,policy='guard',step='joint'):
    return load(OUT/name/'apical'/policy/step)


def cells(name,*,base=OUT):
    return pd.read_csv(base/name/'reconstruction/cells.csv')


def audit(name,*,base=OUT):
    return pd.read_csv(base/name/'reconstruction/audit.csv')


def scores(pattern,names=NAMES):
    """Combine checkpoint tables without re-running any processing."""
    return pd.concat([pd.read_csv(p) for name in names for p in sorted((OUT/name).glob(pattern))],
                     ignore_index=True)


def final(name,side='basal',*,excluded=False,reference=False,base=OUT):
    rec = load(base/name/'final')
    root = base/name/('reconstruction_strong_fit12_local' if reference else 'reconstruction')
    rec['patches'] = pd.read_csv(root/'cells.csv')
    t = pd.read_csv(root/'audit.csv')
    if not excluded or side=='apical':
        t = t[t.active].copy()
    if side=='apical':
        t[list('xyz')] = t[['apical_x','apical_y','apical_z']]
        with np.load(root/'walls.npz') as z:
            rec.update(segments=z['xyz'][-1][z['edges']],segment_faces=z['apical_face'],
                       segment_edge=z['edge_id'])
    rec['nuclei'] = t
    return rec


def shuffle(name,trial='balanced'):
    rec = basal(name,step='reference')
    t = pd.read_csv(OUT/name/'assignment'/trial/'shuffle.csv')
    rec['nuclei'] = t
    p = rec['patches']
    p['vacant'] = ~p.patch_id.isin(t.assigned_patch)
    p['occupancy'] = p.patch_id.map(t.containing_patch.value_counts()).fillna(0).astype(int)
    return rec


def stages(side):
    if side=='apical':
        return {'Before repairs':('strict','initial'),'After splits':('strict','splits'),
                'After neighbor edits':('strict','pairs'),'Independent · flexible':('flexible','joint'),
                'Independent · stiffer':('strict','joint'),'Independent · more splits':('guard','joint'),
                'Faint retry':('guard','checked'),'First common map':'first','Shared topology':'final'}
    return {'Notebook 40':'reference','Shuffled':'shuffle','More permissive':'flexible',
            'After splits':('balanced','split'),'After merges':('balanced','merged'),
            'One per patch':'final','Including exclusions':'audit'}


def stage(name,side,key):
    if key=='first':
        return final(name,side,reference=True)
    if key in ('final','audit'):
        return final(name,side,excluded=key=='audit')
    if side=='apical':
        return apical(name,*key)
    if key=='reference':
        return basal(name,step='reference')
    if key in ('shuffle','flexible'):
        return shuffle(name,'balanced' if key=='shuffle' else 'flexible')
    return basal(name,*key)


class Tissue:
    """Open one specimen at a time. No segmentation or optional fitting dependencies."""
    def __init__(self,name,*,base=OUT):
        import json
        self.name = name
        self.base = base
        root = base/name/'reconstruction'
        self.info = json.loads((root/'checks.json').read_text())
        self.cells = cells(name,base=base).set_index('patch_id')
        self.nuclei = audit(name,base=base)
        self.edges = pd.read_csv(root/'edges.csv')
        self.caps = {}
        for side in ['basal','apical']:
            with np.load(root/(side+'.npz')) as z:
                self.caps[side] = dict(z)
        with np.load(root/'walls.npz') as z:
            self.wall = dict(z)
        self.layers = self.wall['xyz']

    def positions(self,stage='final'):
        if stage=='final':
            return self.layers
        start = self.layers[0]
        end = self.layers[-1]
        t = np.linspace(0.,1.,len(self.layers))
        base = start+t[:,None,None]*(end-start)
        if stage=='straight':
            return base
        path = self.base/self.name/'walls'/self.info['run']
        if stage=='geometry':
            with np.load(path/'geometry.npz') as z:
                basis = np.stack((4*t*(1.-t),np.sin(2*np.pi*t),np.sin(3*np.pi*t)),axis=1)
                return base+np.einsum('tm,mnk->tnk',basis,z['coeff'])
        if stage in ('image','adjusted'):
            with np.load(path/self.info['tag']/'motion.npz') as z:
                return self.positions('geometry')+z[stage]
        raise KeyError(stage)

    def complex(self):
        """Reassemble the oriented, watertight tissue from the exported sheets and walls."""
        from organograph.segmentation import cell_geometry as cg,cell_caps as cc
        caps = [cc.Cap(**self.caps[side]) for side in ('basal','apical')]
        s = self.wall
        seam = cc.Seams(self.layers[0],self.layers[-1],s['edges'],s['edge_id'],
                        s['basal_face'],s['apical_face'],s['owners'])
        mesh = cg.assemble(*caps,seam,levels=len(self.layers)-1)
        mesh.vertices[:self.layers.size//3] = self.layers.reshape(-1,3)
        return mesh

    def contacts(self,cell):
        row = self.edges
        sub = row[(row.cell_a==cell)|(row.cell_b==cell)]
        return sorted((set(sub.cell_a)|set(sub.cell_b))-{cell})

    def volume(self):
        import tifffile
        data = io.read(io.field_dir(self.name,'basal')/'source.json')
        return dict(image=tifffile.memmap(data['volume'],mode='r'),
                    origin_xyz=np.zeros(3),spacing_zyx=np.array(data['spacing_zyx']))


def reliability(name):
    """Compare four close variants with the broader stress test and direct apical IDs."""
    table = cells(name)
    m = pd.read_csv(OUT/name/'sensitivity/maps.csv')
    keys = ['strong_fit12','select14','resume10','linked10']
    for col in ('area','height'):
        a = m.pivot(index='patch_id',columns='run',values=col).loc[table.patch_id,keys]
        delta = a.max(1)-a.min(1)
        if col=='area':
            table['nearby_area_spread'] = (delta/a.median(1)).to_numpy()
        else:
            table['nearby_height_spread_um'] = delta.to_numpy()
    projected = apical(name,'flexible','joint')['nuclei'].set_index('cell_id').containing_patch
    candidate = table.cell_id.map(projected)
    table['direct_apical_id'] = candidate.where(candidate>=0).astype('Int64')
    table['same_apical_id'] = table.direct_apical_id==table.independent_id
    return table


def vacancies(name):
    """Return one row per original vacancy, with its merge decision where applicable."""
    root = CLUSTER/name/'assignment/balanced'
    z = pd.read_csv(root/'vacancies.csv')
    e = pd.read_csv(root/'vacancy_edges.csv')
    return z.merge(e.loc[e.accepted.eq(True)],how='left',left_on='patch_id',
                   right_on='empty',validate='one_to_one').drop(columns='empty')


def apical_contacts(name,*,base=CLUSTER,min_iou=.35):
    """Check neighbors only where *both* caps have reciprocal independent matches."""
    p = cells(name,base=base)
    ids = p[p.mutual_match & (p.independent_iou>=min_iou)].set_index('patch_id').independent_id
    edges = pd.read_csv(base/name/'reconstruction/edges.csv')
    independent = pd.read_csv(base/name/'apical/flexible/joint/edges.csv')
    pairs = {tuple(sorted(pair)) for pair in independent[['cell_a','cell_b']].to_numpy()}
    edges = edges[edges.cell_a.isin(ids.index) & edges.cell_b.isin(ids.index)].copy()
    edges['independent_a'] = edges.cell_a.map(ids)
    edges['independent_b'] = edges.cell_b.map(ids)
    edges['adjacent'] = [tuple(sorted(pair)) in pairs
                         for pair in edges[['independent_a','independent_b']].to_numpy()]
    return edges


class ClusterReview:
    """Keep the original cameras, even for patches absorbed into a neighbor."""
    NAMES = NAMES
    io = io
    final = staticmethod(final)
    basal = staticmethod(basal)
    apical = staticmethod(apical)

    @staticmethod
    def Tissue(name):
        return Tissue(name,base=CLUSTER)

    @staticmethod
    def stages(side):
        if side=='apical':
            return {'Independent · apical Bcat':'independent',
                    'Shared · clustered':'final','Shared · previous':'before'}
        return {'Before imputation':'vacant','Previous · all imputed':'before',
                'Clustered · latest':'final'}

    @staticmethod
    def stage(name,side,key):
        if key=='independent':
            return apical(name,'flexible','joint')
        if key=='vacant':
            return basal(name,'balanced','merged')
        return final(name,side,base=CLUSTER if key=='final' else OUT)



MATCH = io.ROOT/'bcat_apical_match'


def apical_summary(method='adaptive'):
    return pd.concat([pd.read_csv(MATCH/name/method/'review.csv') for name in NAMES],ignore_index=True)


def outlines(name,key):
    """Load exact face references and outline classes without the geometric solver."""
    root = MATCH/name
    if key in ('adaptive','exhaustive','relaxed','calm','transport','ridge','guides5','guides6'):
        phase = {'guides5':5,'guides6':6}.get(key)
        if phase:
            key = 'adaptive'
        with np.load(root/key/'display.npz') as z:
            seg,faces,pair = z['segments'],z['segment_faces'],z['owners']
        p = pd.read_csv(root/key/'cells.csv')
        if phase:
            future = p.loc[p.phase>phase,'patch_id']
            pair[np.isin(pair,future)] = -1
            keep = (pair!=-1).any(1)
            seg,faces,pair = seg[keep],faces[keep],pair[keep]
        kind = np.zeros(len(seg),int)
        # Shared fitted edges stay white when bordering a fallback.
        if key!='transport':
            kind[~np.isin(pair,p.loc[~p.inferred,'patch_id']).any(1)] = 1
        kind[(pair==-1).any(1)] = 2
        kind[(pair<-1).any(1)] = 3
        if key=='exhaustive':
            kind[np.isin(pair,p.loc[p.provisional,'patch_id']).any(1)] = 4
        return seg,faces,pair,kind
    steps = {'strongest':1,'second':2,'third':3,'anchors':4}
    source = 'regular' if key in steps or key=='accepted' else key
    path = root/source
    with np.load(path/'network.npz') as z:
        seg,faces,idx = z['segments'],z['segment_faces'],z['segment_edge']
    pair = pd.read_csv(path/'edges.csv')[['cell_a','cell_b']].to_numpy()[idx]
    kind = np.zeros(len(pair),int)
    if key=='accepted' or key in steps:
        quality = pd.read_csv(root/'match/apical.csv')
        keep = quality.reason.eq('fitted') if key=='accepted' else quality.flexible_phase.le(steps[key])
        pair[~np.isin(pair,quality.patch_id[keep])] = -1
        kind[(pair==-1).any(1)] = 2
        if key=='accepted':
            kind[np.isin(pair,quality.patch_id[quality.flexible_status=='conflict']).any(1)] = 3
        use = (pair>=0).any(1)
        return seg[use],faces[use],pair[use],kind[use]
    return seg,faces,pair,kind


class BasalReview(ClusterReview):
    sides = ('basal',)

    @staticmethod
    def stages(side):
        if side=='basal':
            return {'Previously merged':'before','Narrow contacts protected':'final'}
        return ClusterReview.stages(side)

    @staticmethod
    def stage(name,side,key):
        if side=='basal':
            return load(MATCH/name/'basal') if key=='final' else final(name,base=CLUSTER)
        return ClusterReview.stage(name,side,key)
