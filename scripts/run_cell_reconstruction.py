"""Verify topology, fit shared 3D walls and report per-cell uncertainty in µm."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from organograph.segmentation import cell_geometry as cg,cell_walls as cw,cell_caps as cc,shell_map as sm
from run_cell_shape import NAMES,OUT,folder,sheets,basal_data,cuts
from run_cell_walls import registered,FLEX,EXTENDED

DEFAULT = 'strong_fit12'
LEVELS = 10


def tuned(spacing=.82,penalty=.18,search=1.55):
    from dataclasses import replace
    return replace(FLEX,spacing=1.1*spacing,anchor=penalty,search=search,iterations=7)


class Study:
    def __init__(self,name,run=DEFAULT):
        self.name,self.run = name,run
        self.root = folder(name,'walls',run)
        self.outer,self.inner = sheets(name,run)
        self.seam = cc.trace(self.outer,self.inner,*basal_data(name))
        self.base = cuts(self.outer,self.seam,'basal')
        self.apex = cuts(self.inner,self.seam,'apical')
        self.model = cw.Walls(self.seam,registered.two.volume(name))
        self.mesh = cg.assemble(self.base,self.apex,self.seam,levels=LEVELS)
        self.view = self.mesh.vertices[:len(self.seam.basal)*(LEVELS+1)].reshape(LEVELS+1,-1,3)
        self.straight = self.view.copy()
        self.index = cg.stencil(self.mesh)
        self.t = pd.read_csv(OUT/name/'final/nuclei.csv')
        self.observed = t = self.t[~self.t.artificial]
        self.points = t[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()
        self.cells = t.assigned_patch.to_numpy()
        self.weight = np.where(t.second_layer_flag,.10,np.where(t.moved,.50,.92))

    def guard(self):
        """Correct oblique entry and, if necessary, open a pinched intercellular wedge."""
        coeff = cw.entry_bend(self.seam,self.outer)
        cg.reset(self.mesh,self.seam,coeff)
        p = cg.intersections(self.mesh)
        np.save(self.root/'entry_hits.npy',p)
        print(self.name,'entry',len(p),cg.conflicts(self.mesh,p)['any'])
        if len(p):
            coeff,log = cg.open_wedges(self.mesh,self.seam,coeff,p)
            pd.DataFrame(log).to_csv(self.root/'wedges.csv',index=False)
            p = cg.intersections(self.mesh)
        if len(p):
            raise ValueError(f'Unsafe reference, {len(p)} remaining intersections')
        np.savez(self.root/'geometry.npz',coeff=coeff,hits=p)

    def geometry(self):
        with np.load(self.root/'geometry.npz') as z:
            if len(z['hits']):
                raise ValueError('Unsafe geometry')
            cg.reset(self.mesh,self.seam,z['coeff'])
        return self.view.copy()

    def move(self,initial,policy=FLEX,*,spacing=1.35,fade=.48):
        lattice,coeff = self.model.solve(policy)
        controls = np.stack([lattice.W@c for c in coeff])
        change = cw.ambient(self.model,initial,controls,spacing=spacing,fade=fade)
        self.view[:] = initial+change
        return change

    def anchors(self,**settings):
        cg.landmarks(self.mesh,self.view,self.cells,self.points,self.weight,**settings)

    def gaps(self):
        return cg.clearance(self.mesh,self.cells,self.points,self.index)[0]

    def report(self,tag):
        gap = self.gaps()
        score = self.model.score(verts=self.view)
        delta = cw.length(self.view-self.straight).max(0)
        t = self.observed
        outside = gap<0.
        return dict(name=self.name,stage=tag,**score,train=self.model.score(verts=self.view,train=True)['contrast'],
                    outside=outside.sum(),deep=(outside&t.second_layer_flag).sum(),moved=(outside&t.moved).sum(),
                    near=(gap<.25).sum(),far=(gap< -1.5).sum(),clearance=np.median(gap),
                    mean_shift=delta.mean(),max_shift=delta.max())

    def refine(self):
        """Stress test stronger image fits with a range of depth-aware position weights."""
        initial = self.geometry()
        rows = []
        for spacing,penalty,search in [(1.0,.22,1.50),(.82,.18,1.55),(.78,.12,1.65),(.64,.11,1.9)]:
            p = tuned(spacing,penalty,search)
            self.move(initial,p,spacing=spacing)
            image = self.view.copy()
            for limit in [0.,1.4,1.85,2.4]:
                self.view[:] = image
                if limit:
                    self.anchors(radius=2.3,maximum=limit,margin=.41)
                row = self.report('test')
                row.update(spacing=spacing,penalty=penalty,search=search,limit=limit)
                rows.append(row)
                print(self.name,*[f'{k}={row[k]:.4g}' for k in ('spacing','limit','contrast','train','outside','far','max_shift')])
                pd.DataFrame(rows).to_csv(self.root/'tuning.csv',index=False)

    def safe(self,tag='fit',*,policy=FLEX,spacing=1.35,maximum=1.35,margin=.36):
        """Check the actual piecewise-linear walls, locally retreating if needed."""
        root = folder(self.name,'walls',self.run,tag)
        begin = perf_counter()
        initial = self.geometry()
        self.move(initial,policy,spacing=spacing)
        prior = self.view.copy()
        log = [self.report('image')]
        if maximum:
            self.anchors(maximum=maximum,margin=margin)
        log.append(self.report('points'))
        requested = self.view-initial
        def report(row):
            print(self.name,tag,row,round(perf_counter()-begin,2),flush=True)
        fraction,steps = cg.attenuate(self.mesh,initial,requested,report=report)
        log.append(self.report('verified'))
        print(self.name,tag,log[-1])
        pd.DataFrame(steps).to_csv(root/'collision_checks.csv',index=False)
        pd.DataFrame(log).to_csv(root/'scores.csv',index=False)
        np.savez(root/'layers.npz',xyz=self.view,fraction=fraction)
        np.savez(root/'motion.npz',image=prior-initial,adjusted=requested)
        (root/'settings.json').write_text(json.dumps(dict(name=self.name,run=self.run,
             layers=LEVELS,spacing=spacing,maximum=maximum,margin=margin,policy=vars(policy),
             seconds=perf_counter()-begin),indent=2))

    def compare(self):
        self.guard()
        rows = [self.report('straight')]
        self.geometry()
        rows.append(self.report('entry'))
        pd.DataFrame(rows).to_csv(self.root/'controls.csv',index=False)
        self.local()

    def local(self):
        self.safe('local',policy=EXTENDED['fine'],spacing=1.05,maximum=1.7,margin=.41)

    def controls(self):
        start = perf_counter()
        records = []
        def check(tag):
            row = self.report(tag)
            row['seconds'] = perf_counter()-start
            print(self.name,tag,*[f'{k}={row[k]:.4g}' for k in ('contrast','peaks','outside','near','far','max_shift','seconds')])
            records.append(row)
            pd.DataFrame(records).to_csv(self.root/'controls.csv',index=False)
        self.view[:] = self.straight
        check('straight')
        initial = self.geometry()
        check('entry')
        for control in ['wide','gentle','local','moderate','flex','strong','high']:
            p = dict(wide=EXTENDED['coarse'],local=EXTENDED['fine'],moderate=EXTENDED['moderate'],
                     high=EXTENDED['relaxed']).get(control,FLEX)
            d = dict(wide=2.2,local=1.,strong=1.,gentle=1.6).get(control,1.35)
            self.move(initial,p,spacing=d)
            check(control)
        self.move(initial)
        ambient = self.view.copy()
        for k,radius,gap,maxdist in [('soft',2.,.22,.7),('points',2.2,.36,1.35),
                                     ('generous',2.3,.52,1.85),('narrow',1.45,.36,1.35)]:
            self.view[:] = ambient
            self.anchors(radius=radius,margin=gap,maximum=maxdist)
            check(k)
        audit = self.observed.copy()
        for label,x in [('curved',ambient),('straight',self.straight)]:
            self.view[:] = x
            audit[label+'_clearance_um'] = self.gaps()
        audit.to_csv(self.root/'measured.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['guard','controls','safe','local','refine','tuned','compare'])
    parser.add_argument('name',choices=NAMES)
    parser.add_argument('--run',default=DEFAULT)
    args = parser.parse_args()
    study = Study(args.name,args.run)
    if args.stage=='tuned':
        study.safe('tuned',policy=tuned(),spacing=.82,maximum=1.85,margin=.41)
    else:
        getattr(study,args.stage)()
