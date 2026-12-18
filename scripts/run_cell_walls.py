"""Compare straight and common curved walls on interleaved Bcat depths."""
import argparse
from dataclasses import asdict,replace
from time import perf_counter
import numpy as np
import pandas as pd

from organograph.segmentation import cell_walls as cw,cell_caps as cc
from run_cell_shape import NAMES,OUT,folder,sheets,basal_data,cuts
from run_bcat_signal import registered

B = cw.Bend()
WALLS = dict(bow=replace(B,modes=1),bend=B,three=replace(B,modes=3),
             broad=replace(B,spacing=3.6),tight=replace(B,spacing=1.65),
             weak=replace(B,anchor=.09),strong=replace(B,anchor=.48),
             wide=replace(B,search=1.5,maximum=1.9),iter=replace(B,iterations=8))


FLEX = replace(B,spacing=1.85,search=1.5,maximum=1.8,modes=3,iterations=6)
EXTENDED = dict(flex=FLEX,moderate=replace(FLEX,search=1.22,maximum=1.35),
                fine=replace(FLEX,spacing=1.2),coarse=replace(FLEX,spacing=2.8),
                s_bend=replace(FLEX,modes=2),long=replace(FLEX,search=1.8,maximum=2.35),
                relaxed=replace(FLEX,anchor=.105),more=replace(FLEX,iterations=10))


def trial(name,run='softmix12',*,policies=WALLS):
    start = perf_counter()
    outer,inner = sheets(name,run)
    seams = cc.trace(outer,inner,*basal_data(name))
    model = cw.Walls(seams,registered.two.volume(name))
    root = folder(name,'walls',run)
    rows = []
    baseline,_ = model.score(per_edge=True)
    for key in ['straight',*policies]:
        begin = perf_counter()
        if key=='straight':
            coef,settings = None,{}
        else:
            p = policies[key]
            lattice,coeff = model.solve(p)
            coef = np.stack([lattice.W@c for c in coeff])
            settings = asdict(p)
            np.savez(root/(key+'.npz'),coeff=coeff,mid=model.mid,spacing=p.spacing)
        cost = perf_counter()-begin
        train = model.score(coef,train=True)
        test = model.score(coef)
        near = model.score(coef,flank=.72)
        far = model.score(coef,flank=1.32)
        q,r = model.score(coef,per_edge=True)
        pd.DataFrame(dict(edge_id=np.arange(len(q)),contrast=q,peaks=r,
                          change=q-baseline)).to_csv(root/(key+'.csv'),index=False)
        x = cw.evaluate(model.b,model.a,coef,np.linspace(0.,1.,15))
        dist = cw.length(np.diff(x,axis=0)).sum(0)-cw.length(model.a-model.b)
        row = dict(name=name,run=run,wall=key,**settings,**test,train=train['contrast'],
                   near=near['contrast'],far=far['contrast'],gain=np.mean(q-baseline),
                   better=np.mean(q>baseline+.02),worse=np.mean(q<baseline-.02),
                   extra=np.average(dist,weights=model.w),seconds=cost,total=perf_counter()-start)
        print(name,run,key,*[f'{k}={row[k]:.4g}' for k in ('contrast','train','peaks','better','worse','extra','seconds')])
        rows.append(row)
        path = 'extended.csv' if policies is EXTENDED else 'scores.csv'
        pd.DataFrame(rows).to_csv(root/path,index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['trial','extended'])
    parser.add_argument('name',choices=NAMES)
    parser.add_argument('--run',default='softmix12')
    args = parser.parse_args()
    trial(args.name,args.run,policies=WALLS if args.stage=='trial' else EXTENDED)
