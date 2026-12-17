"""Replay basal membrane repairs on notebook 39's immutable dense field and curves."""
import numpy as np
import pandas as pd

import run_bcat_contours as rc
from organograph.segmentation import membrane_repair as mr

NAMES = rc.NAMES
OUT = rc.OUT


def projections(name):
    t = pd.read_csv(OUT/name/'fine/ends_arc/nuclei.csv',float_precision='round_trip')
    t = t[t.valid]
    return np.c_[t[['ref_x','ref_y','ref_z']].to_numpy(),.3+.7*t.surface_score]


def save(name,step,net,log):
    path = rc.folder(name,'40',step)
    df = pd.DataFrame(log)
    if len(df):
        df.to_csv(path/'decisions.csv',index=False)
        print(name,step,df[df.accepted].reason.value_counts().to_dict(),flush=True)
    rc.record(name,'40',step,net)


def fit(name,tag,policy=mr.Policy(),*,order=('split','pair'),assisted=True):
    net = rc.resume(name,'fine','ends_arc')
    model = mr.Review(net,rc.field(name),projections(name) if assisted else None,policy=policy)
    for i,op in enumerate(order):
        if op=='split':
            net = model.interiors(net)
        else:
            net = model.pairs(net,level=i)
        save(name,tag+str(i+1),net,model.log)
        model.log.clear()
    rc.audit(name,[('40',tag+str(i+1)) for i in range(len(order))])


def restore(name,step):
    path = rc.folder(name,'40',step)
    net = rc.study.fit.restore(path/'model.npz',OUT/name/'fine/partition.npz',rc.fit.shape(name,'basal'))
    rc.study.set_metric(net,name)
    net.evidence = rc.field(name,clip=True)
    return rc.study.load_curves(net,path/'curves.npz')


def smooth(name,source,options):
    from organograph.segmentation.membrane_splines import Splines
    net = restore(name,source)
    curves = Splines(net,rc.field(name))
    for label,kwargs in options.items():
        fit = curves.solve(**kwargs)
        trial,frozen = curves.lift(fit.x)
        print(name,label,fit.nit,fit.message,fit.fun,len(frozen),flush=True)
        save(name,label,trial,[])
    rc.audit(name,[('40',label) for label in options])


def revisit(name):
    """Second look after the original junctions and curves have moved."""
    net = restore(name,'regular')
    p = mr.Policy(spacing=.30,gain=.107,split=.402,merge=.197,expanded=True,guarded=True)
    model = mr.Review(net,rc.field(name),projections(name),policy=p)
    net = model.pairs(net,level=2)
    net = model.interiors(net,depth=2)
    save(name,'retry',net,model.log)
    rc.audit(name,[('40','retry')])
    smooth(name,'retry',dict(repeated=dict(stiffness=.3,anchor=.079,steps=62)))


def sensitive(name):
    """Retry subtle walls in a compressed intensity range, then use full contrast."""
    net = restore(name,'regular')
    p = mr.Policy(spacing=.30,gain=.076,split=.421,merge=.19,expanded=True,guarded=True,late=True)
    field = rc.field(name)
    field.values = np.clip(field.values,0.,1.5)**.64
    model = mr.Review(net,field,projections(name),policy=p)
    net = model.pairs(net,level=2)
    net = model.interiors(net,depth=2)
    save(name,'sensitive',net,model.log)
    rc.audit(name,[('40','sensitive')])
    smooth(name,'sensitive',dict(checked=dict(stiffness=.36,anchor=.071,steps=72)))



def recommended(name):
    """Run the two repair passes with a joint curve fit after each one."""
    fit(name,'guard',mr.Policy(spacing=.40,gain=.093,split=.429,merge=.222,
                               expanded=True,guarded=True))
    smooth(name,'guard2',dict(regular=dict(stiffness=.33,anchor=.052,steps=55)))
    sensitive(name)


def controls(name):
    """Reproduce the alternative fits compared in notebook 40."""
    fit(name,'signal',assisted=False)
    fit(name,'first')
    fit(name,'reverse',mr.Policy(gain=.075,split=.405,merge=.24),order=('pair','split'))
    smooth(name,'first2',dict(spline={},flex=dict(stiffness=.15,anchor=.032),
                              firm=dict(stiffness=.52,anchor=.05)))
    fit(name,'wide',mr.Policy(spacing=.355,gain=.077,split=.406,merge=.224,expanded=True))
    smooth(name,'wide2',dict(aligned=dict(stiffness=.3,anchor=.052,steps=55)))
    revisit(name)


if __name__=='__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','signal','all'])
    parser.add_argument('names',nargs='*',default=list(NAMES))
    args = parser.parse_args()
    for name in args.names:
        if name not in NAMES:
            parser.error(f'No input cache for {name}')
        print(name,json.loads((OUT/name/'registration_auto.json').read_text())['label'],flush=True)
        if args.action=='signal':
            print('Using registered projections for the assignment audit only',flush=True)
            fit(name,'signal',assisted=False)
        else:
            print('Using registered projections for topology decisions and the assignment audit',flush=True)
            recommended(name)
            if args.action=='all':
                controls(name)
