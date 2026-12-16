"""Synthetic nucleus routes through known tilted or bent Bcat walls."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from check_bcat_refinement import wall
from organograph.projection import apical_routes as routes, lateral


def example(*, slope=.15, bend=.28, gap=False, crowded=True):
    s, vol, _, _, _, shift = wall(slope,bend,gap)
    # Construct columns following the known membrane motion. The nuclei
    # are observed at 8 µm, where the lateral displacement differs.
    depth = np.arange(17)*.5
    delta = np.stack((shift(depth),np.zeros_like(depth),depth),axis=1)
    columns = s.v[:,None]+delta
    relative = (routes._resample(vol,columns[:,3:8]).mean(axis=1)-1000.)/2400.
    xy = np.stack(np.meshgrid([7.5,12.5,17.5],[7.5,12.5,17.5]),axis=-1).reshape(-1,2)
    truth = np.column_stack((xy,np.full(len(xy),2.)))
    path = (truth[:,None]+delta[::-1]).copy()
    if crowded:
        # One displaced projection per row. The neighboring nucleus already
        # follows its own cell. No label identifying the error enters the fit.
        path[::3,:,0] += np.linspace(0.,4.7,len(depth))
    xyz = path[:,-1]
    wall_cost = routes.paths.wall_exposure(vol,path)
    prior = dict(path=path,steps=np.full(len(xy),16),xyz=xyz,reason=np.full(len(xy),'hit'),
                 face=np.zeros(len(xy),int),neck=np.zeros(len(xy),bool),review=np.zeros(len(xy),bool),
                 length_um=np.linalg.norm(np.diff(path,axis=1),axis=2).sum(axis=1),
                 gap_um=cKDTree(xyz).query(xyz,k=2)[0][:,1],exposure=wall_cost[:,0],
                 peak=wall_cost[:,1],integral=wall_cost[:,2])
    rec = dict(vertices=s.v,faces=s.f,nuclei_xyz=path[:,0])
    field = np.zeros((3,15,32,32),np.float32)
    field[2] = -1.
    field[0] = -slope
    return s, rec, prior, vol, relative, columns, field, truth


def benchmark():
    rows = []
    for case, args in [('control',dict(crowded=False)),('tilt',dict(bend=0.)),
                       ('bend',{}),('dim interval',dict(gap=True))]:
        s,rec,prior,vol,rel,columns,field,truth = example(**args)
        p = routes.Parameters()
        op = routes.interiors(s,rel,p)
        bank = dict(op, **routes.proposals(rec,vol,prior,s,op,columns,field,lateral.Parameters(),p))
        result = routes.resolve(s,prior,bank,p)
        for k,r in result.items():
            error = np.linalg.norm(r['xyz']-truth,axis=1)
            rows.append(dict(case=case,method=k,correct=int(np.sum(error < 1.)),
                             mean_um=error.mean(),max_um=error.max(),moved=int(r['moved'].sum())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    print(benchmark().round(4).to_string(index=False))

