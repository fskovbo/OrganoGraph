"""Immutable nucleus evidence for fitting Bcat polygons.

Each cloud contains feasible surface positions anchored to one measured
nucleus. Nothing here depends on a polygon or a previous assignment.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial import cKDTree

from ..projection import nucleus_paths as paths
from .bcat_polygons import ChartError
from .nucleus_assignment import AssignmentParameters, local_depths


@dataclass(frozen=True)
class EvidenceParameters:
    depth_ratio: float = 1.75
    depth_width: float = .22
    max_shift_um: float = 5.
    radial_steps: tuple = (.35,.75,1.25,1.9,2.7,3.55,4.35,4.9)
    directions: int = 20

    def __post_init__(self):
        if not (self.depth_width>0 and self.depth_ratio>1 and self.max_shift_um>0
                and self.directions>=4 and all(s>0 for s in self.radial_steps)):
            raise ValueError('Invalid depth or displacement parameters')


def surface_score(ratio, p):
    """Continuous heuristic for surface membership, with a neutral missing-depth prior."""
    return np.where(np.isfinite(ratio),expit((p.depth_ratio-ratio)/p.depth_width),.5)


def nucleus_table(surface, table, source, p):
    """Retain the complete 03 ID space, including nuclei without a surface projection."""
    methods = ('interior','sided','paths','polish')
    groups = {k:v.reset_index(drop=True) for k,v in table.groupby('method')}
    final = groups['polish']
    ids = final.raw_vertex.to_numpy()
    valid = ids>=0
    np.testing.assert_array_equal(source['cell_id'],final.cell_id)
    np.testing.assert_array_equal(source['projected_vertex_ids'],ids)
    np.testing.assert_array_equal(final.valid,valid)
    for k in methods:
        np.testing.assert_array_equal(groups[k].cell_id,final.cell_id)
    positions = np.stack([groups[m][['x','y','z']].to_numpy() for m in methods],axis=1)
    spread = np.sqrt(np.mean(np.sum((positions-positions[:,-1:])**2,axis=2),axis=1))
    # Agreement alone would give a perfect score to every unsupported fallback.
    tracked = groups['extended'].confidence.fillna(0.).to_numpy()
    support = np.maximum(final.radial_support.fillna(0.),final.wall_support.fillna(0.)).to_numpy()
    prior = .2+.45*tracked+.35*support
    confidence = prior*np.exp(-.5*(spread/1.2)**2)
    median,ratio,deep,count = local_depths(surface,ids,final.projection_um.to_numpy(),
                                          AssignmentParameters(deep_ratio=p.depth_ratio))
    out = final[['organoid','cell_id','valid','raw_vertex','projection_um','depth_um','target_um',
                 'radial_support','wall_support','crossing','contrast','close_pair']].copy()
    out['source_row'] = source['source_row']
    out[['nucleus_x','nucleus_y','nucleus_z']] = source['nuclei_xyz']
    out[['ref_x','ref_y','ref_z']] = positions[:,-1]
    out['reference_vertex'] = final.vertex
    out['neighbor_median_um'],out['neighbor_count'] = median,count
    out['depth_ratio'] = ratio
    out['surface_score'] = np.where(valid,surface_score(ratio,p),np.nan)
    out['second_layer_flag'] = deep
    out['depth_status'] = np.select([~valid, ~np.isfinite(ratio),deep],
                                    ['no projection','insufficient neighbors','possible second layer'],
                                    default='ordinary depth')
    out['spread_um'] = spread
    out['confidence'] = confidence
    return out,positions


def volume_penalty(field, traces, i, offsets, pixel):
    """Perturb the saved trajectory with zero displacement at the nucleus.

    A route crossing a measured wall or a bright barrier costs more than
    staying on the same side. Use the same reference for every fit stage.
    """
    use = np.isfinite(traces['levels'][i])
    curves = dict(zip(traces['stages'],traces['uv'][i][:,use]))
    trial = curves['polish']+np.linspace(0.,1.,len(field))[:,None]*offsets[:,None]
    axis = traces['axis'][i]
    wall = (axis,traces['wall'][i,use],1.) if np.isfinite(axis).all() else None
    cost,crossing,_ = paths.path_costs(field,trial,curves['extended'],pixel,wall)
    if not np.isfinite(cost[0]):
        raise ValueError('Missing reference path in a supplied 3D section')
    penalty = 1.8*np.maximum(cost-cost[0],0.)+2.6*np.maximum(crossing-crossing[0],0.)
    return penalty


def candidate_cloud(net, table, alternatives, traces, volume, section_p, p):
    """Bounded surface samples with displacement, surface and volume costs."""
    np.testing.assert_array_equal(table.cell_id,traces['cell_id'])
    geom = net.geometry
    tree = cKDTree(geom.surface.v)
    ring = (np.array(p.radial_steps)[:,None,None]*paths.directions(p.directions)).reshape(-1,2)
    pieces = []
    for i in np.flatnonzero(table.valid.to_numpy()):
        row = table.iloc[i]
        ref = alternatives[i,-1]
        try:
            chart = geom.chart(ref,p.max_shift_um+2.5)
            uv = np.vstack((np.zeros((1,2)),(alternatives[i,:-1]-ref)@chart.basis,ring))
            uv = uv[np.sort(np.unique(uv.round(5),axis=0,return_index=True)[1])]
            fractions = np.linspace(0.,1.,13)
            line = uv[:,None]*fractions[None,:,None]
            xyz = chart.lift(line.reshape(-1,2)).reshape(len(uv),-1,3)
            length = np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(axis=1)
            if np.linalg.norm(xyz[0,-1]-ref)>1.e-5 or not np.isfinite(xyz[0]).all():
                raise ChartError('Anchor outside local chart')
            signal = chart.sample(line.reshape(-1,2),net.evidence).reshape(len(uv),-1)
            valid = (length<=p.max_shift_um)&np.isfinite(signal).all(axis=1)
            valid[0] = True
            points = xyz[valid,-1]
            points[0] = ref
            length = length[valid]
            signal = np.nan_to_num(signal[valid],nan=.5)
            # Crossing a ridge with dimmer endpoints is more costly than
            # moving off one. The final signal cost is shared with stage 13.
            barrier = np.maximum(signal.max(axis=1)-np.maximum(.3,signal[:,0]),0.)
            image = 3.2*barrier+.45*signal[:,-1]+.45*length*np.maximum(0.,signal.mean(axis=1)-.32)
        except ChartError:
            points = ref[None]
            image = length = np.zeros(1)
        vol = np.zeros(len(length))
        use = np.isfinite(traces['levels'][i])
        if use.any() and len(points)>1:
            axes = paths.frame(volume['mesh'],volume['normals'],tree,row.raw_vertex)
            field,z = paths.sections(volume,traces['origin'][i],axes,row.depth_um,row.target_um,section_p)
            np.testing.assert_allclose(z,traces['levels'][i,use],atol=1.e-5)
            vol = volume_penalty(field,traces,i,(points-ref)@axes[:2].T,section_p.pixel_um)
        shift = (.18+.39*row.confidence)*length**2+.18*length
        cost = image+vol+shift
        keep = np.isfinite(cost)
        if not keep[0]:
            raise ValueError('The independent nucleus projection must be a candidate')
        pieces.append(np.column_stack((np.full(len(cost),i),points,length,image,vol,shift))[keep])
    return np.concatenate(pieces) if pieces else np.empty((0,8))


class Evidence:
    def __init__(self,table,cloud):
        self.table = table
        self.ref = table[['ref_x','ref_y','ref_z']].to_numpy(float)
        self.valid = table.valid.to_numpy(bool)
        self.score = table.surface_score.fillna(.5).to_numpy(float)
        self.flag = table.second_layer_flag.to_numpy(bool)
        self.rows = cloud[:,0].astype(int)
        self.xyz = cloud[:,1:4]
        self.distance = cloud[:,4]
        self.cost = cloud[:,5:].sum(axis=1)
        self.tree = cKDTree(self.xyz)
        self.anchors = np.full(len(table),-1,int)
        unique,first = np.unique(self.rows,return_index=True)
        self.anchors[unique] = first
        np.testing.assert_array_equal(unique,np.flatnonzero(self.valid))
        np.testing.assert_allclose(self.ref[unique],self.xyz[first],atol=1.e-6)
