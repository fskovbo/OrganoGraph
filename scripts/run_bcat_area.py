"""Notebook 37. Measure geometric sensitivity at fixed apical patch ownership."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import igl
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

import run_bcat_signal as signals
from organograph.mesh.apical_alignment import _collisions
from organograph.mesh.curvature_mean import face_areas, vertex_normals
from organograph.mesh.surface_fairing import smooth_surface, projected_area_ratio, patch_areas

ROOT = signals.OUT.parent/'bcat_area'
SCALES = {'light':.8,'smooth':1.3,'strong':1.8}


def geometry(name,side):
    with np.load(signals.OUT/name/side/'level0.npz') as z:
        return z['xyz'].astype(float),z['faces'].astype(np.int64)


def lumen(name):
    source = signals.ap.inputs(name)[0]
    with np.load(source.parent/'repair.npz') as z:
        mask = z['source']>0
        edge = mask & ~ndimage.binary_erosion(mask)
        wall = np.argwhere(edge)[:,::-1]*z['step_um']+z['origin_xyz']
        provenance = z['source'][edge]
        paths = [z[k] for k in z.files if k.startswith('path_')]
    return wall,provenance,paths


def signed(x,v,f):
    return igl.signed_distance(x,v,f,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]


def metrics(v,f,neighbor):
    a,b,c = v[f].transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    n = cross/np.linalg.norm(cross,axis=1)[:,None]
    angle = np.degrees(np.arccos(np.clip((n[:,None]*n[neighbor]).sum(2),-1.,1.)))
    return dict(area_um2=face_areas(v,f).sum(),volume_um3=(cross*(a-v.mean(0))).sum()/6.,
                turn_rms_deg=np.sqrt(np.mean(angle**2)),turn_p99_deg=np.percentile(angle,99),
                turn_max_deg=angle.max())


def check_surface(v,x,f,basal,paths):
    # Every point of each triangle is within its longest edge of a vertex.
    clearance = -signed(x,*basal)
    longest = np.linalg.norm(x[f]-x[np.roll(f,1,axis=1)],axis=2).max()
    if clearance.min()<=longest or _collisions(x[f]):
        raise ValueError('Check containment and self-intersection before exporting')
    old = [-signed(line,v,f) for line in paths]
    new = [-signed(line,x,f) for line in paths]
    info = dict(clearance_um=clearance.min(),paths=len(paths))
    if paths:
        before,after = np.concatenate(old),np.concatenate(new)
        if after.min()<=0:
            raise ValueError('A connecting path left the smoothed lumen')
        info.update(path_min_um=after.min(),path_change_um=np.median(after-before),
                    path_max_loss_um=np.max(before-after))
    return info


def study(name):
    dest = ROOT/name
    dest.mkdir(exist_ok=True,parents=True)
    ref = geometry(name,'basal')
    v,f = geometry(name,'apical')
    manifest = signals.OUT.parent/'bcat_apical_polygons/default/manifest.json'
    patch_dir = Path(json.loads(manifest.read_text())['records'][name]['folder'])
    with np.load(patch_dir/'polygons.npz') as z:
        owner = z['face_patch']
    cells = pd.read_csv(patch_dir/'patches.csv').set_index('patch_id')
    cells = cells.loc[cells.usable,['area_um2']].rename(columns={'area_um2':'original'})
    keys = cells.index.to_numpy()
    count = int(keys.max())+1
    old,missing = patch_areas(v,f,owner,count)
    np.testing.assert_allclose(cells.original,old[keys],rtol=1.e-6)
    wall,source,paths = lumen(name)
    provenance = source[cKDTree(wall).query(v[f].mean(axis=1))[1]]
    for j,key in enumerate(('supplied','recovered','tube'),1):
        region,_ = patch_areas(v,f,np.where(provenance==j,owner,-1),count)
        cells[key+'_fraction'] = region[keys]/old[keys]
    arrays = dict(original=v,faces=f,patch_id=owner,provenance=provenance)
    rows = []
    for side,(vertices,faces) in [('apical',(v,f)),('basal',ref)]:
        neighbor = igl.triangle_triangle_adjacency(faces)[0]
        if (neighbor<0).any():
            raise ValueError('Expected a closed input')
        start = metrics(vertices,faces,neighbor)
        def record(key,x):
            item = metrics(x,faces,neighbor)
            move = np.linalg.norm(x-vertices,axis=1)
            item.update(organoid=name,side=side,method=key,
                        area_change_pct=100*(item['area_um2']/start['area_um2']-1),
                        volume_change_pct=100*(item['volume_um3']/start['volume_um3']-1),
                        p95_move_um=np.percentile(move,95),max_move_um=move.max(),
                        min_oriented_ratio=projected_area_ratio(vertices,x,faces).min())
            if side=='apical':
                a,other = patch_areas(x,f,owner,count)
                cells[key] = a[keys]
                change = 100*(a[keys]/old[keys]-1.)
                wall_dist = np.sqrt(igl.point_mesh_squared_distance(wall,x,f)[0])
                item.update(unresolved_um2=other,wall_p95_um=np.percentile(wall_dist,95),
                            wall_over_3_pct=100*np.mean(wall_dist>3.),
                            patch_median_pct=np.median(change),patch_worst_pct=change.min(),
                            patch_abs95_pct=np.percentile(abs(change),95),
                            above_5=int(np.sum(abs(change)>5.)))
                if key!='guide':
                    item.update(check_surface(v,x,f,ref,paths))
                    arrays[key] = x
            rows.append(item)
            signals.log(name,side,key,'area %',round(item['area_change_pct'],3),
                        'angle',round(item['turn_p99_deg'],2))
        record('original',vertices)
        for key,scale in SCALES.items():
            if side=='basal' and key!='smooth':
                continue
            smooth,guide = smooth_surface(vertices,faces,scale,return_guide=True)
            record(key,smooth)
            if key=='smooth':
                record('guide',guide)
                if side=='apical':
                    # Alternative transfer of the same original patch boundaries.
                    # Diagnostic only, as closest points can compress triangles.
                    feet = igl.point_mesh_squared_distance(v,smooth,f)[2]
                    cells['closest'] = patch_areas(feet,f,owner,count)[0][keys]
                    arrays['normals'] = vertex_normals(SimpleNamespace(v=smooth,f=f),outward=False)
                    igl.write_triangle_mesh(dest/'apical_smooth.ply',smooth,f,igl.FileEncoding.Binary)
                    path_points = [pd.DataFrame(dict(path_id=j,sample=np.arange(len(t)),
                                        before_um=-signed(t,v,f),after_um=-signed(t,smooth,f)))
                                   for j,t in enumerate(paths)]
                    if path_points:
                        pd.concat(path_points).to_csv(dest/'paths.csv',index=False)
    cells['change_pct'] = 100*(cells.smooth/cells.original-1.)
    cells['transfer_pct'] = 100*(cells.closest-cells.smooth)/cells.original
    cells['sensitive'] = (cells.change_pct.abs()>5.) | (cells.transfer_pct.abs()>2.)
    cells.to_csv(dest/'patches.csv')
    pd.DataFrame(rows).to_csv(dest/'summary.csv',index=False)
    np.savez(dest/'surfaces.npz',**arrays)
    (dest/'source.json').write_text(json.dumps(dict(name=name,scales_um=SCALES,units='µm',
            input=str(signals.OUT/name/'apical/level0.npz'),patches=str(patch_dir),
            repair=str(signals.ap.inputs(name)[0].parent/'repair.npz')),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--names',nargs='+',choices=signals.NAMES,default=signals.NAMES)
    for n in parser.parse_args().names:
        study(n)

