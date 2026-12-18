"""Export closed, ID-linked cells, uncertainty indicators and the complete nucleus audit."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from run_cell_reconstruction import Study,DEFAULT,NAMES,OUT,folder,sheets,basal_data,cuts,cg,cw,cc,sm
from run_cell_apical import Ridges
from run_cell_shape import overlap,independent_index


def sensitivity(name,variants=('flow','pressure7','softmix12','local10','strong','density_fit12',
                                'strong_fit6',DEFAULT,'select14','linked10','resume10')):
    """Recompute straight heights and cap areas under distinct plausible registrations."""
    dst = folder(name,'sensitivity')
    net = basal_data(name)
    records = []
    for run in variants:
        b,a = sheets(name,run)
        s = cc.trace(b,a,*net)
        i,j = s.edges.T
        size = .5*(cw.length(s.basal[i]-s.basal[j])+cw.length(s.apical[i]-s.apical[j]))
        h = cw.length(s.basal-s.apical)
        def aggregate(x):
            return sum(np.bincount(c,weights=x) for c in s.owners.T)
        ids = np.unique(s.owners)
        mean = aggregate(.5*size*(h[i]+h[j]))[ids]/aggregate(size)[ids]
        d = pd.read_csv(OUT/name/'map'/(run+'_area.csv'))
        np.testing.assert_array_equal(d.patch_id,ids)
        d = d[['patch_id','area']].copy()
        d['height'] = mean
        d['run'] = run
        records.append(d)
    pd.concat(records).to_csv(dst/'maps.csv',index=False)


def compare_shapes(name,variants):
    """Compare registrations with the same independent fit on the same physical sheet."""
    dst = folder(name,'sensitivity')
    net = basal_data(name)
    index = independent_index(name)
    records = []
    for run in variants:
        b,a = sheets(name,run)
        s = cc.trace(b,a,*net)
        cap = cuts(a,s,'apical')
        row = overlap(cap,index)
        size = cw.length(s.apical[s.edges[:,0]]-s.apical[s.edges[:,1]])
        peri = sum(np.bincount(c,size) for c in s.owners.T)
        row['q'] = peri[row.patch_id]/np.sqrt(cap.areas()[row.patch_id])
        row['name'],row['run'] = name,run
        print(name,run,'median IoU',round(row.independent_iou.median(),4),
              'IoU over 0.6',sum(row.independent_iou>.6),'elongated',sum(row.q>7))
        records.append(row)
        pd.concat(records).to_csv(dst/'overlap.csv',index=False)


def controls(path,cells):
    values = pd.read_csv(path/'sensitivity/maps.csv')
    for key in ('height','area'):
        t = values.pivot(index='patch_id',columns='run',values=key).loc[cells.patch_id]
        units = 'um2' if key=='area' else 'um'
        for method in ('min','max','median'):
            cells[f'{key}_map_{method}_{units}'] = getattr(t,method)(axis=1).to_numpy()
    cells['area_spread'] = ((cells.area_map_max_um2-cells.area_map_min_um2)/cells.area_map_median_um2)
    cells['height_spread_um'] = cells.height_map_max_um-cells.height_map_min_um
    cells['area_sensitive'] = cells.area_spread>.30
    cells['height_sensitive'] = cells.height_spread_um>1.5


def audit(study,dst):
    source = OUT/study.name/'final'
    t = pd.read_csv(source/'audit.csv',float_precision='round_trip')
    t.rename(columns={'axis_gap_um':'shuffle_axis_gap_um'},inplace=True)
    b = t.loc[t.active,list('xyz')].to_numpy()
    t.loc[t.active,['apical_x','apical_y','apical_z']] = study.inner.lift(study.outer.directions(b))
    new = t.artificial
    origin = t.loc[new,list('xyz')].to_numpy()
    apex = t.loc[new,['apical_x','apical_y','apical_z']].to_numpy()
    measured = t[t.active & ~new & ~t.second_layer_flag]
    if new.any():
        neighbors = cKDTree(measured[list('xyz')].to_numpy()).query(origin,k=min(9,len(measured)))[1]
        depths = np.median(measured.projection_um.to_numpy()[neighbors.reshape(len(origin),-1)],axis=1)
        points,method = cg.synthetic_points(study.mesh,study.seam,study.view,
                    t.loc[new,'assigned_patch'].to_numpy(),origin,apex,depths,study.index)
        t.loc[new,['nucleus_x','nucleus_y','nucleus_z']] = points
        t.loc[new,'synthetic_depth_target_um'] = depths
        t.loc[new,'placement'] = method
    x = t[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError('Missing source or imputed 3D position')
    ids = t.assigned_patch.to_numpy()
    t['physical_3d_patch'] = cg.locate(study.mesh,x,preferred=ids)
    t.loc[t.active,'wall_clearance_um'] = cg.clearance(study.mesh,ids[t.active],x[t.active],study.index)[0]
    t.loc[t.active,'inside_3d'] = t.loc[t.active,'wall_clearance_um']>0.
    if not (t.loc[new,'physical_3d_patch']==ids[new]).all():
        raise ValueError('Synthetic position outside cell')
    if not np.array_equal(t.loc[t.active,'physical_3d_patch']==ids[t.active],
                          t.loc[t.active,'inside_3d']):
        raise ValueError('Inconsistent 3D inclusion')
    t['paired_removed'] = t.role.eq('deeper partner')
    t['disposition'] = np.select([new,t.active,t.paired_removed,t.status.eq('unprojected')],
                            ['imputed','retained','excluded pair','no usable projection'],default='excess')
    active = t[t.active].sort_values('assigned_patch').reset_index(drop=True)
    if not active.assigned_patch.is_unique or not t.cell_id.is_unique:
        raise ValueError('Duplicate ID')
    t.to_csv(dst/'audit.csv',index=False)
    active.to_csv(dst/'nuclei.csv',index=False)
    return t,active


def outlines(study,dst):
    e = study.seam
    i,j = e.edges.T
    edges = pd.read_csv(OUT/study.name/'final/edges.csv')
    for name,x in [('basal',e.basal),('apical',e.apical)]:
        length = cw.length(x[i]-x[j])
        edges[name+'_length_um'] = np.bincount(e.edge_id,length)
        peaks = Ridges(study.name,name)
        d,idx = peaks.tree.query((x[i]+x[j])*.5)
        ok = (d<=peaks.tol)&(abs(sm.dot(sm.unit(x[i]-x[j]),peaks.axis[idx]))<.5)
        edges[name+'_agreement'] = np.bincount(e.edge_id,length*ok)/np.bincount(e.edge_id,length)
    edges['lateral_contrast'],edges['lateral_peaks'] = study.model.score(verts=study.view,per_edge=True)
    edges['straight_contrast'],_ = study.model.score(verts=study.straight,per_edge=True)
    edges.to_csv(dst/'edges.csv',index=False)
    return edges


def evidence(edges,patches):
    ids = patches.patch_id.to_numpy()
    i,j = edges[['cell_a','cell_b']].to_numpy().T
    def aggregate(x):
        return (np.bincount(i,x,minlength=max(ids)+1)+np.bincount(j,x,minlength=max(ids)+1))[ids]
    np.testing.assert_array_equal(aggregate(np.ones(len(i))),patches.sides)
    adjacent = {k:set() for k in ids}
    for a,b in zip(i,j):
        adjacent[a].add(b)
        adjacent[b].add(a)
    for side in ('basal','apical'):
        w = edges[side+'_length_um']
        if not (w>0).all():
            raise ValueError('Collapsed side')
        np.testing.assert_allclose(aggregate(w),patches[side+'_perimeter_um'])
        patches[side+'_agreement'] = aggregate(w*edges[side+'_agreement'])/aggregate(w)
    w = edges.basal_length_um+edges.apical_length_um
    for channel in ('lateral_contrast','lateral_peaks','straight_contrast'):
        patches[channel] = aggregate(w*edges[channel])/aggregate(w)
    area = patches.set_index('patch_id').apical_area_um2
    patches['apical_relative'] = area.to_numpy()/np.array([np.median(area.loc[list(adjacent[k])]) for k in ids])
    patches['extreme_area'] = ~patches.apical_relative.between(.33,2.5) | patches.apical_area_um2.lt(2.)
    patches['irregular_height'] = patches.rim_sd_um.gt(2.5)
    patches['weak_apical'] = patches.apical_agreement.lt(.12)
    patches['weak_walls'] = patches.lateral_contrast.lt(.08)
    patches['review_area'] = patches.extreme_area | patches.area_sensitive | patches.weak_apical
    patches['review_height'] = patches.irregular_height | patches.height_sensitive | patches.weak_walls


SELECTED = 'linked10'


def export(name,tag,*,run=SELECTED,verify=True):
    s = Study(name,run)
    root = s.root/tag
    dst = folder(name,'reconstruction' if run==SELECTED and tag=='local' else f'reconstruction_{run}_{tag}')
    checks = pd.read_csv(root/'collision_checks.csv').iloc[-1]
    if checks.hits or not checks.global_check:
        raise ValueError('Missing final geometric validation')
    with np.load(root/'layers.npz') as z:
        x = z['xyz']
        fraction = z['fraction']
    np.testing.assert_array_equal(x[[0,-1]],s.straight[[0,-1]])
    s.view[:] = x
    e = s.seam
    if verify and len(cg.intersections(s.mesh)):
        raise ValueError('Invalid 3D partition')
    ids = np.unique(e.owners)
    summary = cg.validate(s.mesh,s.base,s.apex,ids,s.index)
    audit_table,active = audit(s,dst)
    edges = outlines(s,dst)
    patches = pd.read_csv(OUT/name/'final/patches.csv')
    np.testing.assert_array_equal(ids,active.assigned_patch)
    np.testing.assert_array_equal(ids,patches.patch_id)
    np.testing.assert_array_equal(patches.cell_id,active.cell_id)
    for k in ('second_layer_flag','role','wall_clearance_um','inside_3d','physical_3d_patch',
              'moved','shift_um','projection_um'):
        patches[k] = active[k]
    patches['volume_um3'] = s.mesh.volumes()[ids]
    metrics = cg.cell_metrics(s.base,s.apex,e,vertices=x)
    for key,values in metrics.items():
        patches[key] = values
    patches['apical_basal_ratio'] = patches.apical_area_um2/patches.basal_area_um2
    patches['review_assignment'] = (patches.artificial | patches.second_layer_flag |
          patches.wall_clearance_um.lt(.25) | patches.shuffle_agreement.lt(.75))
    controls(OUT/name,patches)
    evidence(edges,patches)
    if 'absorbed' in patches:
        patches['review_assignment'] |= patches.absorbed.gt(0)
        patches['review_area'] |= patches.strong_merge
    other = overlap(s.apex,independent_index(name),subdivide=True)
    np.testing.assert_array_equal(other.patch_id,ids)
    patches = patches.merge(other,on='patch_id',validate='one_to_one')
    patches['apical_shape'] = patches.apical_perimeter_um/np.sqrt(patches.apical_area_um2)
    patches['elongated_apex'] = patches.apical_shape>7.
    patches['review_area'] |= patches.elongated_apex
    patches.to_csv(dst/'cells.csv',index=False)
    for side,cap in [('basal',s.base),('apical',s.apex)]:
        np.savez(dst/(side+'.npz'),xyz=cap.xyz,faces=cap.faces.astype(np.int32),patch=cap.patch)
    np.savez(dst/'walls.npz',xyz=x,edges=e.edges,edge_id=e.edge_id,owners=e.owners,fraction=fraction,
             basal_face=e.basal_face,apical_face=e.apical_face)
    summary.update(name=name,run=s.run,tag=tag,intersections=int(checks.hits),
                   measured=len(s.observed),original=int((~audit_table.artificial).sum()),
                   synthetic=int(active.artificial.sum()),excluded=int((~audit_table.active).sum()),
                   measured_outside=int((active.wall_clearance_um<0.).sum()),
                   uncertain_area=int(patches.review_area.sum()),uncertain_height=int(patches.review_height.sum()),
                   area_um2=patches.apical_area_um2.sum(),median_height_um=patches.height_um.median(),
                   median_area_um2=patches.apical_area_um2.median())
    print(summary)
    (dst/'checks.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['sensitivity','export','overlap'])
    parser.add_argument('name',choices=NAMES)
    parser.add_argument('--tag',default='local')
    parser.add_argument('--run',default=SELECTED)
    args = parser.parse_args()
    if args.stage=='overlap':
        compare_shapes(args.name,('flow','density_fit12','strong_fit12','passive14','hybrid14',
                                   'roundmild18','roundfirm18','roundfree18','select14','compact14',
                                   'select20','resume10','linked10','pinned10'))
    elif args.stage=='sensitivity':
        sensitivity(args.name)
    else:
        export(args.name,args.tag,run=args.run)
