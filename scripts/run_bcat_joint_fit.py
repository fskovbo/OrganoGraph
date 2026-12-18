"""Run Bcat joint fitting, including fixed-nucleus splits before assignment."""
import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from organograph.projection.binarize import local_surface_statistics
from organograph.projection.contrast import equalize_surface_contrast
from organograph.segmentation import bcat, bcat_polygons as polygons

EXPORTS = ROOT/'exports'
OUT = EXPORTS/'bcat_joint_fit'


def manifest(folder):
    return json.loads((EXPORTS/folder/'manifest.json').read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:14]


def fingerprint(files):
    return {str(f):hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}


def inputs(name):
    study = manifest('bcat_projection_study')
    key = study['pooled_choice']
    ref = study['records'][name]['reference']
    field = EXPORTS/'bcat_projection_study'/'models'/name/f'{key}.npz'
    with np.load(ref) as z:
        mesh = SimpleNamespace(v=z['vertices_xyz_um'], f=z['faces'])
        normals = z['normals_xyz']
    with np.load(field) as z:
        values = dict(mean=z['mean'], equalized=z['equalized'])
    return dict(name=name, mesh=mesh, normals=normals, values=values, gain=study['gain'],
                field=str(field), reference=ref, model=key, color_limits=study['records'][name]['color_limits'])


def partition(data, fit, force=False):
    key = dict(files=fingerprint([data['field'],data['reference'],bcat.__file__]),
               gain=data['gain'],parameters=asdict(fit))
    folder = OUT/data['name']
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/f'partition_{digest(key)}.npz'
    if force or not file.exists():
        mesh,values,config = data['mesh'],data['values'],data['gain']
        stats = local_surface_statistics(mesh,values['mean'],**{k:config[k] for k in
            ('radius_um','percentiles','min_valid_area_fraction','min_valid_vertices')})
        gain = equalize_surface_contrast(values['mean'],stats,**{k:config[k] for k in
            ('target_contrast','strength','gain_limits')})
        np.testing.assert_allclose(gain['equalized'],values['equalized'],rtol=2.e-5,equal_nan=True)
        fields = dict(**stats,gain=gain['gain'],original_mean=values['mean'],equalized=values['equalized'])
        result = bcat.initialize_bcat_surface(mesh,fields,fit)
        np.savez_compressed(file,**{k:result[k] for k in ('fitted','seeds','watershed','merged')},
                            **result['evidence'],history=json.dumps(result['refinement']),
                            metadata_json=json.dumps(key))
        print(data['name'],'membrane initialization',len(result['seeds']),'seeds,',
              len(np.unique(result['fitted'][result['fitted']>=0])),'basins',flush=True)
    return file


def save_network(net,path):
    """Store base charts as well as coordinates so resumed optimization is identical."""
    ids=net.used_corners()
    edges=net.edges()
    charts={f'{a},{b}':[t.origin.tolist(),t.normal.tolist()]
            for (a,b),t in net.edge_charts.items() if (a,b) in edges}
    obj=dict(parameters=asdict(net.p),cells=net.cells,sources=net.source_cells,
             normals={c:net.cell_normals[c].tolist() for c in net.cells},targets=net.area_targets,
             omitted=net.omitted,new=sorted(net.new_edges & set(edges)),charts=charts)
    np.savez_compressed(path,meta=json.dumps(obj,default=lambda v:v.item()),ids=ids,
                        xyz=[net.xyz[k] for k in ids],anchors=[net.anchors[k] for k in ids],
                        coordinates=[net.coordinates[k] for k in ids],limits=[net.node_limits[k] for k in ids])


def restore(path, partition_file, mesh):
    with np.load(path) as f, np.load(partition_file) as field:
        obj=json.loads(str(f['meta']))
        geom=polygons.SurfaceGeometry(bcat.SurfaceGraph(mesh))
        net=polygons.PolygonNetwork(geom,field['evidence'],field['quality'],polygons.PolygonParameters(**obj['parameters']))
        if 'refined_file' in field:
            from organograph.segmentation.refined_evidence import RefinedEvidence
            net.evidence = RefinedEvidence.load(geom.surface.f,str(field['refined_file']))
        net.cells={int(c):tuple(t) for c,t in obj['cells'].items()}
        net.source_cells={int(c):tuple(t) for c,t in obj['sources'].items()}
        net.area_targets={int(c):a for c,a in obj['targets'].items()}
        net.cell_normals={int(c):np.array(v) for c,v in obj['normals'].items()}
        net.omitted=obj['omitted']
        net.new_edges=set(map(tuple,obj['new']))
        for k,pos,anchor,coord,limit in zip(f['ids'],f['xyz'],f['anchors'],f['coordinates'],f['limits']):
            k=int(k)
            net.xyz[k],net.anchors[k],net.coordinates[k],net.node_limits[k]=pos,anchor,coord,limit
            net.node_charts[k]=geom.chart(anchor,limit+2.5)
        for key,(origin,normal) in obj['charts'].items():
            e=tuple(map(int,key.split(',')))
            radius=.75*np.linalg.norm(net.xyz[e[0]]-net.xyz[e[1]])+4.
            try:
                net.edge_charts[e]=geom.chart(np.array(origin),radius,np.array(normal))
            except polygons.ChartError:
                # The larger restore margin can include a second fold at a neck.
                for margin in (1.,1.5,2.,2.5,3.):
                    try:
                        chart=geom.chart(np.array(origin),radius-margin,np.array(normal))
                        chart.line(*(net.xyz[k] for k in e))
                    except polygons.ChartError:
                        continue
                    net.edge_charts[e]=chart
                    break
                else:
                    raise
    return net


def initial(data,force=False):
    """Stage 14 has no nucleus inputs. Its own caches are reusable across assignment runs."""
    name=data['name']
    file=partition(data,bcat.FitParameters(shape_index_penalty=.09),force)
    p=polygons.PolygonParameters(geometry_weight=.45,side_penalty=5.,proposals_to_refine=1)
    token=digest([file.name,asdict(p),fingerprint([polygons.__file__])])
    folder=file.parent/f'initial_{token}'
    folder.mkdir(exist_ok=True)
    path=folder/'network.npz'
    if force or not path.exists():
        t=time.monotonic()
        def log(*args):
            print(name,round(time.monotonic()-t,1),*args,flush=True)
        if not force and (folder/'straight.npz').exists():
            net=restore(folder/'straight.npz',file,data['mesh'])
        else:
            with np.load(file) as z:
                init=dict(surface=bcat.SurfaceGraph(data['mesh']),fitted=z['fitted'],
                          evidence={k:z[k] for k in ('evidence','quality')})
            net,_=polygons.network_from_partition(init,p)
            net.set_area_targets()
            log('cycles',len(net.cells),'omitted',net.omitted[:5])
            save_network(net,folder/'seeds.npz')
            history=net.optimize()
            log('straight',history,'objective',net.objective())
            pd.DataFrame(history).to_csv(folder/'optimization.csv',index=False)
            save_network(net,folder/'straight.npz')
        net,decisions=polygons.improve_topology(net)
        log('initial topology',len(net.cells),len(decisions),'proposals',int(decisions.accepted.sum()),'accepted')
        decisions.to_csv(folder/'proposals.csv',index=False)
        save_network(net,path)
    return path,file


def evidence(name, net, file, parameters=None, force=False):
    from organograph.segmentation import joint_evidence as je
    from organograph.projection import nucleus_paths as paths
    import run_bcat_projection_study as study
    p=parameters or je.EvidenceParameters()
    info=manifest('bcat_nucleus_paths')['records'][name]
    meta=next(r for r in manifest('bcat_nucleus_drift')['records'] if r['organoid']==name)
    cache=meta['source']['nuclei_cache']
    key=digest([fingerprint([je.__file__,cache,info['traces'],info['table'],file,paths.__file__]),
                info['parameters'],asdict(p)])
    path=file.parent/f'evidence_{key}.npz'
    csv=path.with_suffix('.csv')
    if force or not path.exists() or not csv.exists():
        with np.load(cache) as src, np.load(info['traces']) as traces:
            np.testing.assert_array_equal(src['vertices'],net.geometry.surface.v)
            table,alts=je.nucleus_table(net.geometry.surface,pd.read_csv(info['table']),src,p)
            volume=study.inputs(name)
            cloud=je.candidate_cloud(net,table,alts,dict(traces),volume,paths.PathParameters(**info['parameters']),p)
        table.to_csv(csv,index=False)
        np.savez_compressed(path,cloud=cloud,parameters=json.dumps(asdict(p)))
        print(name,len(table),'nuclei',len(cloud),'candidate positions',flush=True)
    with np.load(path) as z:
        return je.Evidence(pd.read_csv(csv),z['cloud']),path


def checkpoint(folder,stage,net,index,ev,match,protected,contrast,edited=()):
    """Export all nuclei, including provisional matches and those without any assignment."""
    import igl
    from organograph.segmentation import joint_fit as joint
    from organograph.segmentation.bcat_anomaly import _aspect
    from run_bcat_nucleus_paths import near_edges
    from scipy.spatial import cKDTree
    stem=folder/str(stage)
    surface=net.geometry.surface
    description=polygons.describe_network(net)
    edges,patches=description['edges'],description['cells']
    if (not edges.valid.all() or not patches.geometry_valid.all() or net.omitted
            or len(net.used_corners())-len(net.edges())+len(net.cells)!=
            len(surface.v)-len(surface.edges)+len(surface.f)):
        raise ValueError(f'Invalid mesh partition in stage {stage}')
    if match is not None:
        joint.validate_assignment(index,match,ev)
    positions=match.positions(ev) if match is not None else ev.ref.copy()
    valid=ev.valid
    ref,hits=index.locate(ev.ref)
    owner,current_hits=index.locate(positions)
    if np.any(hits[valid]!=1) or np.any(current_hits[valid]!=1):
        raise ValueError('A valid endpoint must have exactly one measured containing patch')
    table=ev.table.copy()
    assigned=np.full(len(table),-1,int) if match is None else match.owner
    table['anchor_patch'],table['containing_patch'],table['assigned_patch']=ref,owner,assigned
    table['assignment_status']=np.select([~valid,assigned>=0],
        ['no projection','assigned'],default='unmatched' if match is not None else 'containment only')
    table['protected']=np.isin(assigned,list(protected))
    table['edited_patch']=np.isin(owner,list(edited))
    table[['x','y','z']]=positions
    table['shift_um']=np.linalg.norm(positions-ev.ref,axis=1)
    table['surface_move_um']=np.where(valid,0.,np.nan)
    table['assignment_cost']=np.nan
    if match is not None:
        table['assignment_cost']=match.match_cost
        table.loc[valid,'surface_move_um']=ev.distance[match.choice[valid]]
        np.testing.assert_array_equal(ev.rows[match.choice[valid]],np.flatnonzero(valid))
    table['new_patch']=(assigned>=0)&(assigned!=ref)
    table['near_edge']=False
    table.loc[valid,'near_edge']=near_edges(positions[valid],description['segments'])
    table.loc[valid,'nearest_um']=cKDTree(positions[valid]).query(positions[valid],k=2)[0][:,1]
    _,face,point=igl.point_mesh_squared_distance(positions[valid],surface.v,surface.f.astype(np.int64))
    np.testing.assert_allclose(point,positions[valid],atol=1.e-5,rtol=0.)
    tri=surface.f[face]
    weights=igl.barycentric_coordinates(point,*(surface.v[col] for col in tri.T))
    table.loc[valid,'endpoint_contrast']=np.sum(weights*contrast[tri],axis=1)
    table['bright']=table.endpoint_contrast>=.55
    patches['shape_index']=[net.cell_shape(c)['shape_index'] for c in patches.cell_id]
    patches['aspect']=[_aspect(net,c) for c in patches.cell_id]
    patches['reference_area_um2']=[net.area_targets[c] for c in patches.cell_id]
    patches['area_ratio']=patches.tangent_area_um2/patches.reference_area_um2
    patches['edited']=patches.cell_id.isin(edited)
    patches['protected']=patches.cell_id.isin(protected)
    centers=np.array([index.regions[c].center for c in patches.cell_id])
    patches[['x','y','z']]=centers
    for label,ids in [('anchor_count',ref),('inside_count',owner),
                      ('ordinary_inside',owner[~ev.flag]),('flagged_inside',owner[ev.flag])]:
        patches[label]=patches.cell_id.map(pd.Series(ids).value_counts()).fillna(0).astype(int)
    matched={int(c):table.cell_id.iloc[i] for i,c in enumerate(assigned) if c>=0}
    patches['nucleus_id']=patches.cell_id.map(matched).fillna('')
    patches['vacant']=(patches.nucleus_id=='') if match is not None else patches.inside_count==0
    patches['shape_alert']=(~patches.degree_ok)|(patches.aspect>1.8)|(patches.shape_index>4.35)
    edges['weak']=(edges.support<net.p.support_threshold)|(edges.observed_fraction<.85)|(edges.raw_quality<.15)
    adjacency=edges[['cell_a','cell_b']].copy()
    for col in ('a','b'):
        adjacency['nucleus_'+col]=adjacency['cell_'+col].map(matched)
    adjacency['length_um']=edges.surface_length_um
    adjacency['weak']=edges.weak
    for label,df in [('patches',patches),('edges',edges),('nuclei',table),('adjacency',adjacency)]:
        df.to_csv(str(stem)+'_'+label+'.csv',index=False)
    np.savez_compressed(stem.with_suffix('.npz'),**{k:description[k] for k in
        ('segments','segment_faces','segment_edge','corner_ids','corners')},
        cycles=json.dumps(description['cycles']))
    ordinary=valid&~ev.flag
    return dict(stage=stage,patches=len(patches),edges=len(edges),valid=int(valid.sum()),
                possible_second_layer=int(ev.flag.sum()),no_projection=int((~valid).sum()),
                matched=len(matched) if match is not None else np.nan,
                ordinary_unmatched=int((ordinary&(assigned<0)).sum()) if match is not None else np.nan,
                flagged_matched=int((ev.flag&(assigned>=0)).sum()) if match is not None else np.nan,
                vacant=int(patches.vacant.sum()),edited=int(patches.edited.sum()),
                protected=int(patches.protected.sum()),different_patch=int(table.new_patch.sum()),
                anchor_single=int((patches.anchor_count==1).sum()),
                single=int((patches.inside_count==1).sum()),empty=int((patches.inside_count==0).sum()),
                multiple=int((patches.inside_count>=2).sum()),ordinary_multiple=int((patches.ordinary_inside>=2).sum()),
                near_edge=int(table.near_edge.sum()),bright=int(table.bright.sum()),
                shape_alerts=int(patches.shape_alert.sum()),q_median=patches.shape_index.median(),
                q90=patches.shape_index.quantile(.9),degree_ok_pct=100*patches.degree_ok.mean(),
                weak_edges=int(edges.weak.sum()),support=np.average(edges.support,weights=edges.surface_length_um),
                move_p95_um=table.surface_move_um.quantile(.95))


def run_one(name,parameters=None,force=False,split_parameters=None):
    from organograph.segmentation import joint_fit as joint, joint_topology as topology, joint_splits
    from organograph.segmentation import nucleus_assignment, bcat_anomaly
    p=parameters or joint.JointParameters()
    splits=split_parameters or joint_splits.SplitParameters()
    data=inputs(name)
    initial_file,part=initial(data)
    ep=next(x for x in manifest('bcat_nucleus_drift')['records'] if x['organoid']==name)
    projection=manifest('bcat_nucleus_paths')['records'][name]
    obs=manifest('bcat_nucleus_motion')['records'][name]['observations']
    with np.load(ep['source']['nuclei_cache']) as z:
        source=json.loads(str(z['metadata_json']))['nuclei_metadata']
    from organograph.segmentation import joint_evidence
    from organograph.projection import nucleus_paths
    evidence_parameters=joint_evidence.EvidenceParameters(depth_ratio=p.depth_ratio)
    key=dict(inputs=fingerprint([initial_file,part,projection['table'],projection['traces'],
                                 ep['source']['nuclei_cache'],obs]),
             code=fingerprint([__file__,joint.__file__,topology.__file__,joint_evidence.__file__,
                               nucleus_assignment.__file__,bcat_anomaly.__file__,polygons.__file__,
                               nucleus_paths.__file__,joint_splits.__file__]),
             parameters=asdict(p),evidence_parameters=asdict(evidence_parameters),
             split_parameters=asdict(splits))
    folder=OUT/name/f'joint_{digest(key)}'
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'result.json'
    if file.exists() and not force:
        return json.loads(file.read_text())
    t=time.monotonic()
    def log(*args):
        print(name,round(time.monotonic()-t,1),*args,flush=True)
    net=restore(initial_file,part,data['mesh'])
    joint.validate_geometry(net)
    ev,ev_file=evidence(name,net,part,evidence_parameters)
    optimize(name,net,ev,obs,folder,p,splits,log)
    info=dict(name=name,folder=str(folder),model=data['model'],field=data['field'],reference=data['reference'],
              color_limits=data['color_limits'],evidence=str(ev_file),source_csv=source['source_csv'],
              source_csv_sha256=source['source_csv_sha256'],initial=str(initial_file),partition=str(part),**key)
    file.write_text(json.dumps(info,indent=2))
    return info


def optimize(name,net,ev,obs,folder,p,splits,log):
    """Run stages 14–17 from a nucleus-independent fit and a fresh candidate cloud."""
    from organograph.segmentation import joint_fit as joint, joint_topology as topology, joint_splits
    with np.load(obs) as z:
        contrast=z['contrast']
    report=[]
    def record(stage,model,regions,assignment,locks,edited=()):
        score=checkpoint(folder,stage,model,regions,ev,assignment,locks,contrast,edited)
        score.update(organoid=name)
        report.append(score)
        log('stage',stage,'patches',score['patches'],'matches',score['matched'],'q90',round(score['q90'],3))
    index=joint.validated_index(net)
    record(14,net,index,None,{})
    net,proposals,changes=joint_splits.refine(net,index,ev,splits)
    joint.validate_geometry(net)
    proposals.to_csv(folder/'14b_proposals.csv',index=False)
    save_network(net,folder/'14b_network.npz')
    index=joint.validated_index(net)
    pre=checkpoint(folder,'14b',net,index,ev,None,{},contrast,changes)
    pd.DataFrame([dict(pre,organoid=name)]).to_csv(folder/'14b_summary.csv',index=False)
    log('stage 14b',int(proposals.accepted.sum()),'splits,',pre['ordinary_multiple'],'crowded patches')
    assigned=joint.solve(joint.candidate_table(net,index,ev,p,False),ev,p)
    locked=joint.safe_cells(net,index,assigned,ev,p)
    record(15,net,index,assigned,locked)
    net,assigned,index,locked,history=joint.joint_geometry(net,assigned,index,ev,p,locks=locked)
    pd.DataFrame(history).to_csv(folder/'16_history.csv',index=False)
    save_network(net,folder/'16_network.npz')
    record(16,net,index,assigned,locked)
    final,matched,idx,edits,decisions,history=topology.improve(net,index,assigned,ev,locked,p,progress=log)
    decisions.to_csv(folder/'17_proposals.csv',index=False)
    history.to_csv(folder/'17_history.csv',index=False)
    save_network(final,folder/'17_network.npz')
    record(17,final,idx,matched,locked,edits)
    pd.DataFrame(report).to_csv(folder/'summary.csv',index=False)


def run(parameters=None,force=False,split_parameters=None):
    sources={name:run_one(name,parameters,force,split_parameters) for name in manifest('bcat_nucleus_paths')['records']}
    metrics=pd.concat([pd.read_csv(Path(v['folder'])/'summary.csv') for v in sources.values()],ignore_index=True)
    metrics.to_csv(OUT/'comparison.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(records=sources),indent=2))
    return sources,metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--organoid',choices=list(manifest('bcat_nucleus_paths')['records']))
    parser.add_argument('--force',action='store_true',help='Repeat assignment, joint fitting and topology search')
    args=parser.parse_args()
    if args.organoid:
        run_one(args.organoid,force=args.force)
    else:
        run(force=args.force)
