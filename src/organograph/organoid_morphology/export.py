"""Consolidate accepted joint geometry and audit frozen biological conditions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import shutil
import numpy as np
import pandas as pd
from organograph.graph.io import load_cell_graph
from organograph.graph.lineages import LINEAGES, assign_lineages
from organograph.crypt_morphology.conditions import projected_membership
from organograph.crypt_morphology.datasets import load_hks_parent
from organograph.crypt_morphology.radial_metrics import load_export_patch
from organograph.crypt_morphology.patches import surface_moments, triangle_areas
from organograph.crypt_morphology.condition_policy import policy_metadata
from .data import default_export, sha256
from .assembly import load_organoid_representation
from .study import default_output


def default_joint_export():
    return default_output().parent/'joint_v1'


def _export_one(args):
    record, crypt_records, depth_records, export, output = args
    directory=Path(output)/'organoids'/record['organoid_id'];directory.mkdir(parents=True,exist_ok=True)
    graph_path=Path(crypt_records[0]['graph_path'])
    graph_sha=sha256(graph_path)
    if any(r['graph_sha256']!=graph_sha for r in crypt_records):raise ValueError('Cell graph changed')
    graph=load_cell_graph(graph_path);nodes=list(graph.nodes)
    cell_ids=np.array([graph.nodes[n]['cell_index'] for n in nodes],int)
    if len(np.unique(cell_ids))!=len(cell_ids):raise ValueError('Duplicate graph cell identities')
    cell_lookup={int(cell):j for j,cell in enumerate(cell_ids)}
    labels,_=assign_lineages(np.array([graph.nodes[n]['markers_bin'] for n in nodes]),graph.graph['marker_names'])
    projected=np.array([graph.nodes[n]['proj_vertex'] for n in nodes],int)
    villus,crypts,archive=load_organoid_representation(record['archive_source'])
    if len(crypts)!=len(crypt_records):raise ValueError('Incomplete joint crypt set')
    occupancy=np.zeros(len(nodes),int);observations={};cells=[];metadata=[]
    depths=pd.DataFrame(depth_records)
    for i,r in enumerate(crypt_records):
        cap=Path(export)/'radial_v1'/r['source_path']
        if sha256(cap)!=r['source_sha256']:raise ValueError('Source cap changed')
        patch,_,info=load_export_patch(cap);meta=info['metadata'];metadata.append(meta)
        with np.load(cap) as z:selected=z['selected_source_vertex_ids']
        member=projected_membership(projected,selected,meta['mesh_n_vertices']);occupancy+=member
        if member.sum()!=r['n_cells'] or r['n_cells']<10:raise ValueError('Crypt count/eligibility mismatch')
        original_counts=np.bincount(labels[member],minlength=len(LINEAGES))
        if not np.array_equal(original_counts,[r['full_count_'+n] for n in LINEAGES]):raise ValueError('Original crypt lineages differ')
        d=depths[depths.family_id.eq(r['family_id'])]
        ids=np.array([cell_lookup[int(cell)] for cell in d.cell_index],int)
        if len(ids)!=member.sum() or not np.array_equal(np.sort(ids),np.flatnonzero(member)):
            raise ValueError('Frozen crypt cell identities differ')
        if not np.array_equal(projected[ids],d.projected_vertex.to_numpy(int)):raise ValueError('Projection IDs differ')
        if not np.array_equal(np.array(LINEAGES)[labels[ids]],d.lineage.to_numpy()):raise ValueError('Lineage identities differ')
        keep=d.in_composition.to_numpy(bool)
        if not np.array_equal(keep,d.s.to_numpy(float)<=.75):raise ValueError('Depth crop differs')
        counts=np.bincount(labels[ids[keep]],minlength=len(LINEAGES))
        if counts.sum()!=r['composition_n_cells'] or counts.sum()==0:raise ValueError('Empty/mismatched composition')
        np.testing.assert_allclose(counts/counts.sum(),[r['fraction_'+n] for n in LINEAGES],atol=1e-12)
        observations[f'rim_{i}']=patch.vertices[patch.boundary]
        cells.extend(dict(organoid_id=r['organoid_id'],crypt_index=int(r['crypt_index']),cell_index=int(cell_ids[j]),
            projected_vertex=int(projected[j]),lineage=LINEAGES[labels[j]],in_composition=bool(k),s=float(s))
            for j,k,s in zip(ids,keep,d.s))
    if np.any(occupancy>1):raise ValueError('A cell belongs to multiple original crypts')
    if record.get('review_source'):
        with np.load(record['review_source']) as z:
            for i in range(len(crypts)):observations[f'rim_{i}']=z[f'refined_rim_{i}'].copy()
    vertices,faces,_,_,parent=load_hks_parent(metadata[0])
    if any(m['mesh_geometry_sha256']!=parent['mesh_geometry_sha256'] for m in metadata):raise ValueError('Parent geometry changed')
    area,center,radius=surface_moments(vertices,faces)
    tri=vertices[faces]-center;areas=triangle_areas(vertices,faces);s=tri.sum(1)
    covariance=(np.einsum('n,nai,naj->ij',areas,tri,tri)+np.einsum('n,ni,nj->ij',areas,s,s))/(12*area)
    # Deterministic triangle quadrature for an orientation sign check. Geometry
    # coordinates remain native; learning alignment is fitted separately.
    observations.update(parent_covariance=covariance,parent_center=center,parent_rms=radius,
        parent_quadrature=vertices[faces].mean(1),parent_quadrature_weights=areas/area)
    np.savez_compressed(directory/'observations.npz',**observations)
    shutil.copyfile(record['archive_source'],directory/'representation.npz')
    info=dict(record,n_organoid_cells=len(nodes),n_original_crypt_cells=int((occupancy>0).sum()),
        n_original_villus_cells=int((occupancy==0).sum()),graph_path=str(graph_path),graph_sha256=graph_sha,
        representation_path=str((directory/'representation.npz').relative_to(output)),
        representation_sha256=sha256(directory/'representation.npz'),
        observations_path=str((directory/'observations.npz').relative_to(output)),
        observations_sha256=sha256(directory/'observations.npz'),parent_rms=radius,
        parent_geometry_sha256=parent['mesh_geometry_sha256'],condition_policy=policy_metadata()['name'])
    (directory/'record.json').write_text(json.dumps(info,indent=2)+'\n')
    return info,cells


def export_joint_dataset(output=None,*,export=None,workers=4):
    """Keep native coefficients/poses, exact source rims and original cell masks.

    A refined cut changes geometry, not frozen biological memberships. No stitched
    mesh is a training target. Junction diagnostics remain explicit quality flags.
    """
    output=Path(output or default_joint_export()).resolve();export=Path(export or default_export()).resolve()
    output.mkdir(parents=True,exist_ok=True)
    base=default_output();studies=[(base,'audit_metrics.csv','ok'),
        (base.parent/'villus_boundary_refinement_v1','metrics.csv','rescued'),
        (base.parent/'villus_boundary_length20_v1','metrics.csv','rescued')]
    sources=[export/'radial_v1/manifest.csv',export/'conditions_depth75_v1/conditions.csv',
             export/'conditions_depth75_v1/cell_depths.csv',export/'conditions_depth75_v1/settings.json']
    records=[]
    for path,filename,status in studies:
        sources.extend([path/filename,path/'settings.json'])
        frame=pd.read_csv(path/filename,dtype={'dataset':str})
        for r in frame[frame.status.eq(status)].to_dict('records'):
            records.append(dict(organoid_id=r['organoid_id'],dataset=r['dataset'],split=r['split'],
                n_crypts=int(r['n_crypts']),geometry_stage=path.name,
                archive_source=str((path/r['representation_path']).resolve()),
                review_source=str((path/r['review_path']).resolve()) if 'review_path' in r else '',
                whole_symmetric_rms_relative=r['whole_symmetric_rms_relative'],
                rim_adjustment_max_relative=r['rim_adjustment_max_relative'],
                junction_flag=bool(r['rim_adjustment_max_relative']>.2)))
    if len({r['organoid_id'] for r in records})!=len(records):raise ValueError('Duplicate accepted organoid')
    policy=json.loads((export/'conditions_depth75_v1/settings.json').read_text())
    if policy['policy']!=policy_metadata():raise ValueError('Unexpected cell-condition policy')
    if policy['condition_sha256']!=sha256(sources[1]) or policy['cell_depths_sha256']!=sha256(sources[2]):
        raise ValueError('Frozen condition files changed')
    signature=dict(schema='joint_organoid_dataset_v1',export=str(export),lineages=list(LINEAGES),
        source_sha256={str(p):sha256(p) for p in sources},code_sha256=sha256(__file__),
        crypt_condition=['bottom75_lineage_fractions','organoid_crypt_count'],
        villus_condition=['total_organoid_cells','organoid_crypt_count'],conditions_frozen_across_cuts=True,
        geometry_target='independent component coefficients; never the stitched mesh',
        excluded_geometry='Seven unresolved complete eligible organoids remain excluded')
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text())!=signature:
        raise ValueError('Changed joint export configuration; use a new directory')
    if (output/'complete.json').exists():return pd.read_csv(output/'samples.csv')
    (output/'settings.json').write_text(json.dumps(signature,indent=2)+'\n')
    radial=pd.read_csv(sources[0],dtype={'dataset':str}).query("variant=='baseline'")
    conditions=pd.read_csv(sources[1],dtype={'dataset':str}).query("variant=='baseline'")
    crypt_table=radial.merge(conditions,on=['sample_id','family_id','organoid_id','dataset','timepoint','day','label_uid','crypt_index','variant'],validate='one_to_one')
    crypt_table=crypt_table[crypt_table.organoid_id.isin([r['organoid_id'] for r in records])].copy()
    depth=pd.read_csv(sources[2]);families=set(crypt_table.family_id);depth=depth[depth.family_id.isin(families)]
    jobs=[]
    for r in records:
        group=crypt_table[crypt_table.organoid_id.eq(r['organoid_id'])].sort_values('crypt_index')
        if len(group)!=r['n_crypts'] or not group.condition_valid.all():raise ValueError('Incomplete eligible organoid')
        r.update(timepoint=group.iloc[0].timepoint,day=float(group.iloc[0].day),label_uid=group.iloc[0].label_uid)
        jobs.append((r,group.to_dict('records'),depth[depth.family_id.isin(group.family_id)].to_dict('records'),str(export),str(output)))
    results=[];cells=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(_export_one,job) for job in jobs]):
            r,c=future.result();results.append(r);cells+=c
            if len(results)%100==0 or len(results)==len(jobs):print('Consolidated',len(results),'/',len(jobs),flush=True)
    table=pd.DataFrame(results).sort_values('organoid_id').reset_index(drop=True)
    crypt_table=crypt_table.merge(table[['organoid_id','split','n_organoid_cells','n_crypts']],on='organoid_id',validate='many_to_one')
    table.to_csv(output/'samples.csv',index=False);crypt_table.to_csv(output/'crypts.csv',index=False)
    pd.DataFrame(cells).to_csv(output/'cell_memberships.csv',index=False)
    (output/'complete.json').write_text(json.dumps(dict(organoids=len(table),crypts=len(crypt_table),
        split=table.split.value_counts().to_dict(),junction_flags=int(table.junction_flag.sum()),
        samples_sha256=sha256(output/'samples.csv'),crypts_sha256=sha256(output/'crypts.csv'),
        membership_sha256=sha256(output/'cell_memberships.csv')),indent=2)+'\n')
    return table
