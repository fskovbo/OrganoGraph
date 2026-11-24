"""Lineage probabilities transferred from cell territories to the radial cap.

No learned model or train/validation alignment is involved. Each family is
stored in its baseline radial chart; consumers apply their training-only phase.
Missing graph ownership is distinct from a measured unassigned lineage.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from organograph.graph.io import load_cell_graph
from organograph.graph.lineages import LINEAGES,assign_lineages
from .conditions import _sha,verify_condition_mesh
from .radial_export import radial_source_path
from .radial_representation import load_radial_representation,reconstruct_radial


def owner_probabilities(owners,cell_indices,lineages):
    owners=np.asarray(owners,int);ids=np.asarray(cell_indices,int);labels=np.asarray(lineages,int)
    if len(np.unique(ids))!=len(ids) or len(ids)!=len(labels):raise ValueError('Duplicate/mismatched cell IDs')
    if (ids<0).any() or (labels<0).any() or (labels>=len(LINEAGES)).any():raise ValueError('Invalid cell labels')
    lookup=np.full(max(int(owners.max(initial=-1)),int(ids.max(initial=-1)))+1,-1,int)
    lookup[ids]=labels
    vertex_labels=np.full(len(owners),-1,int);valid=owners>=0;vertex_labels[valid]=lookup[owners[valid]]
    result=np.zeros((len(owners),len(LINEAGES)),float);valid=vertex_labels>=0
    result[np.flatnonzero(valid),vertex_labels[valid]]=1
    return result,valid


def transfer_probabilities(parent_values,interpolation,vertices):
    """Compose the stored barycentric map, normalize known mass, fill only holes."""
    values=interpolation@np.asarray(parent_values,float);mass=values.sum(1)
    valid=mass>1e-10
    if not valid.any():raise ValueError('No observed lineage territories in this crypt')
    values[valid]/=mass[valid,None]
    if not valid.all():
        nearest=cKDTree(np.asarray(vertices)[valid]).query(np.asarray(vertices)[~valid])[1]
        values[~valid]=values[valid][nearest]
    return values,dict(partially_missing_vertex_fraction=float((mass<1-1e-8).mean()),filled_vertex_fraction=float((~valid).mean()))


def sample_radial_field(rep,vertices,faces,values,*,rings=12,sectors=96,supersample=2):
    """Antialiased probabilities on equal-solid-angle cap cells, tip to opening.

    Fit points are projected to their nearest source triangle; barycentric
    interpolation composes with the exported repaired/smoothed source map.
    Four subpixels per cell reduce aliasing of cell-territory boundaries.
    """
    import igl
    u=(np.arange(rings*supersample)+.5)/(rings*supersample)
    phi=(np.arange(sectors*supersample)+.5)*2*np.pi/(sectors*supersample)
    q=np.column_stack([np.repeat(np.arccos(1-u),len(phi)),np.tile(phi,len(u))])
    points=reconstruct_radial(rep,q)
    d2,ids,closest=igl.point_mesh_squared_distance(points,np.asarray(vertices),np.asarray(faces))
    tri=np.asarray(vertices)[np.asarray(faces)[ids]]
    bary=igl.barycentric_coordinates(closest,tri[:,0],tri[:,1],tri[:,2])
    if not np.isfinite(bary).all() or (bary< -1e-6).any():raise ValueError('Invalid closest-point barycentrics')
    bary=np.maximum(bary,0);bary/=bary.sum(1,keepdims=True)
    samples=np.einsum('ni,nic->nc',bary,values[np.asarray(faces)[ids]])
    field=samples.reshape(rings,supersample,sectors,supersample,len(LINEAGES)).mean((1,3))
    if not np.allclose(field.sum(-1),1,atol=1e-6) or not np.isfinite(field).all():raise ValueError('Invalid lineage simplex')
    return field.astype('f4'),dict(projection_rms_relative=float(np.sqrt(np.maximum(d2,0).mean())/rep.frame.scale),
        projection_max_relative=float(np.sqrt(np.maximum(d2,0).max())/rep.frame.scale))


def export_lineage_fields(radial_dataset,output,*,rings=12,sectors=96,supersample=2,limit=None):
    dataset,output=Path(radial_dataset).resolve(),Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    source=pd.read_csv(dataset/'manifest.csv',dtype={'dataset':str})
    table=source[source.status.eq('ok')&source.training_eligible.eq(True)&source.variant.eq('baseline')].copy()
    conditions=pd.read_csv(dataset.parent/'conditions_v1/conditions.csv',dtype={'dataset':str})
    table=table.merge(conditions[['sample_id','graph_path','graph_sha256','source_mesh_path']],on='sample_id',validate='one_to_one')
    if limit:table=table.head(limit)
    table=table.sort_values('sample_id').reset_index(drop=True)
    fields=np.lib.format.open_memmap(output/'fields.npy',mode='w+',dtype='f4',shape=(len(table),rings,sectors,len(LINEAGES)))
    rows=[];graph_cache=None;parent_values=None;verified=set();data_root=dataset.parents[2]
    for i,row in table.iterrows():
        graph_path=Path(row.graph_path)
        if graph_cache!=str(graph_path):
            if _sha(graph_path)!=row.graph_sha256:raise ValueError('Graph changed since condition export')
            graph=load_cell_graph(graph_path);nodes=list(graph.nodes)
            labels,_=assign_lineages(np.array([graph.nodes[n]['markers_bin'] for n in nodes]),graph.graph['marker_names'])
            owner_path=Path(graph.graph['vertex_owner_path']).resolve()
            with np.load(owner_path,allow_pickle=False) as z:owners=z['vertex_owner'].copy()
            parent_values,_=owner_probabilities(owners,[graph.nodes[n]['cell_index'] for n in nodes],labels)
            owner_sha=_sha(owner_path);graph_cache=str(graph_path)
        radial=dataset/row.path;source=radial_source_path(radial)
        with np.load(source,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata_json'].item()))['metadata'];v=z['source_vertices'];f=z['source_faces']
            if row.source_mesh_path not in verified:
                verify_condition_mesh(meta,graph.graph['mesh_path'],data_root);verified.add(row.source_mesh_path)
            t=csr_matrix((z['parent_interpolation_data'],z['parent_interpolation_indices'],z['parent_interpolation_indptr']),shape=tuple(z['parent_interpolation_shape']))
            if t.shape[1]!=len(parent_values):raise ValueError('Ownership/interpolation vertex mismatch')
            pv,audit=transfer_probabilities(parent_values,t,v)
            rep=load_radial_representation(radial)
            fields[i],sampling=sample_radial_field(rep,v,f,pv,rings=rings,sectors=sectors,supersample=supersample)
        rows.append(dict(index=i,sample_id=row.sample_id,family_id=row.family_id,organoid_id=row.organoid_id,
            radial_path=str(radial),radial_sha256=_sha(radial),source_sha256=_sha(source),graph_path=str(graph_path),graph_sha256=row.graph_sha256,
            owner_path=str(owner_path),owner_sha256=owner_sha,**audit,**sampling))
        if i%100==0:print(f'Lineage fields {i+1}/{len(table)}',flush=True)
    fields.flush();pd.DataFrame(rows).to_csv(output/'samples.csv',index=False)
    settings=dict(schema='organograph_radial_lineage_fields_v1',radial_dataset=str(dataset),rings=rings,sectors=sectors,
        supersample=supersample,lineages=list(LINEAGES),n_families=len(table),fields_sha256=_sha(output/'fields.npy'),
        samples_sha256=_sha(output/'samples.csv'),chart='baseline native radial; u=1-cos(theta); phi cell centers; no training alignment',
        field='All observed graph Voronoi territories on the source patch; ordered exclusive harmonized lineages',
        holes='Renormalize observed barycentric mass; nearest valid patch vertex only where no observed mass exists',
        family_policy='Baseline biological surface field frozen across technical boundary cuts; global count fractions retain HKS nucleus membership',
        sources='Vertex-preserving repaired meshes and barycentric maps of smoothed cap patches')
    (output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    return settings
