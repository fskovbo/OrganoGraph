"""Native radial-chart cell graphs and identity-aware lineage fields.

No learning alignment is fitted here. All cells use original HKS membership;
the biological condition is frozen on the baseline for every boundary variant.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from organograph.graph.io import load_cell_graph
from organograph.graph.lineages import LINEAGES, assign_lineages
from .conditions import _sha, projected_membership
from .radial_export import radial_source_path
from .radial_representation import load_radial_representation, reconstruct_radial, cap_from_points


def cap_xyz(q):
    q = np.asarray(q)
    theta, phi = q.T
    return np.column_stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


def identity_boundary(owners):
    """Mark both sides of cell interfaces, including same-lineage interfaces.

    Azimuth is periodic; neither the pole nor the open rim is a cell boundary.
    """
    owners = np.asarray(owners)
    b = (owners != np.roll(owners, 1, axis=1)) | (owners != np.roll(owners, -1, axis=1))
    different = owners[1:] != owners[:-1]
    b[1:] |= different; b[:-1] |= different
    return b.astype(float)


def dominant_owners(interpolation, parent_owners):
    """Sum barycentric mass by cell identity before selecting the owner."""
    t = interpolation.tocoo()
    owner = np.asarray(parent_owners)[t.col]
    good = owner >= 0
    row, owner, weight = t.row[good], owner[good], t.data[good]
    result = np.full(t.shape[0], -1, dtype=np.int64)
    if not len(row): return result
    order = np.lexsort((owner, row)); row, owner, weight = row[order], owner[order], weight[order]
    start = np.r_[0, 1 + np.flatnonzero((np.diff(row) != 0) | (np.diff(owner) != 0))]
    mass = np.add.reduceat(weight, start); row, owner = row[start], owner[start]
    # Largest cell mass first within each sample; deterministic ID tie break.
    order = np.lexsort((owner, -mass, row)); row, owner = row[order], owner[order]
    first = np.r_[True, np.diff(row) != 0]; result[row[first]] = owner[first]
    return result


def _export_organoid(task):
    import igl
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    dataset, output, records, rings, sectors, supersample = task
    dataset, output = Path(dataset), Path(output)
    first = records[0]; graph_path = Path(first['graph_path'])
    if _sha(graph_path) != first['graph_sha256']: raise ValueError('Graph changed since condition export')
    g = load_cell_graph(graph_path); nodes = list(g.nodes)
    labels, _ = assign_lineages(np.array([g.nodes[n]['markers_bin'] for n in nodes]), g.graph['marker_names'])
    projected = np.array([g.nodes[n]['proj_vertex'] for n in nodes], int)
    cell_ids = np.array([g.nodes[n]['cell_index'] for n in nodes], int)
    owner_path = Path(g.graph['vertex_owner_path'])
    with np.load(owner_path) as z: parent_owners = z['vertex_owner']
    # Graph coordinates can be normalized. Read physical parent vertices by ID.
    reader = vtk.vtkXMLPolyDataReader(); reader.SetFileName(str(first['source_mesh_path'])); reader.Update()
    parent_v = vtk_to_numpy(reader.GetOutput().GetPoints().GetData()).copy()
    if len(parent_owners) != len(parent_v): raise ValueError('Ownership/parent mesh mismatch')
    owner_sha = _sha(owner_path); parent_sha = _sha(first['source_mesh_path'])
    high_rings, high_sectors = rings*supersample, sectors*supersample
    theta = np.arccos(1-(np.arange(high_rings)+.5)/high_rings)
    phi = (np.arange(high_sectors)+.5)*2*np.pi/high_sectors
    q = np.column_stack([np.repeat(theta, high_sectors), np.tile(phi, high_rings)])
    rows = []
    for r in records:
        radial = dataset/r['path']; source = radial_source_path(radial)
        rep = load_radial_representation(radial)
        with np.load(source) as z:
            selected = z['selected_source_vertex_ids']; v, f = z['source_vertices'], z['source_faces']
            t = csr_matrix((z['parent_interpolation_data'],z['parent_interpolation_indices'],z['parent_interpolation_indptr']),shape=tuple(z['parent_interpolation_shape']))
        if t.shape[1] != len(parent_v): raise ValueError('Parent interpolation mismatch')
        # This checks repaired vertex identities, units, and the smoothing map.
        error = np.linalg.norm(t@parent_v-v,axis=1).max()
        if error > 1e-4*max(rep.frame.scale,1): raise ValueError(f'Parent-coordinate mismatch: {error}')
        member = projected_membership(projected, selected, len(parent_v))
        ids = np.flatnonzero(member); n = len(ids)
        if n != r['n_cells'] or not n: raise ValueError('Graph membership differs from cell conditions')
        node_q, _ = cap_from_points(parent_v[projected[ids]],rep.frame,rep.opening_coefficients)
        node_labels = labels[ids]
        expected = np.array([r['fraction_'+name] for name in LINEAGES])
        if not np.allclose(np.bincount(node_labels,minlength=len(LINEAGES))/n,expected): raise ValueError('Lineage composition mismatch')
        lookup = {nodes[j]: i for i,j in enumerate(ids)}
        edges = np.array([(lookup[a],lookup[b]) for a,b in g.edges if a in lookup and b in lookup],dtype=np.int64).reshape(-1,2)
        points = reconstruct_radial(rep,q)
        d2, faces, closest = igl.point_mesh_squared_distance(points,v,f)
        triangles = v[f[faces]]
        bary = igl.barycentric_coordinates(closest,triangles[:,0],triangles[:,1],triangles[:,2])
        if not np.isfinite(bary).all() or bary.min() < -1e-5: raise ValueError('Invalid field barycentrics')
        bary=np.maximum(bary,0);bary/=bary.sum(1,keepdims=True)
        sample = csr_matrix((bary.ravel(),(np.repeat(np.arange(len(q)),3),f[faces].ravel())),shape=(len(q),len(v)))@t
        owners = dominant_owners(sample,parent_owners)
        cell_lookup = np.full(max(parent_owners.max(initial=-1),cell_ids.max(initial=-1))+1,-1,int)
        cell_lookup[cell_ids[ids]]=np.arange(n)
        local = np.full(len(q),-1,int); known=owners>=0;local[known]=cell_lookup[owners[known]]
        missing = local<0
        # Small territory overhangs outside HKS membership are assigned only to
        # the nearest retained projected cell in the reference cap. Audit them.
        if missing.any():local[missing]=cKDTree(cap_xyz(node_q)).query(cap_xyz(q[missing]))[1]
        owner_grid=local.reshape(high_rings,high_sectors)
        channels=np.eye(len(LINEAGES))[node_labels[owner_grid]]
        channels=np.concatenate([channels,identity_boundary(owner_grid)[...,None]],axis=-1)
        field=channels.reshape(rings,supersample,sectors,supersample,len(LINEAGES)+1).mean((1,3)).astype('f4')
        relative=Path('samples')/(r['family_id']+'.npz');dest=output/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,node_theta_phi=node_q.astype('f4'),node_lineage=node_labels.astype('i4'),
            edges=edges,cell_indices=cell_ids[ids],projected_vertices=projected[ids],field=field,owner_grid=owner_grid.astype('i4'))
        rows.append(dict(sample_id=r['sample_id'],family_id=r['family_id'],organoid_id=r['organoid_id'],path=str(relative),
            n_cells=n,n_edges=len(edges),n_isolated=n-len(np.unique(edges)),
            outside_cap_fraction=float((node_q[:,0]>np.pi/2+1e-6).mean()),max_reference_angle_degrees=float(np.rad2deg(node_q[:,0]).max()),
            field_reassigned_fraction=float(missing.mean()),field_cells_resolved=len(np.unique(owner_grid)),
            projection_rms_relative=float(np.sqrt(np.maximum(d2,0).mean())/rep.frame.scale),
            graph_path=str(graph_path),graph_sha256=first['graph_sha256'],owner_sha256=owner_sha,parent_mesh_sha256=parent_sha,
            radial_sha256=_sha(radial),source_sha256=_sha(source),sha256=_sha(dest)))
    return rows


def export_cell_spatial(radial_dataset,output,*,workers=4,rings=24,sectors=96,supersample=2):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    dataset,output=Path(radial_dataset).resolve(),Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new spatial export directory')
    output.mkdir(parents=True)
    m=pd.read_csv(dataset/'manifest.csv');c=pd.read_csv(dataset.parent/'conditions_v1/conditions.csv')
    m=m[m.status.eq('ok')&m.training_eligible.eq(True)&m.variant.eq('baseline')]
    m=m.merge(c[['sample_id','n_cells','graph_path','graph_sha256','source_mesh_path',*['fraction_'+s for s in LINEAGES]]],on='sample_id',validate='one_to_one')
    m=m[m.n_cells.gt(0)].copy()
    tasks=[(str(dataset),str(output),g.to_dict('records'),rings,sectors,supersample) for _,g in m.groupby('organoid_id',sort=True)]
    records=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        for i,rows in enumerate(pool.map(_export_organoid,tasks)):
            records.extend(rows)
            if i%50==0:print(f'Spatial export: {i+1}/{len(tasks)} organoids; {len(records)} crypts',flush=True)
    pd.DataFrame(records).sort_values('sample_id').to_csv(output/'samples.csv',index=False)
    settings=dict(schema='cell_spatial_v1',radial_dataset=str(dataset),rings=rings,sectors=sectors,supersample=supersample,
        channels=[*LINEAGES,'cell_boundary'],lineages=list(LINEAGES),families=len(records),source_code_sha256=_sha(__file__),
        samples_sha256=_sha(output/'samples.csv'),conditions_sha256=_sha(dataset.parent/'conditions_v1/conditions.csv'),
        chart='Native baseline radial chart; learning project applies frozen baseline phase',
        boundary='Cell-identity interfaces, including between equal lineages; supersampled then averaged',
        membership='Original HKS projected-vertex membership, exact count/composition; all nodes retained',
        outside_nodes='Keep reference angles beyond the fitted opening; no clipping or silent removal',
        field_overhang='Owner outside HKS or unknown: nearest retained cell in reference-cap coordinates; audited',
        graph='Induced subgraph of stored cell adjacency; no physical radius, distances or XYZ inputs')
    (output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n');return settings
