"""Cell-condition sidecars for radial samples, using original mesh vertex IDs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from organograph.graph.io import load_cell_graph
from organograph.graph.lineages import SCHEMA, MARKERS, LINEAGES, EXCLUSIVITY_RULES, assign_lineages, lineage_composition
from .radial_export import radial_source_path


def _sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def projected_membership(projected_vertices, selected_vertices, n_vertices):
    projected = np.asarray(projected_vertices, dtype=np.int64)
    selected = np.unique(np.asarray(selected_vertices, dtype=np.int64))
    if (projected < 0).any() or (projected >= n_vertices).any():
        raise ValueError('Graph projected vertices are outside the source mesh')
    if (selected < 0).any() or (selected >= n_vertices).any():
        raise ValueError('Crypt vertex IDs are outside the source mesh')
    return np.isin(projected, selected)


def verify_condition_mesh(metadata, graph_mesh_path, data_root):
    """Accept repaired connectivity only with a verified unchanged vertex array."""
    expected = (Path(data_root)/metadata['mesh_path_relative_to_data_root']).resolve()
    graph_mesh = Path(graph_mesh_path).resolve()
    if graph_mesh == expected:
        return expected
    repair = metadata.get('mesh_repair', {})
    if not repair.get('vertex_positions_unchanged') or Path(repair.get('source_path', '')).resolve() != graph_mesh:
        raise ValueError('Graph/export mesh path mismatch without a vertex-preserving repair')
    if _sha(graph_mesh) != repair['source_sha256']:
        raise ValueError('Original graph mesh changed after repair')
    from organograph.mesh.OrganoidMesh import OrganoidMesh
    from .mesh_repair_export import geometry_hash
    original, corrected = OrganoidMesh(str(graph_mesh)), OrganoidMesh(str(expected))
    if not np.array_equal(original.v, corrected.v):
        raise ValueError('Mesh repair changed projected cell vertex identities')
    if geometry_hash(corrected.v, corrected.f) != repair['repaired_geometry_sha256']:
        raise ValueError('Corrected graph mesh differs from the repair audit')
    return expected


def export_cell_conditions(radial_dataset, data_root, output, *, marker_field='markers_bin'):
    """Export family conditions plus actual per-cut counts without modifying graphs.

    Family conditions use the original HKS vertex membership stored with each
    cap. Boundary variants inherit these biological conditions. Separate cut_*
    columns describe the original vertices retained after recutting/smoothing;
    interpolated vertices never count as cells. Counts include all graph nodes
    hitting the selected vertices, including multiple cells at one vertex.
    """
    dataset, data_root, output = map(lambda p: Path(p).resolve(), (radial_dataset, data_root, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new condition-output directory; existing results are immutable')
    table = pd.read_csv(dataset/'manifest.csv', dtype={'dataset': str})
    table = table[table.status.eq('ok') & table.training_eligible.eq(True)].copy()
    rows, graph_records = [], []
    verified_meshes = {}
    for index, (_, group) in enumerate(table.groupby('organoid_id', sort=True), 1):
        first = group.iloc[0]
        graph_path = data_root/first.dataset/'graphs_preprocessed'/first.timepoint/(first.label_uid+'.gpickle')
        graph = load_cell_graph(graph_path)
        nodes = list(graph.nodes)
        markers = np.array([graph.nodes[n][marker_field] for n in nodes], dtype=int).reshape(len(nodes), -1) if nodes else np.empty((0, len(graph.graph['marker_names'])), int)
        labels, _ = assign_lineages(markers, graph.graph['marker_names'])
        projected = np.array([graph.nodes[n]['proj_vertex'] for n in nodes], dtype=np.int64)
        graph_records.append(dict(organoid_id=first.organoid_id, path=str(graph_path), sha256=_sha(graph_path),
            marker_names=graph.graph['marker_names'], n_graph_cells=len(nodes),
            marker_postprocess_steps=graph.graph.get('marker_postprocess_steps', [])))
        for family_id, family in group.groupby('family_id', sort=True):
            # selected_source_vertex_ids is the SAME original HKS membership in
            # every variant, so families lacking an accepted radial baseline work too.
            source = radial_source_path(dataset/family.iloc[0].path)
            with np.load(source, allow_pickle=False) as z:
                metadata = json.loads(str(z['metadata_json'].item()))['metadata']
                ids = z['selected_source_vertex_ids']
            mesh_key = (str(graph.graph['mesh_path']), metadata['mesh_path_relative_to_data_root'])
            if mesh_key not in verified_meshes:
                verified_meshes[mesh_key] = verify_condition_mesh(metadata, graph.graph['mesh_path'], data_root)
            expected_mesh = verified_meshes[mesh_key]
            n_vertices = metadata['mesh_n_vertices']
            family_summary = lineage_composition(labels[projected_membership(projected, ids, n_vertices)])
            for record in family.to_dict('records'):
                source = radial_source_path(dataset/record['path'])
                with np.load(source, allow_pickle=False) as z:
                    retained = z['source_vertex_ids']
                    retained = retained[retained >= 0]
                cut_summary = lineage_composition(labels[projected_membership(projected, retained, n_vertices)])
                identity = {key: record[key] for key in ['sample_id','family_id','organoid_id','dataset','timepoint','day','label_uid','crypt_index','variant']}
                rows.append(dict(identity, **family_summary, **{'cut_'+k:v for k,v in cut_summary.items()},
                    graph_path=str(graph_path), graph_sha256=graph_records[-1]['sha256'],
                    graph_mesh_path=str(graph.graph['mesh_path']),
                    source_mesh_path=str(expected_mesh), source_mesh_sha256=metadata['mesh_geometry_sha256'],
                    condition_valid=family_summary['n_cells'] > 0))
        if index % 100 == 0:
            print(f'Cell conditions: {index} organoids, {len(rows)} cuts', flush=True)
    result = pd.DataFrame(rows).sort_values('sample_id')
    if result.sample_id.duplicated().any():
        raise ValueError('Duplicate condition sample IDs')
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/'conditions.csv', index=False)
    config = dict(schema=SCHEMA, radial_dataset=str(dataset), data_root=str(data_root),
        manifest_sha256=_sha(dataset/'manifest.csv'), condition_sha256=_sha(output/'conditions.csv'),
        source_code_sha256=_sha(__file__), marker_field=marker_field, markers=list(MARKERS), lineages=list(LINEAGES),
        harmonization={'KI67':['Cyclin A','Cyclin D','KI67']},
        exclusivity_rules=[dict(marker=k, excluded_by=v) for k,v in EXCLUSIVITY_RULES.items()],
        rule_semantics='Sequential top-to-bottom suppression using already-updated marker values',
        condition_policy='Original HKS family membership, frozen across boundary variants',
        cut_policy='Original parent vertices retained in the recut/smoothed mesh; no interpolated cells',
        mesh_verification='Source path identity, or audited vertex-identical connectivity repair; original-vertex bounds. Graphs lack a historical geometry hash',
        graphs=graph_records)
    (output/'settings.json').write_text(json.dumps(config, indent=2)+'\n')
    summary = dict(samples=len(result), families=result.family_id.nunique(), organoids=result.organoid_id.nunique(),
        empty_families=result.loc[~result.condition_valid,'family_id'].nunique(),
        lineage_categories=list(LINEAGES), marker_field=marker_field)
    (output/'complete.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary
