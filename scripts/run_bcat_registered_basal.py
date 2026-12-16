"""Notebook 29. Recompute all nucleus-dependent basal stages in a separate cache."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import run_bcat_joint_fit as fit
import run_bcat_nucleus_paths as paths
import run_bcat_review as review
import run_bcat_crowding as crowded
from organograph.mesh.OrganoidMesh import OrganoidMesh
from organograph.mesh.transform import apply_transform_to_points
from organograph.projection import project, nucleus_registration as reg
from organograph.segmentation import joint_evidence as je, joint_fit as joint, joint_splits

OUT = fit.EXPORTS/'bcat_registration'
# Trial for the three supplied TIFF crops only. Library and command defaults are OFF.
TRIAL = reg.Registration((-2.18, -2.18, 0.))


def reference(name):
    return json.loads((fit.OUT/'20_manifest.json').read_text())['records'][name]


def project_source(data, mesh, normals, registration):
    """Use the original graph mesh, normalization and duplicate resolution of notebook 03."""
    with np.load(data['files']['nuclei']) as src:
        meta = json.loads(str(src['metadata_json']))
        rows = {k:src[k] for k in ('source_row','cell_id','original_to_bcat_vertex')}
        raw = src['nuclei_xyz']
        old = src['projected_vertex_ids']
    cfg = meta['config']
    mapping = rows['original_to_bcat_vertex']
    graph = OrganoidMesh(meta['source_mesh']['path'])
    np.testing.assert_array_equal(mesh.v[mapping], graph.v)
    xyz = registration.apply(raw)
    scale = cfg['normalization_scale']
    graph.normalize_inplace(scale=scale)
    norm = apply_transform_to_points(xyz, graph.coord_transform)
    state = np.random.get_state()
    try:
        np.random.seed(cfg['duplicate_random_seed'])
        original, _ = project.project_nuclei_to_mesh(norm, graph, cfg['resolve_duplicates'],
                            max_dist=cfg['max_projection_distance_um']/scale)
    finally:
        np.random.set_state(state)
    valid = original >= 0
    ids = np.where(valid, mapping[original], -1)
    if not registration.enabled:
        np.testing.assert_array_equal(ids, old)
    points = np.where(valid[:,None], mesh.v[ids], np.nan)
    depth = np.full(len(ids), np.nan)
    tree = cKDTree(mesh.v)
    for i in np.flatnonzero(valid):
        n = normals[tree.query_ball_point(points[i], 3.)].mean(axis=0)
        depth[i] = (points[i]-xyz[i]) @ (n/np.linalg.norm(n))
    rows.update(projected_xyz=points, projected_vertex_ids=ids, nuclei_xyz=xyz, measured_xyz=raw,
                projection_distance_um=np.linalg.norm(points-xyz, axis=1), original_valid=old>=0)
    return rows, depth


def track(name, registration, folder):
    data, info = paths.source_data(name)
    volume = paths.study.inputs(name)
    deep = paths.deep_flow(name, volume)
    mesh, normals, model = paths.baseline.geometry(data)
    np.testing.assert_array_equal(mesh.v, volume['mesh'].v)
    nuclei, depth = project_source(data, mesh, normals, registration)
    p = paths.paths.PathParameters(**fit.manifest('bcat_nucleus_paths')['records'][name]['parameters'])
    ids = nuclei['projected_vertex_ids']
    target = np.where(ids>=0, model['start'][ids]+data['settings']['layer_um']/2, np.nan)
    residual = np.sqrt(np.maximum(0., nuclei['projection_distance_um']**2-depth**2))
    with np.load(info['observations']) as obs:
        engine = paths.motion.SurfaceMotion(paths.SurfaceGraph(mesh), normals, obs['observations'],
                  obs['centers'], paths.motion.MotionParameters(**info['parameters']))
        affine = engine.project(nuclei['projected_xyz'], depth, target, residual, affine=True, layered=True)
        del engine
        initial = paths.extend_motion(data, info, volume, deep, nuclei, depth, obs, affine)
        results, traces = paths.refine_paths(volume, nuclei, depth, obs, p, initial)
        table, _ = paths.baseline.evaluate(data, mesh, model, obs, results, nuclei, depth)
    table.to_csv(folder/'tracks.csv', index=False)
    np.savez_compressed(folder/'tracks.npz', **traces)
    np.savez_compressed(folder/'source.npz', **nuclei)
    return volume, nuclei, table, traces, p


def run(name, registration=reg.Registration()):
    base = reference(name)
    data, motion = paths.source_data(name)
    files = [base['initial'],base['partition'],motion['observations'],data['files']['nuclei'],
             __file__, reg.__file__, paths.__file__, fit.__file__, je.__file__, joint.__file__,
             paths.motion.__file__, paths.paths.__file__, joint_splits.__file__, project.__file__]
    profile = registration.metadata()
    key = dict(registration=profile, hashes=fit.fingerprint(files),
               baseline=base['folder'], cutoff_um=20.)
    folder = OUT/name/fit.digest(key)
    folder.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    def log(*args):
        print(name, round(time.monotonic()-t,1), *args, flush=True)
    log(registration.label, '· basal primary cutoff 20 µm ·', folder)
    checkpoint = folder/'result.json'
    if not checkpoint.exists():
        (folder/'settings.json').write_text(json.dumps(key,indent=2))
        evidence = folder/'evidence.npz'
        if not evidence.exists():
            volume, nuclei, table, traces, p = track(name, registration, folder)
            log('nuclear tracking completed')
            net = fit.restore(base['initial'], base['partition'], volume['mesh'])
            ep = je.EvidenceParameters(**base['evidence_parameters'])
            rows, alt = je.nucleus_table(net.geometry.surface, table, nuclei, ep)
            rows[['measured_x','measured_y','measured_z']] = nuclei['measured_xyz']
            rows['original_valid'] = nuclei['original_valid']
            rows['registration'] = registration.label
            cloud = je.candidate_cloud(net, rows, alt, traces, volume, p, ep)
            rows.to_csv(evidence.with_suffix('.csv'), index=False)
            np.savez_compressed(evidence, cloud=cloud)
            del volume, alt, table, nuclei, traces, net
        net = fit.restore(base['initial'], base['partition'], fit.inputs(name)['mesh'])
        with np.load(evidence) as z:
            ev = je.Evidence(pd.read_csv(evidence.with_suffix('.csv'),float_precision='round_trip'),z['cloud'])
        log('refitting from fixed Bcat polygons')
        joint.validate_geometry(net)
        fit.optimize(name, net, ev, motion['observations'], folder, joint.JointParameters(**base['parameters']),
                     joint_splits.SplitParameters(**base['split_parameters']), log)
        info = {k:base[k] for k in ('name','initial','partition','parameters','source_csv','source_csv_sha256')}
        info.update(folder=str(folder), evidence=str(evidence), registration=profile)
        checkpoint.write_text(json.dumps(info,indent=2))
    info = json.loads(checkpoint.read_text())
    out = review.run_one(crowded.run_one(info, crowded.crowding.CrowdingParameters(**base['crowding_parameters'])))
    (folder/'stage20.json').write_text(json.dumps(out,indent=2))
    log('completed basal assignment')
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('organoid')
    parser.add_argument('--offset-xyz-um', type=float, nargs=3, help='Add X Y Z in µm to raw nuclei. Default OFF')
    args = parser.parse_args()
    run(args.organoid, reg.Registration(args.offset_xyz_um))
