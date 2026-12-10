"""Reproducible representation audit; no learned models and no validation tuning."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import numpy as np
import pandas as pd
import igl
from organograph.crypt_morphology.patches import surface_moments, triangle_areas
from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics
from organograph.crypt_morphology.radial_metrics import _curve_distance
from .data import default_export, audit_cohort, load_organoid, sha256
from .partition import partition_membrane
from .villus import choose_origin, fit_villus, reconstruct_villus, fibonacci_sphere
from .assembly import reconstruct_organoid, save_organoid, load_organoid_representation, observed_direction_mask


def default_output():
    return Path(__file__).resolve().parents[3]/'exports/organoid_morphology/villus_roundtrip_v1'


def surface_error(reference_vertices, reference_faces, vertices, faces, radius):
    """Bidirectional area-weighted triangle-centroid distances in physical space."""
    a,b=np.asarray(reference_vertices),np.asarray(vertices);fa,fb=np.asarray(reference_faces),np.asarray(faces)
    wa,wb=triangle_areas(a,fa),triangle_areas(b,fb);wa/=wa.sum();wb/=wb.sum()
    da=np.sqrt(np.maximum(igl.point_mesh_squared_distance(a[fa].mean(1),b,fb)[0],0))/radius
    db=np.sqrt(np.maximum(igl.point_mesh_squared_distance(b[fb].mean(1),a,fa)[0],0))/radius
    order=np.argsort(da)
    return dict(source_rms_relative=float(np.sqrt(wa@da**2)), decoded_rms_relative=float(np.sqrt(wb@db**2)),
        symmetric_rms_relative=float(np.sqrt((wa@da**2+wb@db**2)/2)),
        source_p95_relative=float(np.interp(.95,np.cumsum(wa[order]),da[order])))


def seam_angles(vertices, faces, component):
    directed=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,inverse,counts=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    if not (counts==2).all():return dict(seam_angle_median=np.nan,seam_angle_p95=np.nan)
    face_ids=np.tile(np.arange(len(faces)),3)[np.argsort(inverse,kind='stable')].reshape(-1,2)
    pairs=face_ids[component[face_ids[:,0]]!=component[face_ids[:,1]]]
    if not len(pairs):return dict(seam_angle_median=0.,seam_angle_p95=0.)
    tri=vertices[faces];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    angle=np.rad2deg(np.arccos(np.clip(np.sum(n[pairs[:,0]]*n[pairs[:,1]],axis=1),-1,1)))
    return dict(seam_angle_median=float(np.median(angle)),seam_angle_p95=float(np.quantile(angle,.95)))


def _angles(loops, origin):
    centers=[]
    for v in loops:
        b=np.roll(v,-1,axis=0);w=np.linalg.norm(b-v,axis=1)
        centers.append(np.sum(w[:,None]*(v+b)/2,axis=0)/w.sum())
    directions=np.asarray(centers)-origin;directions/=np.linalg.norm(directions,axis=1)[:,None]
    matrix=np.rad2deg(np.arccos(np.clip(directions@directions.T,-1,1)))
    return matrix[np.triu_indices(len(loops),1)]


def evaluate_organoid(arguments):
    export, records, output, degrees, regularizations, save_examples, n_points, n_rings, n_sectors = arguments
    start=time.monotonic();rows=pd.DataFrame(records);name=rows.organoid_id.iloc[0]
    common=dict(organoid_id=name,dataset=rows.dataset.iloc[0],timepoint=rows.timepoint.iloc[0],n_crypts=len(rows))
    results=[];stage='load'
    try:
        loaded=load_organoid(export,rows);config=json.loads((Path(export)/'settings.json').read_text())['config']
        stage='partition'
        parts,partition=partition_membrane(loaded['vertices'],loaded['faces'],loaded['memberships'],config)
        for part,patch in zip(parts[1:],loaded['patches']):
            if part['vertices'].shape!=patch.vertices.shape or not np.allclose(part['vertices'],patch.vertices,atol=1e-8,rtol=0):
                raise ValueError('Replayed smooth cut differs from stored source crypt')
            if not np.array_equal(part['faces'],patch.faces):raise ValueError('Replayed cut topology differs')
        body=parts[0];common['partition_area_relative_error']=partition['area_relative_error']
        common.update({f'partition_{k}':v for k,v in partition['topology'].items()})
        source_radius=surface_moments(loaded['vertices'],loaded['faces'])[2]
        stage='origin';origin,origin_info=choose_origin(body['vertices'],body['faces'])
        common.update(origin_info);common['partition_origin_seconds']=time.monotonic()-start
        body_radius=origin_info['source_rms_radius']
        targets=body['vertices'][body['faces']].mean(axis=1);area=triangle_areas(body['vertices'],body['faces']);weights=area/area.sum()
        source_rims=[p['vertices'][p['boundary']] for p in parts[1:]]
        source_angles=_angles(source_rims,origin)
        for degree in degrees:
            for regularization in regularizations:
                row=dict(common,degree=degree,regularization=regularization);tick=time.monotonic();stage='fit'
                try:
                    rep=fit_villus(body['vertices'],body['faces'],degree=degree,regularization=regularization,origin=origin,check_overlaps=False)
                    rep.diagnostics.update(origin_info)
                    predicted=reconstruct_villus(rep,targets-origin)
                    row.update(fit_seconds=time.monotonic()-tick,
                        observed_radial_rms_relative=float(np.sqrt(weights@np.sum((predicted-targets)**2,axis=1))/body_radius),
                        fit_log_radius_rms=rep.diagnostics['observed_log_radius_rms'],condition=rep.diagnostics['regularized_condition'])
                    stage='assembly';assembled=reconstruct_organoid(rep,loaded['crypts'],n_points=n_points,n_rings=n_rings,n_sectors=n_sectors)
                    row.update({f'body_{k}':v for k,v in surface_error(body['vertices'],body['faces'],assembled['body_vertices'],assembled['body_faces'],body_radius).items()})
                    row.update({f'whole_{k}':v for k,v in surface_error(loaded['vertices'],loaded['faces'],assembled['vertices'],assembled['faces'],source_radius).items()})
                    row.update(mesh_quality_metrics(assembled['vertices'],assembled['faces'],radius=source_radius))
                    row.update(seam_angles(assembled['vertices'],assembled['faces'],assembled['component']))
                    row.update({f'source_{k}':v for k,v in seam_angles(partition['vertices'],partition['faces'],partition['component']).items()})
                    adjustments=assembled['attachments'];row['rim_adjustment_rms_relative']=float(np.sqrt(np.mean([x['rim_adjustment_rms_relative']**2 for x in adjustments])))
                    row['rim_adjustment_max_relative']=float(max(x['rim_adjustment_max_relative'] for x in adjustments))
                    row['collar_movement_max_relative']=float(max(x['collar_movement_max_relative'] for x in adjustments))
                    decoded_rims=[assembled['body_vertices'][i*n_sectors:(i+1)*n_sectors] for i in range(len(rows))]
                    angles=_angles(decoded_rims,origin)
                    row['pairwise_opening_angle_max_error_degrees']=float(np.max(abs(angles-source_angles))) if len(angles) else 0.
                    row['status']='geometry_warning' if row['geometry_warning'] else 'ok';row['error']=''
                    directory=Path(output)/'representations'/name;directory.mkdir(parents=True,exist_ok=True)
                    path=directory/f'degree{degree}_lambda{regularization:g}.npz'
                    save_organoid(path,rep,loaded['crypts'],metadata=dict(organoid_id=name,sources=loaded['fingerprints'],
                        parent_geometry_sha256=loaded['metadata'][0]['mesh_geometry_sha256'],sampling=dict(n_points=n_points,n_rings=n_rings,n_sectors=n_sectors)))
                    row['representation_path']=str(path.relative_to(output))
                    if save_examples:
                        ex=Path(output)/'examples'/name;ex.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(ex/f'degree{degree}_lambda{regularization:g}.npz',
                            source_vertices=partition['vertices'],source_faces=partition['faces'],source_component=partition['component'],
                            decoded_vertices=assembled['vertices'],decoded_faces=assembled['faces'],decoded_component=assembled['component'],
                            body_vertices=body['vertices'],body_faces=body['faces'],origin=origin)
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
                    row.update(status='failed',error=f'{stage}: {error}')
                row['fit_assembly_seconds']=time.monotonic()-tick;results.append(row)
    except (ValueError,RuntimeError,OSError,np.linalg.LinAlgError) as error:
        results=[dict(common,degree=d,regularization=r,status='failed',error=f'{stage}: {error}') for d in degrees for r in regularizations]
    for row in results:row['total_case_seconds']=time.monotonic()-start
    return results


def select_pilot(cohort, *, per_group=2, seed=2026):
    """Training-only stratified selection before inspecting geometry results."""
    candidates=cohort[cohort.eligible&cohort.split.eq('train')]
    return candidates.groupby(['dataset','timepoint','n_crypts'],group_keys=False).sample(frac=1,random_state=seed).groupby(['dataset','timepoint','n_crypts'],sort=True).head(per_group).sort_values('organoid_id')


def run_study(output=None, *, export=None, stage='pilot', workers=4, degree=16, regularization=1e-5):
    output=Path(output or default_output());output.mkdir(parents=True,exist_ok=True);export=Path(export or default_export())
    cohort,radial=audit_cohort(export)
    pilot=select_pilot(cohort)
    settings=dict(export=str(export.resolve()),split='existing organoid train/validation',physical_units=True,
        condition_policy='min10 whole-crypt cells; bottom75 composition',origin_policy='centroid_or_nearest_feasible',
        degree=degree,regularization=regularization,workers=workers,pilot='2 training organoids per dataset/timepoint/crypt-count stratum; seed 2026',
        source_sha256={str(p):sha256(p) for p in [export/'radial_v1/manifest.csv',export/'settings.json',export/'conditions_depth75_v1/conditions.csv',
            export.parents[1]/'skeleton_primitives/manifest.csv',export.parents[2]/'CryptEncoding/artifacts/datasets/physical_repaired_min10_depth75_v1/samples.csv']},
        code_sha256={str(p):sha256(p) for p in [*Path(__file__).parent.glob('*.py'),
            *[Path(__file__).parents[1]/'crypt_morphology'/name for name in ['boundaries.py','smoothing.py','radial_representation.py','mesh_quality.py']]]},
        mesh_sampling=dict(n_points=2048,n_rings=24,n_sectors=96),assembly='host-owned rim; tangent-matched cubic Hermite collar in outer 20% of cap polar coordinate',
        no_training=True,screening='existing skeleton branch flags plus complete HKS/radial/condition records; not manual proof of absence of split crypts')
    path=output/'settings.json'
    if path.exists() and json.loads(path.read_text())!=settings:raise ValueError('Study configuration/source changed; use a new output')
    path.write_text(json.dumps(settings,indent=2)+'\n')
    cohort.to_csv(output/'cohort.csv',index=False);pilot.to_csv(output/'pilot_selection.csv',index=False)
    selected=pilot if stage=='pilot' else cohort[cohort.eligible]
    selected.to_csv(output/f'{stage}_selection.csv',index=False)
    groups={name:g for name,g in radial.groupby('organoid_id')};jobs=[]
    degrees=[8,12,16] if stage=='pilot' else [degree]
    regularizations=[1e-5,1e-4] if stage=='pilot' else [regularization]
    previous=output/f'{stage}_metrics.csv'
    results=pd.read_csv(previous).drop(columns='split').to_dict('records') if previous.exists() else []
    completed={r['organoid_id'] for r in results}
    for r in selected.itertuples():
        if r.organoid_id in completed:continue
        jobs.append((str(export),groups[r.organoid_id].to_dict('records'),str(output),degrees,regularizations,stage=='pilot',2048,24,96))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(evaluate_organoid,job):job[1][0]['organoid_id'] for job in jobs}
        for i,future in enumerate(as_completed(futures),1):
            result=future.result();results.extend(result)
            frame=pd.DataFrame(results).merge(cohort[['organoid_id','split']],on='organoid_id',validate='many_to_one')
            frame.to_csv(output/f'{stage}_metrics.csv',index=False)
            if i%10==0 or i==len(jobs):print(stage,i,'/',len(jobs),'organoids;',round(time.monotonic()-start,1),'s',flush=True)
    frame=pd.DataFrame(results).merge(cohort[['organoid_id','split']],on='organoid_id',validate='many_to_one')
    (output/f'{stage}_complete.json').write_text(json.dumps(dict(state='complete',n_organoids=len(selected),last_invocation_seconds=time.monotonic()-start),indent=2))
    return frame


def boundary_checks(export, records, *, degree=16, regularization=1e-5):
    """Perturb one opening; compare decoded positions on unchanged observed core."""
    loaded=load_organoid(export,pd.DataFrame(records));name=records[0]['organoid_id']
    config=json.loads((Path(export)/'settings.json').read_text())['config']
    parts,_=partition_membrane(loaded['vertices'],loaded['faces'],loaded['memberships'],config)
    body=parts[0];origin,info=choose_origin(body['vertices'],body['faces']);radius=info['source_rms_radius']
    reference=fit_villus(body['vertices'],body['faces'],degree=degree,regularization=regularization,origin=origin,check_overlaps=False)
    targets=body['vertices'][body['faces']].mean(1);area=triangle_areas(body['vertices'],body['faces'])
    rims=[p['vertices'][p['boundary']] for p in parts[1:]]
    distance=np.min([_curve_distance(targets,r) for r in rims],axis=0)
    keep=distance>.15*radius;points=targets[keep];weights=area[keep];weights/=weights.sum()
    if not len(points):raise ValueError('No unchanged core for boundary check')
    baseline=reconstruct_villus(reference,points-origin)
    chosen=int(np.argmax([triangle_areas(p['vertices'],p['faces']).sum() for p in parts[1:]]))
    tests=[(f'offset_{x:+.2f}',dict(offset_fraction=x)) for x in [-.10,-.05,.05,.10]]
    tests += [(f'tilt_5_{direction}',dict(angle_degrees=5.,direction_degrees=direction)) for direction in [0.,90.]]
    rows=[]
    for label,variant in tests:
        common=dict(organoid_id=name,variant=label,perturbed_crypt_index=chosen,n_core_points=len(points))
        try:
            variants=[{} for _ in loaded['crypts']];variants[chosen]=variant
            changed,_=partition_membrane(loaded['vertices'],loaded['faces'],loaded['memberships'],config,variants=variants)
            changed=changed[0]
            source_d2=igl.point_mesh_squared_distance(points,changed['vertices'],changed['faces'])[0]
            if np.sqrt(np.maximum(source_d2,0)).max()/radius>1e-6:raise ValueError('Perturbation reaches the chosen core')
            new_origin,new_info=choose_origin(changed['vertices'],changed['faces'])
            for policy,o in [('consistent_rule',new_origin),('fixed_baseline_origin',origin)]:
                row=dict(common,origin_policy=policy)
                try:
                    rep=fit_villus(changed['vertices'],changed['faces'],degree=degree,regularization=regularization,origin=o)
                    decoded=reconstruct_villus(rep,points-o)
                    row.update(status='ok',error='',core_drift_rms_relative=float(np.sqrt(weights@np.sum((decoded-baseline)**2,axis=1))/radius),
                        core_reconstruction_rms_relative=float(np.sqrt(weights@np.sum((decoded-points)**2,axis=1))/radius),
                        origin_shift_relative=float(np.linalg.norm(o-origin)/radius),source_core_max_mismatch_relative=float(np.sqrt(np.maximum(source_d2,0)).max()/radius))
                except ValueError as error:row.update(status='failed',error=str(error))
                rows.append(row)
        except (ValueError,RuntimeError) as error:rows.append(dict(common,origin_policy='consistent_rule',status='failed',error=str(error)))
    return rows


def synthetic_checks():
    """Known-shape accuracy including hidden regions; mesh-density control."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from .villus import sphere_basis
    rows=[];probes=fibonacci_sphere(4096)
    for name in ['sphere','ellipsoid','lobed']:
        def shape(d):
            if name=='sphere':r=np.full(len(d),2.)
            elif name=='ellipsoid':r=1/np.sqrt(np.sum((d/np.array([2.,1.4,1.]))**2,axis=1))
            else:r=2*np.exp(.12*sphere_basis(d,3)[:,-2])
            return d*r[:,None]
        for n in [1200,4800]:
            directions=fibonacci_sphere(n);faces=ConvexHull(directions).simplices.copy()
            flip=np.einsum('ij,ij->i',np.cross(directions[faces[:,1]]-directions[faces[:,0]],directions[faces[:,2]]-directions[faces[:,0]]),directions[faces].mean(1))<0
            faces[flip]=faces[flip][:,[0,2,1]];vertices=shape(directions)
            # Two missing caps with known analytic underlying surface.
            observed=~((directions[:,2]>.65)|(directions[:,2]<-.65));faces=faces[observed[faces].all(1)]
            mask=abs(probes[:,2])<.6;target=shape(probes)
            for degree in [8,16]:
                start=time.monotonic();rep=fit_villus(vertices,faces,degree=degree,origin=np.zeros(3));pred=reconstruct_villus(rep,probes)
                errors=np.linalg.norm(pred-target,axis=1)/2
                rot=Rotation.from_rotvec([.3,-.4,.2]).as_matrix();shift=np.array([30.,-5.,7.])
                rotated=fit_villus(3*vertices@rot.T+shift,faces,degree=degree,origin=shift)
                equiv=np.linalg.norm(reconstruct_villus(rotated,probes@rot.T)-(3*pred@rot.T+shift),axis=1).max()/6
                rows.append(dict(shape=name,n_vertices=n,degree=degree,observed_rms_relative=float(np.sqrt(np.mean(errors[mask]**2))),
                    hidden_rms_relative=float(np.sqrt(np.mean(errors[~mask]**2))),rigid_scale_equivariance_max_relative=float(equiv),seconds=time.monotonic()-start))
    return pd.DataFrame(rows)


def run_controls(output=None, *, workers=4):
    output=Path(output or default_output());settings=json.loads((output/'settings.json').read_text());export=Path(settings['export'])
    for p,h in settings['code_sha256'].items():
        if sha256(p)!=h:raise ValueError('Study code changed')
    cohort,radial=audit_cohort(export);pilot=pd.read_csv(output/'pilot_metrics.csv')
    pilot=pilot[pilot.degree.eq(settings['degree'])&np.isclose(pilot.regularization,settings['regularization'])&pilot.status.ne('failed')]
    # A mix of preselected training strata and declared training stress cases.
    normal=pilot.groupby('n_crypts').head(1).organoid_id.tolist()
    stress=pilot.nlargest(2,'origin_displacement_relative').organoid_id.tolist()+pilot.nlargest(2,'rim_adjustment_max_relative').organoid_id.tolist()
    validation=cohort[cohort.eligible&cohort.split.eq('validation')].sort_values('organoid_id').groupby('dataset').head(2).organoid_id.tolist()
    selected=list(dict.fromkeys(normal+stress+validation))
    cohort[cohort.organoid_id.isin(selected)].to_csv(output/'controls_selection.csv',index=False)
    jobs=[(export,radial[radial.organoid_id.eq(name)].to_dict('records')) for name in selected]
    boundary=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(boundary_checks,*args,degree=settings['degree'],regularization=settings['regularization']):args[1][0]['organoid_id'] for args in jobs}
        for future in as_completed(futures):
            try:boundary.extend(future.result())
            except (ValueError,RuntimeError) as error:boundary.append(dict(organoid_id=futures[future],status='failed',error=str(error)))
    pd.DataFrame(boundary).merge(cohort[['organoid_id','split']],on='organoid_id',validate='many_to_one').to_csv(output/'boundary_sensitivity.csv',index=False)
    synthetic_checks().to_csv(output/'synthetic_checks.csv',index=False)
    grids=fibonacci_sphere(4096);completion=[];resolution=[]
    for r in pilot.itertuples():
        rep,crypts,_=load_organoid_representation(output/r.representation_path)
        loaded=load_organoid(export,radial[radial.organoid_id.eq(r.organoid_id)])
        loops=[p.vertices[p.boundary]-rep.origin for p in loaded['patches']]
        observed=observed_direction_mask(grids,loops)
        other_path=Path(r.representation_path).with_name(f'degree{settings["degree"]}_lambda0.0001.npz')
        other,_,_=load_organoid_representation(output/other_path)
        drift=np.linalg.norm(reconstruct_villus(rep,grids)-reconstruct_villus(other,grids),axis=1)/r.source_rms_radius
        completion.append(dict(organoid_id=r.organoid_id,observed_solid_angle_fraction=float(observed.mean()),
            observed_regularization_drift_rms_relative=float(np.sqrt(np.mean(drift[observed]**2))),
            hidden_regularization_drift_rms_relative=float(np.sqrt(np.mean(drift[~observed]**2))),
            origin_displacement_relative=r.origin_displacement_relative))
    pd.DataFrame(completion).to_csv(output/'completion_sensitivity.csv',index=False)
    refined_ids=list(dict.fromkeys(pilot.nlargest(3,'seam_angle_p95').organoid_id.tolist()+pilot.nlargest(3,'rim_adjustment_max_relative').organoid_id.tolist()))
    for r in pilot[pilot.organoid_id.isin(refined_ids)].itertuples():
        rep,crypts,_=load_organoid_representation(output/r.representation_path)
        for rings,sectors,points,tangents in [(24,96,2048,False),(24,96,2048,True),(48,192,8192,True)]:
            mesh=reconstruct_organoid(rep,crypts,n_rings=rings,n_sectors=sectors,n_points=points,match_tangents=tangents)
            resolution.append(dict(organoid_id=r.organoid_id,n_rings=rings,n_sectors=sectors,n_points=points,match_tangents=tangents,
                **seam_angles(mesh['vertices'],mesh['faces'],mesh['component']),**mesh_quality_metrics(mesh['vertices'],mesh['faces'])))
    pd.DataFrame(resolution).to_csv(output/'assembly_resolution.csv',index=False)
    (output/'controls_complete.json').write_text(json.dumps(dict(state='complete',boundary_organoids=len(selected),resolution_organoids=len(refined_ids)),indent=2))
