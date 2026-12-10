"""Refit and audit bounded opening refinements without replacing baseline exports."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import numpy as np
import pandas as pd
from organograph.crypt_morphology.patches import extract_patch, surface_moments, triangle_areas
from organograph.crypt_morphology.radial_representation import fit_radial_representation
from organograph.crypt_morphology.radial_metrics import reconstruction_metrics, _curve_samples, _curve_distance
from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics
from organograph.crypt_morphology.tilts import opening_frame
from .data import load_organoid, sha256
from .refinement import iter_boundary_refinements
from .villus import fit_villus
from .assembly import reconstruct_organoid, save_organoid
from .study import default_output, surface_error, seam_angles


def default_refinement_output():
    return default_output().parent/'villus_boundary_refinement_v1'


def default_length_refinement_output():
    return default_output().parent/'villus_boundary_length20_v1'


def refit_refinement(loaded, candidate, *, degree=16, regularization=1e-5):
    """Refit changed crypts; require crypt fidelity and two-resolution assembly QC."""
    crypts = list(loaded['crypts']); measurements = []
    for i, (part, old, variant) in enumerate(zip(candidate['parts'][1:], loaded['patches'], candidate['variants'])):
        patch = extract_patch(part['vertices'], part['faces'])
        if variant:
            crypts[i] = fit_radial_representation(patch, degree=degree, opening_order=8)
            quality = reconstruction_metrics(crypts[i], patch, n_rings=24, n_sectors=96)
            if (quality['geometry_warning'] or quality['symmetric_surface_rms_relative'] > .016
                    or quality['rim_rms_relative'] > .05):
                quality = reconstruction_metrics(crypts[i], patch, n_rings=48, n_sectors=192)
            if (quality['geometry_warning'] or quality['symmetric_surface_rms_relative'] > .02
                    or quality['rim_rms_relative'] > .05):
                raise ValueError(f'Crypt {i} refit fails existing radial-export QC: {quality}')
        else:
            if patch.vertices.shape != old.vertices.shape or not np.allclose(patch.vertices, old.vertices, atol=1e-8, rtol=0):
                raise ValueError('Unchanged crypt no longer matches baseline')
            quality = {}
        old_rim, rim = old.vertices[old.boundary], patch.vertices[patch.boundary]
        radius = surface_moments(old.vertices, old.faces)[2]
        distance = np.r_[_curve_distance(_curve_samples(old_rim), rim), _curve_distance(_curve_samples(rim), old_rim)]/radius
        normal_a, normal_b = opening_frame(old).normal, opening_frame(patch).normal
        measurements.append(dict(crypt_index=int(loaded['rows'].iloc[i].crypt_index), changed=bool(variant), **variant,
            rim_movement_rms_relative=float(np.sqrt(np.mean(distance**2))), rim_movement_max_relative=float(distance.max()),
            measured_plane_angle_degrees=float(np.rad2deg(np.arccos(np.clip(normal_a@normal_b, -1, 1)))),
            source_area_relative_change=float(triangle_areas(patch.vertices, patch.faces).sum()/triangle_areas(old.vertices, old.faces).sum()-1),
            **{f'crypt_fit_{key}':value for key,value in quality.items()}))
        if 'lengths' in candidate:
            measurements[-1].update(candidate['lengths'][i])
    body = candidate['parts'][0]
    villus = fit_villus(body['vertices'], body['faces'], degree=degree, regularization=regularization,
                        origin=candidate['origin'], check_overlaps=False)
    villus.diagnostics.update(candidate['origin_info'])
    radius = surface_moments(loaded['vertices'], loaded['faces'])[2]
    checks = []
    for rings, sectors, points in [(24,96,2048), (48,192,8192)]:
        mesh = reconstruct_organoid(villus, crypts, n_rings=rings, n_sectors=sectors, n_points=points)
        quality = mesh_quality_metrics(mesh['vertices'], mesh['faces'], radius=radius)
        error = surface_error(loaded['vertices'], loaded['faces'], mesh['vertices'], mesh['faces'], radius)
        checks.append(dict(n_rings=rings, n_sectors=sectors, n_points=points,
            **quality, **{f'whole_{key}':value for key,value in error.items()},
            **seam_angles(mesh['vertices'], mesh['faces'], mesh['component']),
            rim_adjustment_max_relative=max(x['rim_adjustment_max_relative'] for x in mesh['attachments']),
            collar_movement_max_relative=max(x['collar_movement_max_relative'] for x in mesh['attachments'])))
        if quality['geometry_warning'] or error['symmetric_rms_relative'] > .02:
            raise ValueError(f'Joined-mesh QC failed at {rings} rings: {checks[-1]}')
    return villus, crypts, measurements, checks, mesh


def refine_organoid(arguments):
    export, records, baseline, output, options = arguments
    started = time.monotonic(); name = baseline['organoid_id']; trials = []; local_trials = []
    result = dict(organoid_id=name, split=baseline['split'], dataset=baseline['dataset'],
                  n_crypts=len(records), baseline_error=baseline['error'], status='unresolved')
    directory = Path(output)/'cases'/name; directory.mkdir(parents=True, exist_ok=True)
    try:
        loaded = load_organoid(export, pd.DataFrame(records))
        config = json.loads((Path(export)/'settings.json').read_text())['config']
        baseline_body_area = float(triangle_areas(loaded['vertices'], loaded['faces']).sum()-sum(
            triangle_areas(p.vertices, p.faces).sum() for p in loaded['patches']))
        search = iter_boundary_refinements
        search_options = dict(options)
        if 'max_length_increase' in options:
            from .length_refinement import iter_length_refinements
            search = iter_length_refinements
            search_options.update(local_trials=local_trials, baseline_patches=loaded['patches'])
        for candidate in search(loaded['vertices'], loaded['faces'], loaded['memberships'],
                config, trials=trials, **search_options):
            try:
                villus, crypts, measurements, checks, mesh = refit_refinement(loaded, candidate)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                candidate['trial'].update(status='rejected_after_refit', stage='refit_or_assembly', error=str(error))
                continue
            candidate['trial'].update(status='accepted', stage='complete')
            metadata = dict(organoid_id=name, sources=loaded['fingerprints'], variants=candidate['variants'],
                baseline_error=baseline['error'], baseline_audit=baseline['_audit_path'],
                parent_geometry_sha256=loaded['metadata'][0]['mesh_geometry_sha256'],
                boundary_refinement='bounded_outward_or_geometric_tilt_v1',
                conditions='original baseline memberships/compositions retained; no condition re-export',
                sampling=dict(n_points=8192, n_rings=48, n_sectors=192))
            if 'lengths' in candidate:
                metadata.update(boundary_refinement='measured_depth_bounded_outward_and_tilt_v1',
                    max_length_increase=options['max_length_increase'],
                    length_definition='opening-centroid projected depth; both current and original opening normals',
                    lengths=candidate['lengths'], cut_configs=candidate['cut_configs'])
            save_organoid(directory/'representation.npz', villus, crypts, metadata=metadata)
            arrays = dict(partition_vertices=candidate['partition']['vertices'], partition_faces=candidate['partition']['faces'],
                partition_component=candidate['partition']['component'], decoded_vertices=mesh['vertices'],
                decoded_faces=mesh['faces'], decoded_component=mesh['component'])
            for i, (old, part) in enumerate(zip(loaded['patches'], candidate['parts'][1:])):
                arrays[f'baseline_rim_{i}'] = old.vertices[old.boundary]
                arrays[f'refined_rim_{i}'] = part['vertices'][part['boundary']]
            np.savez_compressed(directory/'review.npz', **arrays)
            body = candidate['parts'][0]
            result.update(status='rescued' if any(candidate['variants']) else 'unchanged',
                changed_crypts=sum(bool(v) for v in candidate['variants']), variants_json=json.dumps(candidate['variants']),
                partition_area_relative_error=candidate['partition']['area_relative_error'],
                body_area_relative_change=float(triangle_areas(body['vertices'], body['faces']).sum()/baseline_body_area-1),
                boundary_rms_max_relative=max(x['rim_movement_rms_relative'] for x in measurements),
                boundary_max_relative=max(x['rim_movement_max_relative'] for x in measurements),
                max_measured_tilt_degrees=max(x['measured_plane_angle_degrees'] for x in measurements),
                representation_path=str((directory/'representation.npz').relative_to(output)),
                review_path=str((directory/'review.npz').relative_to(output)),
                **candidate['origin_info'], **checks[-1])
            if 'lengths' in candidate:
                result['max_length_increase'] = max(x['guarded_length_increase'] for x in candidate['lengths'])
            (directory/'crypt_changes.json').write_text(json.dumps(measurements, indent=2)+'\n')
            (directory/'resolution_checks.json').write_text(json.dumps(checks, indent=2)+'\n')
            break
        if result['status'] == 'unresolved':
            result['error'] = 'No accepted refinement within the bounded candidate search'
            result['last_error'] = trials[-1].get('error', '') if trials else 'No candidates evaluated'
    except (ValueError, RuntimeError, OSError) as error:
        result['error'] = str(error)
    result.update(n_trials=len(trials), seconds=time.monotonic()-started)
    (directory/'trials.json').write_text(json.dumps(trials, indent=2)+'\n')
    if local_trials:
        (directory/'local_trials.json').write_text(json.dumps(local_trials, indent=2)+'\n')
    (directory/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run_refinement(output=None, *, baseline_output=None, workers=4, organoid_ids=None, max_trials=180,
                   max_length_increase=None, previous_output=None):
    default = default_refinement_output if max_length_increase is None else default_length_refinement_output
    output = Path(output or default()); output.mkdir(parents=True, exist_ok=True)
    baseline_output = Path(baseline_output or default_output())
    baseline_settings = json.loads((baseline_output/'settings.json').read_text()); export = Path(baseline_settings['export'])
    audit = pd.read_csv(baseline_output/'audit_metrics.csv', dtype={'dataset':str})
    selected = audit[audit.status.eq('failed')].sort_values('organoid_id')
    if max_length_increase is not None:
        previous_output = Path(previous_output or default_refinement_output())
        previous = pd.read_csv(previous_output/'metrics.csv')
        selected = selected[selected.organoid_id.isin(previous.loc[previous.status.eq('unresolved'), 'organoid_id'])]
    if organoid_ids is not None: selected = selected[selected.organoid_id.isin(organoid_ids)]
    if selected.empty: raise ValueError('No failed organoids selected')
    radial = pd.read_csv(export/'radial_v1/manifest.csv', dtype={'dataset':str}).query("variant=='baseline'")
    options = dict(max_trials=max_trials)
    source_files = [baseline_output/'audit_metrics.csv', baseline_output/'settings.json',
                    export/'settings.json', export/'radial_v1/manifest.csv']
    if max_length_increase is not None:
        options['max_length_increase'] = max_length_increase
        source_files.extend([previous_output/'metrics.csv', previous_output/'settings.json'])
    core = Path(__file__).parent
    code_files = [*core.glob('*.py'), *[core.parent/'crypt_morphology'/name for name in
        ['boundaries.py', 'smoothing.py', 'tilts.py', 'radial_representation.py', 'radial_metrics.py', 'mesh_quality.py']]]
    settings = dict(baseline_output=str(baseline_output.resolve()), export=str(export.resolve()), search=options,
        degree=16, villus_regularization=1e-5, crypt_regularization=1e-8, opening_order=8,
        offsets=[.025,.05,.10,.15,.20,.25], angles=[5,10,15], directions=list(range(0,360,45)),
        selection='Previously failed cases; same geometry-only rules in both splits; no learned-model tuning',
        source_sha256={str(p):sha256(p) for p in source_files}, code_sha256={str(p):sha256(p) for p in code_files},
        crypt_qc='existing radial-export thresholds: surface RMS <= .02, rim RMS <= .05',
        assembly_qc='closed sphere; no detected intersections/collapse at 24/96 and 48/192; surface RMS <= .02',
        baseline_unchanged=True, conditions_reexported=False)
    if max_length_increase is not None:
        from .length_refinement import OUTWARD_STEPS
        settings.update(previous_output=str(previous_output.resolve()),
            offsets=list(OUTWARD_STEPS), offset_units='original smoothed crypt projected depth',
            combined_tilt_offsets=[.10,.20,.30],
            length_rule='Both current-normal and original-normal projected depths <= (1+allowance)*original smoothed depth',
            selection='Only unresolved cases from previous refinement; same geometry rules in both splits')
    path = output/'settings.json'
    if path.exists() and json.loads(path.read_text()) != settings: raise ValueError('Configuration/code changed; use a new output')
    path.write_text(json.dumps(settings, indent=2)+'\n')
    selected.to_csv(output/'selection.csv', index=False)
    results=[]; jobs=[]
    for row in selected.to_dict('records'):
        row['_audit_path'] = str((baseline_output/'audit_metrics.csv').resolve())
        previous = output/'cases'/row['organoid_id']/'result.json'
        if previous.exists(): results.append(json.loads(previous.read_text())); continue
        jobs.append((str(export), radial[radial.organoid_id.eq(row['organoid_id'])].to_dict('records'), row, str(output), options))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(refine_organoid, job) for job in jobs]
        for future in as_completed(futures):
            result=future.result(); results.append(result)
            pd.DataFrame(results).sort_values('organoid_id').to_csv(output/'metrics.csv', index=False)
            print(len(results), '/', len(selected), result['organoid_id'], result['status'], result['n_trials'],
                  'trials;', round(result['seconds'],1), 's', flush=True)
    frame=pd.DataFrame(results).sort_values('organoid_id'); frame.to_csv(output/'metrics.csv', index=False)
    (output/'complete.json').write_text(json.dumps(dict(state='complete',n_organoids=len(selected),
        counts=frame.status.value_counts().to_dict(),last_invocation_seconds=time.monotonic()-start), indent=2)+'\n')
    return frame
