"""Held-out technical opening perturbations of accepted joint decompositions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,time
import numpy as np
import pandas as pd
from .export import default_joint_export
from .data import load_organoid,sha256
from .partition import prepare_crypt_cut,cut_prepared_crypt,partition_from_cuts
from .villus import fit_villus
from .assembly import load_organoid_representation,save_organoid,reconstruct_organoid
from organograph.crypt_morphology.patches import extract_patch,triangle_areas
from organograph.crypt_morphology.radial_representation import fit_radial_representation
from organograph.crypt_morphology.radial_metrics import reconstruction_metrics
from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics


def perturb_cut(variant,*,offset=0.,tilt=0.,direction=0.):
    """Add an offset or physical tilt-field vector to a recorded original cut.

    Combining slopes preserves the original nonplanar-rim residual; it is not
    a claim that plane-fit angles add on a curved surface.
    """
    old=np.deg2rad(variant.get('direction_degrees',0.));new=np.deg2rad(direction)
    slope=np.tan(np.deg2rad(variant.get('angle_degrees',0.)))*np.array([np.cos(old),np.sin(old)])
    slope+=np.tan(np.deg2rad(tilt))*np.array([np.cos(new),np.sin(new)])
    return dict(offset_fraction=variant.get('offset_fraction',0.)+offset,
        angle_degrees=float(np.rad2deg(np.arctan(np.linalg.norm(slope)))),
        direction_degrees=float(np.rad2deg(np.arctan2(slope[1],slope[0]))))


def _variant_case(job):
    root,source,record,rows,output=job;started=time.monotonic();root=Path(root);output=Path(output)
    loaded=load_organoid(source,pd.DataFrame(rows));v0,crypts,meta=load_organoid_representation(root/record['representation_path']);k=len(crypts)
    config=json.loads((Path(source)/'settings.json').read_text())['config'];source_info=meta['source']
    configs=source_info.get('cut_configs',[config]*k);variants=source_info.get('variants',[{} for _ in range(k)])
    prepared=[prepare_crypt_cut(loaded['vertices'],loaded['faces'],loaded['memberships'],i,configs[i]) for i in range(k)]
    cuts=[cut_prepared_crypt(p,v) for p,v in zip(prepared,variants)]
    changed_index=int(np.argmax([triangle_areas(c[0]['vertices'],c[0]['faces']).sum() for c in cuts]));results=[]
    options=[('offset_minus05',dict(offset=-.05)),('offset_plus05',dict(offset=.05)),('tilt_plus3',dict(tilt=3)),('tilt_minus3',dict(tilt=-3))]
    for name,change in options:
        row=dict(organoid_id=record['organoid_id'],variant=name,changed_slot=changed_index,split='validation',status='failed')
        try:
            var=[dict(v) for v in variants];var[changed_index]=perturb_cut(var[changed_index],**change)
            updated=list(cuts);updated[changed_index]=cut_prepared_crypt(prepared[changed_index],var[changed_index])
            parts,partition=partition_from_cuts(loaded['vertices'],loaded['faces'],updated);body=parts[0]
            v=fit_villus(body['vertices'],body['faces'],degree=v0.degree,regularization=1e-5)
            cs=list(crypts);patch=extract_patch(parts[changed_index+1]['vertices'],parts[changed_index+1]['faces'])
            cs[changed_index]=fit_radial_representation(patch,degree=crypts[changed_index].degree,opening_order=8)
            fit=reconstruction_metrics(cs[changed_index],patch,n_rings=24,n_sectors=96)
            if fit['geometry_warning'] or fit['symmetric_surface_rms_relative']>.02 or fit['rim_rms_relative']>.05:
                raise ValueError('Perturbed crypt exceeds the existing radial-fit fidelity policy')
            directory=output/record['organoid_id']/name;directory.mkdir(parents=True,exist_ok=True)
            save_organoid(directory/'representation.npz',v,cs,metadata=dict(baseline_representation=str(root/record['representation_path']),
                baseline_sha256=record['representation_sha256'],variants=var,conditions='frozen original memberships and fractions',
                phase='apply the frozen training reference independently',origin='unchanged geometric rule recomputed on each cut'))
            np.savez_compressed(directory/'rims.npz',**{f'rim_{i}':p['vertices'][p['boundary']] for i,p in enumerate(parts[1:])})
            row.update(status='ok',representation_path=str((directory/'representation.npz').relative_to(output)),
                rims_path=str((directory/'rims.npz').relative_to(output)),origin_displacement=float(np.linalg.norm(v.origin-v0.origin)),
                partition_area_error=partition['area_relative_error'],crypt_fit_rms=fit['symmetric_surface_rms_relative'])
            try:
                mesh=reconstruct_organoid(v,cs,n_points=1024,n_rings=24,n_sectors=96);quality=mesh_quality_metrics(mesh['vertices'],mesh['faces'])
                row.update(assembly_status='invalid_mesh' if quality['geometry_warning'] else 'ok',intersection_pairs=quality['intersection_pairs'])
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:row.update(assembly_status='failed',assembly_error=str(error))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:row['error']=str(error)
        results.append(row)
    return results,time.monotonic()-started


def export_joint_variants(export=None,output=None,*,workers=4):
    root=Path(export or default_joint_export());output=Path(output or root.parent/'joint_boundary_variants_v1');output.mkdir(parents=True,exist_ok=True)
    source=json.loads((root/'settings.json').read_text())['export'];table=pd.read_csv(root/'samples.csv');crypts=pd.read_csv(root/'crypts.csv')
    validation=table[table.split.eq('validation')];regular=validation[validation.geometry_stage.eq('villus_roundtrip_v1')]
    # Fixed selection made without inspecting learned errors: balance cohorts/K,
    # then include four rescued decompositions as a separate stress subgroup.
    selected=[]
    for key,group in regular.groupby(['dataset','n_crypts']):
        group=group.sort_values('n_organoid_cells');selected.extend(group.iloc[np.unique(np.linspace(0,len(group)-1,min(2,len(group))).astype(int))].index)
    rescued=validation[~validation.geometry_stage.eq('villus_roundtrip_v1')].sort_values('organoid_id');selected+=rescued.index[:4].tolist()
    chosen=table.loc[selected].sort_values('organoid_id')
    signature=dict(source_samples_sha256=sha256(root/'samples.csv'),code_sha256=sha256(__file__),
        selection=chosen.organoid_id.tolist(),offset_fraction=.05,tilt_degrees=3.,frozen_conditions=True,training_use=False)
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text())!=signature:raise ValueError('Changed variant export; use a new directory')
    if (output/'complete.json').exists():return pd.read_csv(output/'metrics.csv')
    (output/'settings.json').write_text(json.dumps(signature,indent=2)+'\n');chosen.to_csv(output/'selection.csv',index=False)
    jobs=[(str(root),source,r,crypts[crypts.organoid_id.eq(r['organoid_id'])].to_dict('records'),str(output)) for r in chosen.to_dict('records')];results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(_variant_case,j) for j in jobs]):
            rows,seconds=future.result();results.extend(rows);pd.DataFrame(results).to_csv(output/'metrics.csv',index=False)
            print('Boundary family',rows[0]['organoid_id'],[r['status'] for r in rows],round(seconds,1),'s',flush=True)
    frame=pd.DataFrame(results);(output/'complete.json').write_text(json.dumps(dict(status='complete',organoids=len(chosen),variants=len(frame),success=int(frame.status.eq('ok').sum())),indent=2)+'\n')
    return frame
