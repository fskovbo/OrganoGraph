"""Notebook 30. Independent registration, one-ring polygon review and validation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import run_bcat_registration as previous
from organograph.projection import nucleus_calibration as calibration, registration_quality
from organograph.segmentation import local_reconstruction as local, reconstruction_validation as validation

OUT = previous.OUT.parent/'bcat_local_review'
NAMES = previous.NAMES
STAGES = ('Before local edits','Reconstructed','Vacancy review')


def register(name, mode='off', offset=None):
    if mode != 'auto' or offset is not None:
        return calibration.calibrate(mode,offset_xyz_um=offset)
    ref = previous.surfaces.basal.reference(name)
    src = Path(ref['review_folder'])/'20_nuclei.csv'
    inputs = previous.lat.files(name)
    tag = previous.lat.key([(str(f),f.stat().st_mtime_ns,f.stat().st_size)
                            for f in (src,inputs['bcat'],inputs['apical'])],
                           calibration,registration_quality)
    file = OUT/name/('calibration_'+tag+'.json')
    if file.exists():
        data = json.loads(file.read_text())
        reg = previous.Registration(data['transform']['offset_xyz_um'])
        if not reg.enabled:
            warnings.warn(f"{name} · automatic registration OFF · {data['reason']}",stacklevel=2)
        return calibration.Calibration('auto',reg,data['reason'],tuple(data['folds']))
    v = previous.two.volume(name)
    xyz = pd.read_csv(src)[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()
    result = calibration.calibrate('auto',bcat=v['image'], measured_xyz=xyz,
                                    spacing_zyx=v['spacing_zyx'],origin_xyz=v['origin_xyz'])
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(result.metadata(),indent=2))
    return result


def _stage(base,folder):
    data = previous.two.load(folder)
    apical = dict(base['apical'],pairs=data.pop('pairs'))
    b = dict(base['basal'],**data,folder=folder)
    b.pop('_dots',None)
    t = b['nuclei']
    b['projected_xyz'] = t[list('xyz')].to_numpy()
    old = base['basal']['nuclei']
    for col in ['cell_id','source_row','second_layer_flag','valid','protected']:
        np.testing.assert_array_equal(t[col],old[col])
    kept = old.assigned_patch>=0
    np.testing.assert_array_equal(t.assigned_patch[kept],old.assigned_patch[kept])
    np.testing.assert_allclose(b['projected_xyz'][kept],base['basal']['projected_xyz'][kept])
    owners = t.assigned_patch[t.assigned_patch>=0]
    assert owners.is_unique and t.containing_patch[owners.index].equals(owners)
    pairs = apical['pairs'].query('best')
    assert len(set(pairs.outer)|set(pairs.inner))==len(pairs)*2
    assert (t.moved_um+base['basal_before']['nuclei'].surface_move_um.fillna(0.)<=5.00001).all()
    return dict(base,basal=b,apical=apical)


def one(name, decision, params=local.Parameters(), *, tests=0, seed=103, basal_info=None, apical_source=None):
    """Reuse image-derived inputs, rerun nucleus-dependent fits for each coordinate frame."""
    reg = decision.registration
    print(name,decision.mode,reg.label,'·',decision.reason,flush=True)
    ref = previous.surfaces.primary(name,reg,basal_info=basal_info,apical_source=apical_source)
    base = previous.review_record(name,ref,previous.Review(True,True))
    profile = dict(calibration=decision.metadata(),params=asdict(params),
                   source=str(base['basal']['folder']), primary=previous.settings(reg,base['config']))
    tag = previous.lat.key(profile, local,local.poly,local.na,local.topo,local.crowd)
    output = OUT/name/tag
    output.mkdir(parents=True,exist_ok=True)
    (output/'settings.json').write_text(json.dumps(profile,indent=2))
    paths = [output/'crowded', output/'vacancies']
    if not all((p/'network.npz').exists() for p in paths):
        review = local.Review(base,params)
        for folder, action in zip(paths,[review.crowded,review.empty]):
            action()
            data = review.result()
            data['nuclei']['registration_mode'] = decision.mode
            previous.two.save(folder,data,previous.two.ARRAYS)
            print(name,folder.name,'complete',flush=True)
    stages = [base]+[_stage(base,f) for f in paths]
    for stage,record in zip(STAGES,stages):
        record.update(calibration=decision,stage=stage)
    check = None
    if tests:
        key = previous.lat.key([tests,seed],validation)
        path = output/('validation_'+key+'.csv')
        if not path.exists():
            result = validation.challenge(local.Review(base,params),*previous.inputs(name),
                                          count=tests,seed=seed)
            result.to_csv(path,index=False)
        check = pd.read_csv(path)
    return stages,check,output


def run(mode='off', *, offsets=None, names=NAMES, params=local.Parameters(), tests=0, seed=103):
    """One explicit frame per organoid. Manual settings must cover exactly the requested names."""
    if mode=='manual' and (not offsets or set(offsets)!=set(names)):
        raise ValueError('Specify a manual XYZ vector for every selected organoid')
    if mode!='manual' and offsets is not None:
        raise ValueError('Offsets are only valid in manual mode')
    if tests<0 or not names:
        raise ValueError('Specify at least one organoid and a nonnegative test count')
    runs = {stage:{} for stage in STAGES}
    rows, folds, checks, folders, configs = [],[],[],{},{}
    for name in names:
        decision = register(name,mode,offsets[name] if offsets else None)
        stages,check,folder = one(name,decision,params,tests=tests,seed=seed)
        folders[name] = str(folder)
        configs[name] = decision.metadata()
        delta = decision.registration.offset_xyz_um or (0.,0.,0.)
        folds.extend(dict(organoid=name,**x) for x in decision.folds)
        if check is not None:
            checks.append(check.assign(organoid=name))
        for stage,record in zip(STAGES,stages):
            runs[stage][name] = record
            row = previous.metrics(name,record)
            rows.append(dict(mode=mode,stage=stage,x_um=delta[0],y_um=delta[1],z_um=delta[2],**row))
    manifest = dict(mode=mode,decisions=configs,folders=folders,params=asdict(params),tests=tests,seed=seed)
    out = OUT/('study_'+previous.lat.key(manifest,validation))
    out.mkdir(exist_ok=True,parents=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if folds:
        pd.DataFrame(folds).to_csv(out/'spatial_blocks.csv',index=False)
    if checks:
        pd.concat(checks,ignore_index=True).to_csv(out/'validation.csv',index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'summary.csv',index=False)
    for side,key in [('basal','nuclei'),('basal','patches'),('basal','edits'),
                     ('basal','vacancies'),('apical','pairs')]:
        frames = [r[side][key].assign(organoid=k) for k,r in runs[STAGES[-1]].items()]
        pd.concat([f for f in frames if len(f)] or frames[:1],ignore_index=True).to_csv(out/(key+'.csv'),index=False)
    return runs,summary,out


def compare(*, automatic=True, offsets=None, names=NAMES, tests=15, seed=103):
    """Compare by cell ID, including an unshifted control and optional manual frames."""
    modes = ['off']+(['auto'] if automatic else [])+(['manual'] if offsets is not None else [])
    results,summary,links = {},[],{}
    for mode in modes:
        runs,table,folder = run(mode,names=names,offsets=offsets if mode=='manual' else None,
                                tests=tests if mode==('auto' if automatic else 'off') else 0,seed=seed)
        results[mode] = runs
        summary.append(table)
        links[mode] = folder
    out = OUT/('comparison_'+previous.lat.repaired._digest(links))
    out.mkdir(parents=True,exist_ok=True)
    (out/'studies.json').write_text(json.dumps(links,default=str,indent=2))
    summary = pd.concat(summary,ignore_index=True)
    summary.to_csv(out/'summary.csv',index=False)
    identities,controls = [],[]
    for name in names:
        original = results['off'][STAGES[0]][name]
        t = original['basal']['nuclei']
        cell = t[['organoid','cell_id','source_row']].copy()
        raw = t[['measured_x_um','measured_y_um','measured_z_um']].to_numpy()
        with np.load(Path(original['info']['folder'])/'14.npz') as z:
            edges = z['segments']
        for mode,stages in results.items():
            rec = stages[STAGES[-1]][name]
            reg = rec['registration']
            near = registration_quality.direct_comparison(
                rec['basal']['mesh'],edges,raw,t.original_valid,reg.offset_xyz_um or (0,0,0),
                previous.surfaces.basal.paths.near_edges)
            controls.append(dict(organoid=name,mode=mode,eligible=int(t.original_valid.sum()),
                                 original=near[0],translated=near[1],reverse=near[2]))
            before = stages[STAGES[0]][name]['basal']['nuclei']
            after = rec['basal']['nuclei']
            np.testing.assert_array_equal(t.cell_id,after.cell_id)
            cell[mode+'_before'] = before.assigned_patch
            cell[mode+'_after'] = after.assigned_patch
            cell[mode+'_layer'] = after.layer_evidence
        identities.append(cell)
    pd.concat(identities,ignore_index=True).to_csv(out/'identities.csv',index=False)
    pd.DataFrame(controls).to_csv(out/'fixed_boundaries.csv',index=False)
    return results,summary,links,out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('off','auto','manual'),default='off')
    parser.add_argument('--organoid',choices=NAMES)
    parser.add_argument('--offset-xyz-um',type=float,nargs=3,metavar=('X','Y','Z'))
    parser.add_argument('--tests',type=int,default=0,help='Perturbations per type per organoid')
    args = parser.parse_args()
    if args.mode=='manual' and (not args.organoid or args.offset_xyz_um is None):
        parser.error('Manual registration requires --organoid and --offset-xyz-um X Y Z')
    if args.mode!='manual' and args.offset_xyz_um is not None:
        parser.error('Use --mode manual to supply an offset')
    offsets = {args.organoid:args.offset_xyz_um} if args.mode=='manual' else None
    _,summary,out = run(args.mode,offsets=offsets,names=[args.organoid] if args.organoid else NAMES,tests=args.tests)
    print(summary.to_string(index=False),out,sep='\n')

