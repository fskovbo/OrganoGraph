"""Notebook 32. Inspect anisotropy on selected basal patches without overwriting prior fits."""
import json
import numpy as np
import pandas as pd

import run_bcat_tissue_review as previous
from organograph.segmentation import saddle_refinement as saddle

OUT = previous.OUT.parent/'bcat_saddle_review'
STAGES = ('Notebook 31','Junction refit','Supported splits','Explore candidates')


def _save(q,folder):
    data = q.result()
    previous.source.previous.two.save(folder,data,previous.source.previous.two.ARRAYS)


def run(name,patches,*,mode='off',offset=None,checks=40):
    """IDs select regions only. Scoring, thresholds and ownership use sample data."""
    if checks<0 or not len(patches):
        raise ValueError('Specify at least one patch and a nonnegative control count')
    parents = list(dict.fromkeys(map(int,patches)))
    study = previous.one(name,mode,offset)
    base = study['final']
    missing = set(parents)-set(base['basal']['patches'].patch_id)
    if missing:
        raise ValueError(f'Check patch IDs in this registration frame. Missing {sorted(missing)}')
    metadata = dict(source=str(study['folder']),mode=mode,registration=base['registration'].metadata(),
                    patches=parents,checks=checks,bands_um=[[1.5,3],[3,4.5],[4.5,6],[6.5,8]])
    tag = previous.source.previous.lat.key(metadata,saddle,previous.source.validation)
    folder = OUT/name/tag
    folder.mkdir(exist_ok=True,parents=True)
    print(name,base['registration'].label,flush=True)
    if not (folder/'settings.json').exists():
        q = saddle.local.Review(base)
        q.pairs = base['apical']['pairs'].copy()
        occupants = {i:c for i,c in enumerate(q.owner) if c in parents}
        initial = q.net
        geom = saddle.geometry(q.net,study['areas'])
        bands = saddle.sample_bands(base['basal'],*previous.source.previous.inputs(name))
        np.savez_compressed(folder/'bands.npz',bands=bands)
        field = np.column_stack([q.net.basal_excess,bands])
        rows = {(p.i,p.j):p for p in study['walls'].query("test=='reference' and patch>=0").itertuples()}
        controls = geom[geom.donor & (geom.K<0)].index.difference(parents)
        calibration = saddle.scan(q,controls,geom,field,rows)
        threshold = max(.25,float(calibration.score.quantile(.95))) if calibration.score.count()>=20 else .30
        print('Measured control patches',len(controls),'· support threshold',round(threshold,3),flush=True)
        tables = dict(geometry=geom.reset_index(),controls=calibration,walls=study['walls'][
                study['walls'].patch.isin(parents)].copy())
        if checks:
            tables['hidden'] = saddle.masked_edges(q,geom,field,parents,count=checks)
        original = saddle.scan(q,parents,geom,field,rows)
        print('Refitting junctions',flush=True)
        saddle.refit(q,parents,geom,field)
        junctions = q.net
        _save(q,folder/'1')
        refitted = saddle.scan(q,parents,geom,field,rows)
        log = saddle.decisions(q,parents,geom,field,rows,original,refitted,threshold)
        _save(q,folder/'2')
        tables['margins'] = saddle.margins(q,occupants)
        saddle.preview(q,log,refitted,geom,field,rows)
        _save(q,folder/'3')
        touched = {j for c in parents for j in initial.cells[c]}
        neighbors = [c for c,cycle in initial.cells.items() if touched.intersection(cycle)]
        metrics = saddle.report(initial,junctions,neighbors,field)
        metrics['selected'] = metrics.parent.isin(parents)
        tables.update(original=original,refitted=refitted,perimeters=metrics,decisions=log)
        for key,table in tables.items():
            if len(table.columns):
                table.to_csv(folder/(key+'.csv'),index=False)
        metadata.update(threshold=threshold)
        (folder/'settings.json').write_text(json.dumps(metadata,indent=2))
    records = {STAGES[0]:base}
    for i,stage in enumerate(STAGES[1:],1):
        rec = previous.source._stage(base,folder/str(i))
        rec['stage'] = stage
        before,after = base['basal']['nuclei'],rec['basal']['nuclei']
        np.testing.assert_array_equal(before.cell_id,after.cell_id)
        np.testing.assert_allclose(before[list('xyz')],after[list('xyz')])
        np.testing.assert_array_equal(before.partner_id.fillna(''),after.partner_id.fillna(''))
        assert rec['basal']['edges'].valid.all()
        records[stage] = rec
    tables = {file.stem:pd.read_csv(file) for file in folder.glob('*.csv')}
    summary = pd.DataFrame([dict(stage=k,**previous.source.previous.metrics(name,v))
                            for k,v in records.items()])
    tables['summary'] = summary
    summary.to_csv(folder/'summary.csv',index=False)
    with np.load(folder/'bands.npz') as z:
        bands = z['bands']
    # Keep the reference traces and their original row order together when filtering.
    ref = study['walls'].query("test=='reference'")
    selected = ref.patch.isin(parents).to_numpy()
    paths = {k:v[selected] for k,v in study['paths'].items() if k.startswith(('basal_','apical_'))}
    wall_data = dict(start=study['start'],final=base,walls=ref[selected],paths=paths)
    return dict(records=records,tables=tables,folder=folder,bands=bands,wall_data=wall_data,
                settings=json.loads((folder/'settings.json').read_text()))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('organoid')
    parser.add_argument('patches',type=int,nargs='+')
    parser.add_argument('--mode',choices=('off','auto'),default='off')
    parser.add_argument('--checks',type=int,default=40)
    args = parser.parse_args()
    result = run(args.organoid,args.patches,mode=args.mode,checks=args.checks)
    print(result['tables']['decisions'].to_string(index=False),result['folder'],sep='\n')

