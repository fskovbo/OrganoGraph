"""Notebook 27. Fit apical polygons and retain direct, many-to-one occupancy."""
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_bcat_lateral as previous
from organograph.segmentation import apical_polygons as ap, nucleus_assignment

OUT = previous.ROOT/'bcat_apical_polygons'
TABLES = ('edges', 'patches', 'omitted', 'proposals', 'direct')
ARRAYS = ('seeds', 'initializer', 'evidence', 'segments', 'segment_faces', 'segment_edge',
          'corner_ids', 'corners', 'face_patch')


def inputs(name):
    field = previous.manifest('bcat_refinement/default')['records'][name]['results']
    folder = previous.manifest('bcat_apical_routes/default')['records'][name]
    return [previous.files(name)['apical'], Path(field), Path(folder)/'routes.npz']


def read(paths):
    with np.load(paths[0]) as mesh, np.load(paths[1]) as field, np.load(paths[2]) as tracks:
        rec = {k: mesh[k] for k in ('vertices', 'faces', 'nuclei_xyz', 'cell_id',
                                     'source_row', 'inside_lumen')}
        for k in ('cell_id', 'source_row'):
            np.testing.assert_array_equal(rec[k], tracks[k])
        rec.update({k: field[k] for k in ('sample_xyz', 'sample_faces', 'mean_joint',
                                            'view_joint', 'view_joint_filtered')})
        np.testing.assert_array_equal(rec['sample_xyz'][:len(mesh['sample_xyz'])], mesh['sample_xyz'])
        if len(np.unique(rec['cell_id'])) != len(rec['cell_id']):
            raise ValueError('Nucleus IDs must be unique within an organoid')
        rec.update({k: tracks['guarded__'+k] for k in ('face', 'distance_um', 'region', 'reason',
                                                       'review', 'confidence')})
        rec['projected_xyz'] = tracks['guarded__xyz']
    return rec


def fit_record(name, *, force=False):
    paths = inputs(name)
    rec = read(paths)
    stamps = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    code = Path(__file__).read_text().split('\ndef annotate(')[0].rstrip()
    tag = previous.key([stamps, code], ap, ap.poly, ap.bcat, ap.adaptive, nucleus_assignment)
    folder = OUT/name/tag
    folder.mkdir(exist_ok=True, parents=True)
    file = folder/'polygons.npz'
    if force or not file.exists():
        print('Fitting apical polygons', name, flush=True)
        mesh = SimpleNamespace(v=rec['sample_xyz'], f=rec['sample_faces'])
        data, index = ap.fit(mesh, rec['mean_joint'])
        data['direct'] = ap.direct_assignment(index, rec['projected_xyz'])
        for key in TABLES:
            data[key].to_csv(folder/(key+'.csv'), index=False)
        (folder/'cycles.json').write_text(json.dumps(data['cycles']))
        (folder/'sources.json').write_text(json.dumps(stamps, indent=2))
        np.savez_compressed(file, **{k: data[k] for k in ARRAYS})
    with np.load(file) as values:
        rec.update(dict(values))
    rec.update({k: pd.read_csv(folder/(k+'.csv')) for k in TABLES})
    rec['folder'] = folder
    return rec



def annotate(name, rec, *, width_um=.45, basal_source=None):
    """Attach identities only after fitting. Basal stage 20 is read-only and optional."""
    cells = rec['patches'].copy()
    rows = rec['direct'].copy()
    rows.insert(0, 'organoid', name)
    cells.insert(0, 'organoid', name)
    for k in ('cell_id', 'source_row', 'distance_um', 'region', 'reason', 'review', 'confidence'):
        rows[k] = rec[k]
    rows[['x', 'y', 'z']] = rec['projected_xyz']
    rows['preview_patch'] = ap.boundary_preview(rec, rec['projected_xyz'],
                                                eligible=rec['reason'] == 'hit', width_um=width_um)
    rows['changed'] = rows.patch_id != rows.preview_patch
    for key, column in (('patch_id', 'occupancy'), ('preview_patch', 'preview_occupancy')):
        counts = cells.patch_id.map(rows[key].value_counts()).fillna(0).astype(int)
        cells[column] = counts.where(cells.usable, -1)
        rows[column] = rows[key].map(cells.set_index('patch_id')[column]).fillna(-1).astype(int)
    support = cells.set_index('patch_id').supported
    rows['supported_single'] = ((rows.occupancy == 1) & rows.patch_id.isin(support[support].index)
                                & (rows.reason == 'hit') & (rows.margin_um > width_um))
    manifest = previous.ROOT/'bcat_joint_fit'/'20_manifest.json'
    if basal_source is not None or manifest.exists():
        data = basal_source if basal_source is not None else json.loads(manifest.read_text())['records'].get(name)
        if data and (Path(data['review_folder'])/'20_nuclei.csv').exists():
            path = Path(data['review_folder'])/'20_nuclei.csv'
            basal = pd.read_csv(path, usecols=['cell_id', 'source_row', 'containing_patch',
                                               'assigned_patch', 'assignment_status', 'second_layer_flag'])
            basal = basal.rename(columns={'containing_patch':'basal_contains', 'assigned_patch':'basal_owner',
                                          'assignment_status':'basal_status'})
            rows = rows.merge(basal, how='left', on=['cell_id', 'source_row'], validate='one_to_one')
            if rows.basal_owner.isna().any():
                raise ValueError(f'Check stage 20 nucleus IDs and source rows for {name}')
            rec['basal_source'] = str(path)
    rec.update(nuclei=rows, patches=cells)
    return rows, cells


def summary_row(name, rec):
    rows, cells = rec['nuclei'], rec['patches']
    c = cells.occupancy
    return dict(organoid=name, seeds=len(rec['seeds']), omitted=len(rec['omitted']),
                invalid=int((~cells.usable).sum()), usable=int(cells.usable.sum()),
                empty=int((c == 0).sum()), single=int((c == 1).sum()), multiple=int((c > 1).sum()),
                nuclei=len(rows), matched=int((rows.hits == 1).sum()), no_hit=int((rows.hits == 0).sum()),
                ambiguous=int((rows.hits > 1).sum()), supported_singles=int(rows.supported_single.sum()),
                preview_moves=int(rows.changed.sum()))


def run(*, force=False):
    """Reopen the cached fits or build them once from the notebook 25 and 26 exports."""
    records, summary = {}, []
    for name in previous.manifest('bcat_apical_routes/default')['records']:
        rec = fit_record(name, force=force)
        annotate(name, rec)
        records[name] = rec
        summary.append(summary_row(name, rec))
    out = OUT/'default'
    out.mkdir(exist_ok=True, parents=True)
    links = {k:dict(folder=str(v['folder']), basal_source=v.get('basal_source')) for k,v in records.items()}
    manifest = dict(records=links, initial=asdict(ap.INITIAL), polygons=asdict(ap.POLYGONS),
                    units_per_um=ap.UNITS_PER_UM, signal='mean_joint', projection='guarded',
                    preview_width_um=.45)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    tables = [pd.DataFrame(summary)]
    for k in ('nuclei', 'patches'):
        tables.append(pd.concat([r[k] for r in records.values()], ignore_index=True))
    for k, table in zip(('summary', 'nuclei', 'patches'), tables):
        table.to_csv(out/(k+'.csv'), index=False)
    return records, *tables


if __name__ == '__main__':
    print(run()[1].to_string(index=False))
