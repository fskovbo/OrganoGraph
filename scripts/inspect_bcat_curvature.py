"""Read the preserved curvature experiments for notebooks 33–35."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import run_bcat_curvature as study
from organograph.plotting import curvature_review as plots

LOCATIONS = [885,473,303,679,859,925,706,728,159,659,456,687,872,485]
NAMES = study.NAMES
N31 = NAMES[1]
ROOT = study.OUT
BRANCHES = {'Notebook 31':'reference','Rebuilt':'light','Extra cuts':'repaired','Occupant check':'supported'}


def collect(file):
    return pd.concat([pd.read_csv(ROOT/n/file).assign(organoid=n) for n in NAMES],ignore_index=True)


def save_inputs(name):
    """Export small views once to avoid full polygon restores when a widget changes."""
    folder = ROOT/name/'views'
    folder.mkdir(exist_ok=True,parents=True)
    for key in ('original','geometry','open','guarded'):
        dest = folder/f'{key}.npz'
        if not dest.exists():
            net = study.network(name,key)
            np.savez_compressed(dest,**plots.traces(net))
            del net
    for stage in ('straight','seeds'):
        dest = folder/(stage+'.npz')
        if not dest.exists():
            net = study.network(name,'guarded',stage)
            np.savez_compressed(dest,**plots.traces(net))
            del net
    if not (folder/'apical.npz').exists():
        s = study.tissue.one(name,'auto')['final']['apical']
        np.savez_compressed(folder/'apical.npz',**{k:s[k] for k in (
            'sample_xyz','sample_faces','view_joint_filtered','segments','segment_edge','segment_faces')})
    for key in ('before','after'):
        dest = folder/('cuts_'+key+'.npz')
        if not dest.exists():
            net = study.fused(name,'light' if key=='before' else 'repaired')
            np.savez_compressed(dest,**plots.traces(net))
            del net
    print(name,folder,flush=True)


def read_npz(file):
    with np.load(file) as z:
        return dict(z)


@lru_cache(maxsize=3)
def base(name):
    rec = study.reference(name)
    return study.tissue.local.restore(rec),rec


EARLY = {
    'Standard watershed':('original','fitted'),
    'Directional flood':('confirmed','watershed'),
    'After merging':('confirmed','merged'),
    'Guarded partition':('confirmed','fitted'),
    'Open partition':('full','fitted'),
    'First junctions':'seeds',
    'Straight sides':'straight',
    'Standard polygons':'original',
    'Geometry only':'geometry',
    'Guarded polygons':'guarded',
    'Open polygons':'open',
    'Volume guidance':'cuts_before',
    'Proposed dividers':'cuts_after',
}
FIXED = {
    'Notebook 31':'start',
    'Local only':'local/step2',
    'Using 3D':'gentle/step2',
    '3D and bends':'gentle/arcs',
    'Stronger 3D':'sheets/arcs',
    'Surface emphasis':'surface/arcs',
    'Length floor':'braced/arcs',
    'Constrained motion':'projected/step2',
    'Constrained bends':'projected/arcs',
    'Stronger shape':'balanced/step2',
    'Stronger shape + bends':'balanced/arcs',
    'Local maxima':'crests/arcs',
    'Isotropic control':'isotropic/arcs',
    'No trajectories':'no_tracks/arcs',
    'Third step':'extended/step3',
    'Fourth step + bends':'extended/arcs',
    'Sixth step':'long/step6',
    'Eighth step + bends':'long/arcs',
}
EXPORTS = {'Preserved assignments':'reference/balanced','Rebuilt + aligned':'light/balanced',
           'Extra cuts + aligned':'repaired/balanced','Checked + aligned':'supported/balanced',
           'Four updates':'reference/extended','Eight updates':'reference/long'}
LATE = dict(FIXED)
LATE.update(EXPORTS)
for label,branch in BRANCHES.items():
    for stage in ('14','14b','15','16','17','18','19','20','29','30','31'):
        LATE[f'{label} · {stage}'] = (branch,stage)


@lru_cache(maxsize=24)
def segments(name,key):
    if key in EARLY:
        source = EARLY[key]
        if isinstance(source,tuple):
            with np.load(study.partition(name,source[0])) as z:
                return plots.watershed_traces(base(name)[0].geometry.surface,z[source[1]])
        return read_npz(ROOT/name/'views'/f'{source}.npz')
    source = LATE[key]
    if key in EXPORTS:
        return read_npz(ROOT/name/source/'arcs/segments.npz')
    if isinstance(source,tuple):
        branch,stage = source
        dest,step = json.loads((ROOT/name/branch/'checkpoints.json').read_text())[stage]
        with np.load(Path(dest)/((step or 'network')+'.npz')) as z:
            return dict(segments=z['segments'],segment_faces=z['segment_faces'])
    return read_npz(ROOT/name/'reference'/source/'segments.npz')


def comparison(name,stages,layer=0):
    net,ref = base(name)
    values = study.image(name) if layer==0 else read_npz(ROOT/name/'bands.npz')['bands'][:,layer-1]
    return plots.Comparison(net,study.frame(name,2),values,{s:segments(name,s) for s in stages},
                            ref['basal']['projected_xyz'])


@lru_cache(maxsize=12)
def assignment(name,stage):
    if stage in EXPORTS:
        variant = EXPORTS[stage].split('/')[0]
        folder = ROOT/name/EXPORTS[stage]/'review'
        record = study.record(name,folder,variant=None if variant=='reference' else variant)
    elif stage in BRANCHES:
        variant = BRANCHES[stage]
        folder = json.loads((ROOT/name/variant/'checkpoints.json').read_text())['31'][0]
        record = study.record(name,folder,variant=None if variant=='reference' else variant)
    else:
        original = base(name)[1]
        rec = dict(original['basal'])
        part = segments(name,stage)
        table = rec['edges']
        pairs = np.sort(table[['cell_a','cell_b']].to_numpy(),axis=1)
        lookup = {tuple(p):k for p,k in zip(pairs,table.edge_id)}
        if len(lookup)!=len(table):
            raise ValueError('Two common sides need distinct corner keys')
        idx = np.array([lookup[tuple(sorted(pair))] for pair in part['owners']])
        rec.update(segment_edge=idx,segments=part['segments'],segment_faces=part['segment_faces'])
        record = dict(original,basal=rec)
    record['basal']['view_joint_filtered'] = study.fit.inputs(name)['values']['equalized']
    return record


def changes(name,stage):
    paths = [ROOT/name/'reference'/FIXED[key] for key in ('Notebook 31',stage)]
    first,last = [pd.read_csv(p/'dense_patches.csv').set_index('patch') for p in paths]
    np.testing.assert_array_equal(first.index,last.index)
    np.testing.assert_array_equal(first.occupancy,last.occupancy)
    return first.assign(surface_gain=first.optimized-last.optimized,deep_gain=first.deep-last.deep,
                        change_q=last.q-first.q,change_area=last.area-first.area,
                        organoid=name)


@lru_cache(maxsize=3)
def wall_data(name):
    b = base(name)[1]['basal']
    a = read_npz(ROOT/name/'views/apical.npz')
    return ROOT/name/'tracking',dict(basal=b,apical=a)


if __name__=='__main__':
    import sys
    for sample in sys.argv[1:] or NAMES:
        save_inputs(sample)
