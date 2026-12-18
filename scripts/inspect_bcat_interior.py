"""Read the evidence tables without importing the fitting pipeline."""
import json
import numpy as np
import pandas as pd

import inspect_cells as data

NAMES = data.NAMES
ROOT = data.io.ROOT/'bcat_interior'


def read(name,table):
    return pd.read_csv(ROOT/name/(table+'.csv'))


def combined(table):
    return pd.concat([read(name,table).assign(specimen=name[-6:]) for name in NAMES],ignore_index=True)


def volume(name):
    import tifffile
    path = data.io.field_dir(name,'apical')
    meta = json.loads((path/'source.json').read_text())
    with np.load(ROOT/name/'volume.npz') as z:
        return dict(image=tifffile.memmap(meta['volume'],mode='r'),spacing_zyx=z['spacing_zyx'],
                    origin_xyz=z['origin_xyz'])


def paths(name):
    with np.load(ROOT/name/'paths.npz') as z:
        return {k:z[k] for k in ('full','ref','valid','z','axes')}


def locate(t,number):
    cell = t.cell_id.str.split('_').str[-1].eq(str(number))
    return t.index[cell].item()


def event(name,numbers):
    t = read(name,'flags')
    events = read(name,'events')
    ids = t.loc[[locate(t,n) for n in numbers],'event']
    if (ids<0).any():
        raise ValueError('This track has no candidate crossing')
    return events.loc[ids]
