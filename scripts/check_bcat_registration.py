"""Audit the candidate translation without modifying a source table, TIFF or mesh."""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

import run_bcat_registered_basal as basal
import run_bcat_two_surfaces as two
from organograph.projection import registration_quality as qc


def audit(name, registration):
    cfg = basal.reference(name)
    src = pd.read_csv(Path(cfg['review_folder'])/'20_nuclei.csv')
    raw = src[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()
    vol = two.volume(name)
    dapi = two.previous.previous.files(name)['bcat'].with_name('R1_DAPI.tif')
    data = qc.scan(vol['image'], tifffile.memmap(dapi,mode='r'), raw, registration,
                   spacing_zyx=vol['spacing_zyx'], origin_xyz=vol['origin_xyz'])
    mesh = basal.fit.inputs(name)['mesh']
    with np.load(Path(cfg['folder'])/'14.npz') as z:
        counts = qc.direct_comparison(mesh, z['segments'], raw, src.valid, data['offsets'][1],
                                      basal.paths.near_edges)
    return dict(data, near=counts, cells=src.cell_id.to_numpy(str), source_rows=src.source_row.to_numpy(),
                projected=int(src.valid.sum()), measured=raw, registration=registration.label)


def report(registration, folder, names):
    folder.mkdir(exist_ok=True, parents=True)
    records, rows = {}, []
    for name in names:
        data = records[name] = audit(name,registration)
        np.savez_compressed(folder/(name+'.npz'), **data)
        for label, offset, b, d, n in zip(('off','trial','reverse'),data['offsets'],data['bcat'],
                                         data['dapi'],data['near']):
            rows.append(dict(organoid=name, mode=label, x_um=offset[0], y_um=offset[1], z_um=offset[2],
                             sampled=len(b), bcat_mean=b.mean(), dapi_mean=d.mean(),
                             lower_bcat=(b<data['bcat'][0]).sum(), higher_dapi=(d>data['dapi'][0]).sum(),
                             near_edge=n, projected=data['projected']))
        print(name, 'best XYZ (µm)',data['optimum'], 'blocks',data['block_best'],flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder/'summary.csv',index=False)
    return summary, records

