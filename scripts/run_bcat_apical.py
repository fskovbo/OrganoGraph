"""Prepare the optional Bcat 21 inspection. No polygon or assignment inputs."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import igl
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from organograph.mesh import apical
from organograph.projection import apical as projection, binarize, contrast, volume

EXPORTS = ROOT/'exports'
OUT = EXPORTS/'bcat_apical'


def sources():
    """Use only the paths, calibration and reference contrast from notebooks 03/04."""
    def rows(folder):
        return json.loads((EXPORTS/folder/'manifest.json').read_text())['records']

    nuclei = {r['organoid']: r['cache'] for r in rows('bcat_nuclei_alignment')}
    result = {}
    for row in rows('bcat_contrast_equalization'):
        name, meta = row['organoid'], row['metadata']
        profile = meta['source_projection_metadata']['profile_metadata']
        paths = {k: profile['sources'][k]['path'] for k in ('bcat', 'labels')}
        result[name] = dict(**paths, nuclei=nuclei[name], label_id=int(name.split('_')[-1]),
                            spacing_zyx=profile['config']['spacing_zyx'],
                            origin_xyz=profile['config']['origin_xyz'],
                            target_contrast=meta['config']['target_contrast'])
    return result


def _build(folder, src, options, band_um, subdivisions):
    labels = tifffile.memmap(src['labels'], mode='r')
    image = tifffile.memmap(src['bcat'], mode='r')
    coords = {k: src[k] for k in ('spacing_zyx', 'origin_xyz')}
    mesh, qc = apical.apical_mesh(labels, src['label_id'], **coords, **options)
    with np.load(src['nuclei']) as z:
        # Keep the original table order and coordinates, including points
        # rejected by the independent basal projection.
        raw = {k: z[k] for k in ('nuclei_xyz', 'cell_id', 'source_row')}
        if 'vertices' in z and 'faces' in z:
            basal, _ = volume._outward_mesh(SimpleNamespace(v=z['vertices'], f=z['faces']))
            signed = igl.signed_distance(mesh.v, basal.v, basal.f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
            qc['outside_basal'] = int((signed > 0).sum())
            qc['min_basal_gap_um'] = float(-signed.max())
    nuclei = projection.project_nuclei(mesh, raw['nuclei_xyz'])
    sampling = projection.sample_apical(mesh, image, labels, src['label_id'], **coords,
                                        subdivisions=subdivisions)
    field = projection.apical_band(sampling, band_um, target_contrast=src['target_contrast'])
    np.testing.assert_allclose(np.linalg.norm(raw['nuclei_xyz']-nuclei['projected_xyz'], axis=1),
                               nuclei['distance_um'], atol=1e-6)
    igl.write_triangle_mesh(folder/'apical.ply', mesh.v, mesh.f, igl.FileEncoding.Binary)
    table = pd.DataFrame(dict(cell_id=raw['cell_id'], source_row=raw['source_row'],
                              face=nuclei['face'], distance_um=nuclei['distance_um'],
                              inside_lumen=nuclei['inside_lumen']))
    for k in ('nuclei_xyz', 'projected_xyz'):
        table[[k[:-3]+a+'_um' for a in 'xyz']] = (raw if k in raw else nuclei)[k]
    table.to_csv(folder/'nuclei.csv', index=False)
    np.savez_compressed(folder/'projection.npz', **raw, **nuclei, **sampling, **field, **coords,
                        band_um=band_um, vertices=mesh.v, faces=mesh.f)
    qc.update(nuclei=len(table), over_30_um=int((table.distance_um > 30).sum()),
              inside_lumen=int(table.inside_lumen.sum()), median_distance_um=float(table.distance_um.median()),
              sample_points=len(field['mean']), measured_pct=float(100*np.isfinite(field['mean']).mean()),
              full_band_pct=float(100*(field['coverage'] >= .999).mean()))
    return qc


def run(inputs=None, *, target_vertices=5000, grid_um=.5, opening_um=1., sigma_um=.85,
        band_um=(1., 3.), subdivisions=1, force=False):
    """Cache mesh, full 0–8 µm profiles and one initial band per organoid."""
    code = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            (__file__, apical.__file__, projection.__file__, volume.__file__, binarize.__file__, contrast.__file__)]
    options = dict(target_vertices=target_vertices, grid_um=grid_um, opening_um=opening_um, sigma_um=sigma_um)
    records, manifest, summaries = {}, {}, []
    for name, src in (sources() if inputs is None else inputs).items():
        stamps = {k: [Path(src[k]).stat().st_size, Path(src[k]).stat().st_mtime_ns]
                  for k in ('bcat', 'labels', 'nuclei')}
        key = dict(source=src, stamps=stamps, cleanup=options, band_um=band_um,
                   subdivisions=subdivisions, code=code)
        signature = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:14]
        folder = OUT/name/signature
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder/'result.json'
        if force or not all((folder/f).exists() for f in ('result.json','projection.npz','nuclei.csv','apical.ply')):
            print('Building', name, flush=True)
            qc = _build(folder, src, options, band_um, subdivisions)
            meta.write_text(json.dumps(dict(**key, quality=qc), indent=2, default=str))
        qc = json.loads(meta.read_text())['quality']
        summaries.append(dict(organoid=name, **qc))
        manifest[name] = str(folder)
        with np.load(folder/'projection.npz') as data:
            records[name] = dict(data, folder=folder, source=src, quality=qc)
    summary = pd.DataFrame(summaries).set_index('organoid')
    summary.to_csv(OUT/'summary.csv')
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    return records, summary


def slice_samples(records):
    """Raw volumes and the cleaned mesh transformed to the slice viewer's XYZ voxel indices."""
    samples = {}
    for name, rec in records.items():
        src = rec['source']
        xyz = (rec['vertices'] - rec['origin_xyz']) / rec['spacing_zyx'][::-1]
        dapi = Path(src['bcat']).with_name('R1_DAPI.tif')
        samples[name] = dict(bcat=tifffile.memmap(src['bcat'], mode='r'),
                             dapi=tifffile.memmap(dapi, mode='r') if dapi.exists() else None,
                             labels=tifffile.memmap(src['labels'], mode='r'), label_id=src['label_id'],
                             mesh=SimpleNamespace(v=xyz, f=rec['faces']))
    return samples


if __name__ == '__main__':
    print(run()[1].round(3).T)
