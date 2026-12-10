"""Controlled shapes and repaired-cohort validation of elliptical unevenness."""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import json
import platform

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .basis import CapBasis
from .dataset_paths import default_cap_dataset, file_sha256
from .radial_representation import load_radial_representation
from .elliptical_unevenness import (UnevennessConfig, RadialUnevennessMeasurements,
    mesh_elliptical_unevenness, section_ellipse_deviation)
from .shape_descriptors import SectionTopology


SELECTED_NINE = ['elongation', 'flatness', 'hemisphere_compactness', 'transverse_rms_size',
    'opening_aspect_ratio', 'body_to_opening_radius', 'widest_position_s',
    'lateral_offset_relative', 'centroid_bending_relative']


def synthetic_mesh(kind, *, rings=24, sectors=96, amplitude=0., lobes=3):
    """Return analytically defined open controls; swept bend has known normals."""
    q, faces = CapBasis.build(4).reference_mesh(rings, sectors)
    theta, phi = q.T
    if kind == 'shallow':
        theta = theta * 2/3
    elif kind == 'necked':
        theta = theta * 4/3
    radial, depth = np.sin(theta), np.cos(theta)
    if kind == 'lobed':
        radial = radial * (1+amplitude*np.sin(theta)**lobes*np.cos(lobes*phi))
    if kind == 'axial_ripples':
        radial = radial * (1+.12*np.sin(4*np.pi*depth)*np.sin(np.pi*depth)**2)
    v = np.column_stack([radial*np.cos(phi), radial*np.sin(phi), depth])
    if kind == 'elliptical':
        v[:, 1] *= .45
    elif kind == 'lean':
        v[:, 0] += .4*depth
    elif kind == 'sheared_bend':
        v[:, 0] += .6*depth**2
    elif kind == 'nonplanar':
        v[:, 2] += .2*np.sin(theta)**6*np.cos(2*phi)
    elif kind == 'swept_bend':
        center, normal, transverse = swept_frame(depth, amplitude)
        v = center + radial[:, None]*(np.cos(phi)[:, None]*transverse + np.sin(phi)[:, None]*np.array([0., 1., 0.]))
    return v, faces, np.arange(len(v)-sectors, len(v))


def swept_frame(t, bend_angle):
    """Length-two circular centerline; t=0 opening, t=1 tip (not the s coordinate)."""
    t = np.asarray(t)
    angle = bend_angle*t
    if bend_angle == 0:
        center = np.column_stack([np.zeros_like(t), np.zeros_like(t), 2*t])
    else:
        center = 2/bend_angle*np.column_stack([1-np.cos(angle), np.zeros_like(t), np.sin(angle)])
    tangent = np.column_stack([np.sin(angle), np.zeros_like(t), np.cos(angle)])
    transverse = np.column_stack([np.cos(angle), np.zeros_like(t), -np.sin(angle)])
    return center, tangent, transverse


def synthetic_suite():
    cases = [dict(case=kind, kind=kind, amplitude=0., lobes=3) for kind in
             ['hemisphere', 'shallow', 'necked', 'elliptical', 'lean', 'sheared_bend', 'axial_ripples', 'nonplanar']]
    cases += [dict(case=f'lobes_{m}_amplitude_{a:.2f}', kind='lobed', amplitude=a, lobes=m)
              for m in [3, 5] for a in [0., .02, .05, .10, .20]]
    cases += [dict(case=f'swept_bend_{a:.1f}', kind='swept_bend', amplitude=a, lobes=3)
              for a in [0., .3, .6, .9]]
    return cases


def measure_synthetics(output):
    records, section_rows, normal_rows = [], [], []
    for rings, sectors in [(12, 48), (24, 96), (48, 192), (96, 384)]:
        for case in synthetic_suite():
            v, f, b = synthetic_mesh(case['kind'], rings=rings, sectors=sectors,
                                     amplitude=case['amplitude'], lobes=case['lobes'])
            m, rows, _ = mesh_elliptical_unevenness(v, f, b)
            records.append(dict(**case, rings=rings, sectors=sectors, **m))
            section_rows.extend(dict(case=case['case'], rings=rings, sectors=sectors, **r) for r in rows)
            if case['kind'] == 'swept_bend':
                # Diagnostic with known synthetic centerline normals. These are
                # unavailable for real crypts and are NOT used by the metric.
                t = np.linspace(.1, .9, 9)
                centers, normals, _ = swept_frame(t, case['amplitude'])
                topology = SectionTopology(f)
                scores = [section_ellipse_deviation(topology.section(v, c, n, 2.))[0]['rms'] for c, n in zip(centers, normals)]
                normal_rows.append(dict(case=case['case'], rings=rings, amplitude=case['amplitude'],
                    known_normal_score=float(np.sqrt(np.average(np.array(scores)**2, weights=np.sin(np.pi*t)**2)))))
    pd.DataFrame(records).to_csv(output/'synthetics.csv', index=False)
    pd.DataFrame(section_rows).to_csv(output/'synthetic_sections.csv', index=False)
    pd.DataFrame(normal_rows).to_csv(output/'known_normal_controls.csv', index=False)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run_study(output, dataset=None, *, previous_study=None, limit=None, third_resolution_cases=64):
    from . import elliptical_unevenness, shape_descriptors, radial_representation, tilts
    output = Path(output).resolve()
    dataset = (default_cap_dataset()/'radial_v1' if dataset is None else Path(dataset)).resolve()
    config = UnevennessConfig()
    manifest = pd.read_csv(dataset/'manifest.csv', dtype={'dataset': str})
    source = manifest[manifest.variant.eq('baseline') & manifest.dataset.isin(['20250929', '20251201']) & manifest.day.ge(3.5)].sort_values('sample_id').copy()
    chosen = source[source.status.eq('ok') & source.training_eligible.eq(True)].copy()
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        chosen = chosen.iloc[np.unique(np.linspace(0, len(chosen)-1, min(limit, len(chosen))).astype(int))]
    if chosen.empty or chosen.family_id.duplicated().any():
        raise ValueError('Need unique accepted baseline families')
    paths = [Path(__file__), Path(elliptical_unevenness.__file__), Path(shape_descriptors.__file__),
             Path(radial_representation.__file__), Path(tilts.__file__)]
    settings = dict(dataset=str(dataset), manifest_sha256=file_sha256(dataset/'manifest.csv'),
        config=asdict(config), code_sha256={str(p): file_sha256(p) for p in paths}, limit=limit,
        third_resolution_cases=third_resolution_cases, threads=1, cpu=platform.processor(),
        coordinate='s=0 deep, s=1 opening, opening-normal projected depth',
        closure='No virtual closure; open or multiple contours excluded, coverage recorded',
        interpretation='Circumferential non-ellipticity; axial rings can score zero; oblique sections can confound bending',
        source_measurements=None if previous_study is None else str(Path(previous_study).resolve()/'measurements.csv'))
    if previous_study is not None:
        previous_study = Path(previous_study)
        old_settings = json.loads((previous_study/'settings.json').read_text())
        if old_settings['manifest_sha256'] != settings['manifest_sha256']:
            raise ValueError('Prior descriptor study uses a different source manifest')
        settings['source_measurements_sha256'] = file_sha256(previous_study/'measurements.csv')
    cpu = Path('/proc/cpuinfo')
    if cpu.exists():
        settings['cpu'] = next((r.split(':', 1)[1].strip() for r in cpu.read_text().splitlines() if r.startswith('model name')), settings['cpu'])
    output.mkdir(parents=True, exist_ok=True)
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text()) != settings:
        raise ValueError('Settings/code changed; use a new output directory')
    if (output/'complete.json').exists():
        return json.loads((output/'complete.json').read_text())
    _write_json(output/'settings.json', settings)
    source['included'] = source.sample_id.isin(chosen.sample_id)
    source.to_csv(output/'source_cohort.csv', index=False)
    start = perf_counter()
    records, section_rows, fingerprints, refinements, samples = [], [], [], [], []
    with threadpool_limits(limits=1):
        tick = perf_counter()
        ops = [RadialUnevennessMeasurements(config=replace(config, rings=r, sectors=4*r)) for r in [24, 48, 96]]
        setup_seconds = perf_counter()-tick
        rep = load_radial_representation(dataset/chosen.iloc[0].path)
        for op in ops:
            op.measure(rep)
        third_ids = set(np.unique(np.linspace(0, len(chosen)-1, min(third_resolution_cases, len(chosen))).astype(int)))
        for i, r in enumerate(chosen.itertuples()):
            tick = perf_counter()
            path = dataset/r.path
            fingerprints.append(dict(sample_id=r.sample_id, path=str(path), sha256=file_sha256(path)))
            rep = load_radial_representation(path)
            load_ms = (perf_counter()-tick)*1000
            ids = dict(sample_id=r.sample_id, dataset=r.dataset, organoid_id=r.organoid_id, path=r.path, day=r.day)
            for j, op in enumerate(ops):
                if j == 2 and i not in third_ids:
                    continue
                try:
                    m, rows, _ = op.measure(rep)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    m, rows = dict(elliptical_unevenness=np.nan, weight_coverage=0., status='failed', error=str(exc)), []
                records.append(dict(**ids, rings=op.config.rings, sectors=op.config.sectors, load_and_hash_ms=load_ms, **m))
                section_rows.extend(dict(sample_id=r.sample_id, rings=op.config.rings, **row) for row in rows)
            if (i+1) % 200 == 0 or i+1 == len(chosen):
                print(f'{i+1}/{len(chosen)} baseline crypts checked at two resolutions; {perf_counter()-start:.1f}s', flush=True)
                _write_json(output/'status.json', dict(state='measuring', completed=i+1, total=len(chosen)))
        frame = pd.DataFrame(records)
        frame.to_csv(output/'measurements.csv', index=False)
        pd.DataFrame(section_rows).to_csv(output/'sections.csv', index=False)
        pd.DataFrame(fingerprints).to_csv(output/'source_fingerprints.csv', index=False)
        measure_synthetics(output)
        # Deterministic score quantiles including the largest score: visual audit,
        # not a random accuracy sample. Plot their same physical mesh and sections.
        coarse = frame[frame.rings.eq(24)]
        visual = coarse[coarse.status.eq('complete')].sort_values('elliptical_unevenness')
        selected = visual.iloc[np.unique(np.round(np.array([0., .5, .95, 1.])*(len(visual)-1)).astype(int))]
        selected.to_csv(output/'visual_examples.csv', index=False)
        for i, row in enumerate(selected.itertuples()):
            rep = load_radial_representation(dataset/row.path)
            op = ops[1]
            _, _, contours = op.measure(rep, return_contours=True)
            save = dict(vertices=op.vertices(rep), faces=op.faces, boundary=op.boundary,
                        sample_id=np.array(row.sample_id), score=np.array(row.elliptical_unevenness))
            for j, c in enumerate(contours):
                save[f'contour_{j}'] = c['contour']
                save[f'ellipse_{j}'] = c['ellipse']
                save[f's_{j}'] = np.array(c['s'])
                save[f'score_{j}'] = np.array(c['score'])
            np.savez_compressed(output/f'example_{i}.npz', **save)
    if previous_study is not None:
        old = pd.read_csv(previous_study/'measurements.csv')
        combined = old[['sample_id']+SELECTED_NINE+['surface_roughness_relative', 'curvature_roughness_relative']].merge(
            coarse[['sample_id', 'elliptical_unevenness', 'weight_coverage']], on='sample_id', validate='one_to_one')
        combined.to_csv(output/'selected_descriptors.csv', index=False)
        common = combined[SELECTED_NINE+['elliptical_unevenness']].dropna()
        common.cov().to_csv(output/'selected_covariance.csv')
        common.corr(method='spearman').to_csv(output/'selected_spearman.csv')
    wide = frame.pivot(index='sample_id', columns='rings', values='elliptical_unevenness')
    joint = wide[[24, 48]].dropna()
    delta = (joint[48]-joint[24]).abs()
    values = coarse.elliptical_unevenness.dropna()
    iqr = float(values.quantile(.75)-values.quantile(.25))
    summary = dict(state='complete', n_baselines=len(coarse), source_baselines=len(source),
        status_counts=coarse.status.value_counts().to_dict(), fine_status_counts=frame[frame.rings.eq(48)].status.value_counts().to_dict(),
        n_resolution_pairs=len(joint), n_third_resolution=int(frame.rings.eq(96).sum()),
        median_score=float(values.median()), score_iqr=iqr, mean_compute_ms=float(coarse.compute_ms.mean()),
        median_compute_ms=float(coarse.compute_ms.median()), mean_ellipse_residual_ms=float(coarse.ellipse_residual_ms.mean()),
        median_absolute_resolution_change=float(delta.median()), p95_absolute_resolution_change=float(delta.quantile(.95)),
        max_absolute_resolution_change=float(delta.max()), median_resolution_change_per_iqr=float(delta.median()/iqr),
        rank_correlation_24_48=float(joint.corr(method='spearman').loc[24, 48]),
        setup_seconds=setup_seconds, elapsed_seconds=perf_counter()-start)
    _write_json(output/'complete.json', summary)
    _write_json(output/'status.json', summary)
    return summary
