#!/usr/bin/env python3
"""Audit/repair source mesh slivers and rebuild affected crypt representations.

The old dataset and original meshes remain immutable. Unchanged cap/radial files
are copied with their provenance; affected organoids are regenerated in full.
"""
import os
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))

from organograph.crypt_morphology.dataset_paths import default_cap_dataset, completed_export
from organograph.crypt_morphology.export import ExportConfig, export_dataset
from organograph.crypt_morphology.mesh_repair_export import repair_parent_dataset
from organograph.crypt_morphology.radial_export import RadialExportConfig, export_radial_dataset, sha256
from organograph.crypt_morphology.conditions import export_cell_conditions
from organograph.crypt_morphology.mesh_repair_validation import verify_repaired_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent/'NicoleData/CryptCaps/degree_16_smoothed')
    parser.add_argument('--output', type=Path, default=default_cap_dataset())
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--stage', choices=['all', 'meshes', 'caps', 'radial', 'conditions', 'verify'], default='all')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        raise ValueError('Use a separate sibling output version')
    settings = json.loads((source/'settings.json').read_text())
    data_root = Path(settings['data_root'])
    if args.stage in ['all', 'meshes']:
        print(json.dumps(repair_parent_dataset(source, output/'mesh_repairs', workers=args.workers), indent=2), flush=True)
    if args.stage in ['all', 'caps']:
        overrides = output/'mesh_repairs/mesh_overrides.json'
        expected = dict(config=settings['config'], data_root=str(data_root),
                        mesh_overrides=dict(path=str(overrides), sha256=sha256(overrides)),
                        reused_export=dict(path=str(source), manifest_sha256=sha256(source/'manifest.csv')))
        result = completed_export(output, expected, completion='summary.json')
        if result is None:
            result = export_dataset(data_root, output, config=ExportConfig(**settings['config']),
                workers=args.workers, mesh_overrides=overrides, reuse_from=source)
        print(json.dumps(result, indent=2), flush=True)
    if args.stage in ['all', 'radial']:
        original = json.loads((source/'radial_v1/settings.json').read_text())
        if any(original['blacklist'].values()):
            raise ValueError('Translate the existing explicit blacklist before rebuilding this dataset')
        expected = dict(config=original['config'], source_manifest_sha256=sha256(output/'manifest.csv'),
                        source_root='..', blacklist=original['blacklist'], limit=None,
                        reused_export=dict(path=str(source/'radial_v1'), manifest_sha256=sha256(source/'radial_v1/manifest.csv')))
        result = completed_export(output/'radial_v1', expected)
        if result is None:
            result = export_radial_dataset(output, config=RadialExportConfig(**original['config']),
                workers=args.workers, reuse_from=source/'radial_v1')
        print(json.dumps(result, indent=2), flush=True)
    if args.stage in ['all', 'conditions']:
        target = output/'conditions_v1'
        if (target/'complete.json').exists():
            previous = json.loads((target/'settings.json').read_text())
            if previous['manifest_sha256'] != sha256(output/'radial_v1/manifest.csv'):
                raise ValueError('Existing cell conditions use a different radial manifest')
            print('Cell conditions already complete', flush=True)
        else:
            print(json.dumps(export_cell_conditions(output/'radial_v1', data_root, target), indent=2), flush=True)
    if args.stage in ['all', 'verify']:
        print(json.dumps(verify_repaired_dataset(source, output, workers=args.workers), indent=2), flush=True)


if __name__ == '__main__': main()
