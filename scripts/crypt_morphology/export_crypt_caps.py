#!/usr/bin/env python3
"""Export HKS crypts, offsets and physical rim tilts; run --help for controls."""
from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import sys

# Prevent each worker from creating a second pool of BLAS threads.
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from organograph.crypt_morphology.dataset_paths import (default_cap_dataset, completed_export, stored_reuse_source, file_sha256)
from organograph.crypt_morphology.export import ExportConfig, export_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT.parent/'NicoleData')
    parser.add_argument('--output', type=Path, default=default_cap_dataset())
    parser.add_argument('--mesh-overrides', type=Path, help='Audited repaired parent meshes; default: repaired export mesh_repairs/mesh_overrides.json')
    parser.add_argument('--datasets', nargs='+', default=['20250929', '20251201'])
    parser.add_argument('--min-day', type=float, default=3.5)
    parser.add_argument('--degree', type=int, default=16)
    parser.add_argument('--offsets', type=float, nargs='*', default=[-.1, -.05, .05, .1])
    parser.add_argument('--tilt-angles', type=float, nargs='*', default=[5., 10.])
    parser.add_argument('--tilt-directions', type=float, nargs='+', default=[0., 90., 180., 270.])
    parser.add_argument('--max-displacement', type=float, default=.25, help='Fraction of baseline RMS radius')
    parser.add_argument('--collar', type=float, default=.45, help='Computational support fraction of baseline RMS radius')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Smoke-test selection; use a separate output directory')
    parser.add_argument('--fields-config', type=str, help='Optional JSON adapter for named scalar channels in parent-mesh NPZ or VTP files')
    parser.add_argument('--boundary-smoothing', type=float, default=.1, help='Surface diffusion length / original RMS radius; 0 disables smoothing')
    parser.add_argument('--smoothing-max-movement', type=float, default=.1, help='Maximum rim movement from its raw cut / original RMS radius')
    args = parser.parse_args()
    config = ExportConfig(degree=args.degree, datasets=tuple(args.datasets), min_day=args.min_day,
        offsets=tuple(args.offsets), tilt_angles=tuple(args.tilt_angles), tilt_directions=tuple(args.tilt_directions),
        max_displacement_fraction=args.max_displacement, collar_fraction=args.collar, fields_config=args.fields_config,
        boundary_smoothing_fraction=args.boundary_smoothing, smoothing_max_movement_fraction=args.smoothing_max_movement)
    overrides = (args.mesh_overrides or default_cap_dataset(args.data_root)/'mesh_repairs/mesh_overrides.json').resolve()
    if not overrides.exists():
        raise FileNotFoundError(f'Audited mesh repairs are required: {overrides}. Run repair_crypt_meshes.py --stage meshes first.')
    expected = dict(config=asdict(config), data_root=str(args.data_root.resolve()),
                    mesh_overrides=dict(path=str(overrides), sha256=file_sha256(overrides)))
    if config.fields_config:
        expected['fields_config_sha256'] = file_sha256(config.fields_config)
    if args.limit is not None and (args.output/'summary.json').exists():
        raise ValueError('Use a separate output directory for --limit')
    result = completed_export(args.output, expected, completion='summary.json')
    if result is None:
        result = export_dataset(args.data_root, args.output, config=config, workers=args.workers,
                                limit=args.limit, mesh_overrides=overrides,
                                reuse_from=stored_reuse_source(args.output))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
