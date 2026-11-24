#!/usr/bin/env python3
"""Fit lightweight radial sidecars alongside the existing smoothed cap export."""
from dataclasses import asdict
import os
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
from pathlib import Path
import argparse
import json
from organograph.crypt_morphology.dataset_paths import (default_cap_dataset, completed_export, stored_reuse_source, file_sha256)
from organograph.crypt_morphology.radial_export import RadialExportConfig, export_radial_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=default_cap_dataset())
    parser.add_argument('--output', type=Path, help='Default: SOURCE/radial_v1')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--degree', type=int, default=16)
    parser.add_argument('--opening-order', type=int, default=8)
    parser.add_argument('--max-surface-error', type=float, default=.02)
    parser.add_argument('--max-rim-error', type=float, default=.05)
    parser.add_argument('--blacklist', type=Path, help='Explicit family/sample IDs with reasons; default is empty')
    parser.add_argument('--limit', type=int, help='Smoke test; use a separate output directory')
    args = parser.parse_args()
    config = RadialExportConfig(degree=args.degree, opening_order=args.opening_order,
        n_rings=max(24, args.degree), n_sectors=max(96, 4*max(args.degree, args.opening_order)),
        max_surface_rms_relative=args.max_surface_error, max_rim_rms_relative=args.max_rim_error)
    output = (args.output or args.source/'radial_v1').resolve()
    blacklist = json.loads(args.blacklist.read_text()) if args.blacklist else dict(families={}, samples={})
    expected = dict(config=asdict(config), blacklist=blacklist, limit=args.limit,
                    source_root=os.path.relpath(args.source.resolve(), output),
                    source_manifest_sha256=file_sha256(args.source/'manifest.csv'))
    result = completed_export(output, expected)
    if result is None:
        result = export_radial_dataset(args.source, output, config=config, workers=args.workers,
            blacklist_path=args.blacklist, limit=args.limit, reuse_from=stored_reuse_source(output))
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
