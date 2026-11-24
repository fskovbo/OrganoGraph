#!/usr/bin/env python3
"""Export lineage conditions without rebuilding geometry or changing cell graphs."""
import argparse
from pathlib import Path
from organograph.crypt_morphology.dataset_paths import default_cap_dataset, completed_export, file_sha256
from organograph.crypt_morphology.conditions import export_cell_conditions


def main():
    root = Path(__file__).resolve().parents[3]/'NicoleData'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=root)
    parser.add_argument('--dataset', type=Path, default=default_cap_dataset(root)/'radial_v1')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--marker-field', default='markers_bin', choices=['markers_bin','markers_bin_raw'])
    args = parser.parse_args()
    output = args.output or args.dataset.parent/'conditions_v1'
    expected = dict(radial_dataset=str(args.dataset.resolve()), data_root=str(args.data_root.resolve()),
                    marker_field=args.marker_field, manifest_sha256=file_sha256(args.dataset/'manifest.csv'))
    if (output/'complete.json').exists():
        expected['condition_sha256'] = file_sha256(output/'conditions.csv')
    result = completed_export(output, expected)
    if result is None:
        result = export_cell_conditions(args.dataset, args.data_root, output, marker_field=args.marker_field)
    print(result)


if __name__ == '__main__': main()
