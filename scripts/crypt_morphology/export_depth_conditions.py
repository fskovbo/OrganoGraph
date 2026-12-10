#!/usr/bin/env python3
"""Export baseline-frozen lower-75% lineage composition and whole-crypt counts."""
from pathlib import Path
import argparse
from organograph.crypt_morphology.dataset_paths import default_cap_dataset
from organograph.crypt_morphology.condition_policy import CONDITIONS_DIRECTORY
from organograph.crypt_morphology.depth_conditions import export_depth_conditions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=default_cap_dataset()/'radial_v1')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    print(export_depth_conditions(args.dataset, args.output or args.dataset.parent/CONDITIONS_DIRECTORY))


if __name__ == '__main__': main()
