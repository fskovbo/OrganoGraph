#!/usr/bin/env python3
"""Run controlled and real-crypt checks of cross-sectional ellipse deviation."""
import argparse
import json
from pathlib import Path
from organograph.crypt_morphology.unevenness_study import run_study


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path, default=root/'exports/elliptical_unevenness_repaired_v1')
    parser.add_argument('--previous-study', type=Path, default=root/'exports/expanded_shape_repaired_v1')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--third-resolution-cases', type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(run_study(args.output, args.dataset, previous_study=args.previous_study,
        limit=args.limit, third_resolution_cases=args.third_resolution_cases), indent=2))


if __name__ == '__main__':
    main()
