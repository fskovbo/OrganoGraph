#!/usr/bin/env python3
"""Try bounded outward/tilted openings on failed villus round trips."""
import argparse
from pathlib import Path
from organograph.organoid_morphology.refinement_study import run_refinement

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--baseline-output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--max-trials',type=int,default=180)
    parser.add_argument('--max-length-increase',type=float,
        help='Use measured-depth search, e.g. 0.20; selects only previous unresolved cases')
    parser.add_argument('--previous-output',type=Path)
    parser.add_argument('--organoid',action='append',dest='organoid_ids')
    args=parser.parse_args()
    print(run_refinement(**vars(args)).status.value_counts().to_string())
