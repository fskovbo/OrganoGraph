#!/usr/bin/env python3
"""Measure expanded crypt descriptors, their covariance and serial CPU latency."""
from pathlib import Path
import argparse,json
from organograph.crypt_morphology.dataset_paths import default_cap_dataset
from organograph.crypt_morphology.shape_descriptor_study import run_study


def main():
    root=Path(__file__).resolve().parents[2];parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=default_cap_dataset()/'radial_v1')
    parser.add_argument('--output',type=Path,default=root/'exports/expanded_shape_repaired_v1')
    parser.add_argument('--limit',type=int,default=None)
    parser.add_argument('--refinement-cases',type=int,default=12)
    parser.add_argument('--stage',choices=['all','measure','plot'],default='all')
    args=parser.parse_args()
    if args.stage in ['all','measure']:
        print(json.dumps(run_study(args.output,args.dataset,limit=args.limit,refinement_cases=args.refinement_cases),indent=2),flush=True)
    if args.stage in ['all','plot']:
        from organograph.plotting.shape_descriptors import save_study_figures
        save_study_figures(args.output)


if __name__=='__main__':main()
