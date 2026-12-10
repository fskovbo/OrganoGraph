#!/usr/bin/env python3
"""Audit and inspect the villus/crypt coefficient-only organoid round trip."""
from pathlib import Path
import argparse
from organograph.organoid_morphology.study import run_study,run_controls,default_output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=default_output())
    parser.add_argument('--export',type=Path)
    parser.add_argument('--stage',choices=['pilot','audit','controls'],default='pilot')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--degree',type=int,default=16)
    parser.add_argument('--regularization',type=float,default=1e-5)
    args=parser.parse_args()
    if args.stage=='controls':
        run_controls(args.output,workers=args.workers)
        return
    frame=run_study(args.output,export=args.export,stage=args.stage,workers=args.workers,degree=args.degree,regularization=args.regularization)
    print(frame.groupby(['degree','regularization','status']).size().to_string())


if __name__=='__main__':main()
